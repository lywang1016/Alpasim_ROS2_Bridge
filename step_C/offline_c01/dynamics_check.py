"""Independent per-interval reconstruction and scalar score audit."""

import math
from collections import Counter
from common import *
from guard import verify_lock
from dynamics import Vehicle, Initial, evaluate
from scoring import MARGIN, WEIGHTS
from progress_score import freeze


def reconstruct(poses, state):
    car = Vehicle()
    h = 0.1
    z = np.concatenate([np.zeros((6, 1, 3)), poses], 1)
    y = np.unwrap(z[:, :, 2], axis=1)
    angle = np.diff(y)
    mid = 0.5 * (y[:, 1:] + y[:, :-1])
    step = np.diff(z[:, :, 0] + 1j * z[:, :, 1], axis=1) * np.exp(-1j * mid)
    ds = step.real / np.sinc(angle / (2 * np.pi))
    v = ds / h
    w = angle / h
    ax = np.column_stack([2 * (v[:, 0] - state.speed), np.diff(v)]) / h
    ay = v * w

    def longs(a):
        return np.maximum(a / car.drive, -a / car.brake)

    # Steering reachability propagated from the observed interval endpoints.
    angle_lo = np.arctan2(car.wheelbase * (angle - car.yaw_step_tol), np.abs(ds))
    angle_hi = np.arctan2(car.wheelbase * (angle + car.yaw_step_tol), np.abs(ds))
    free = (abs(ds) < 1e-12) & (abs(angle) <= car.yaw_step_tol)
    angle_lo[free] = -np.pi / 2
    angle_hi[free] = np.pi / 2
    low = np.where(ds >= 0, angle_lo, -angle_hi)
    high = np.where(ds >= 0, angle_hi, -angle_lo)
    s = car.steering
    a = np.full(6, state.steer)
    b = a.copy()
    demand = np.zeros_like(v)
    for j in range(64):
        fade = np.exp(-(h / 2 if j == 0 else h) / car.tau_steer)
        span = (1 - fade) * s
        u = low[:, j]
        q = high[:, j]
        left = a * fade
        right = b * fade
        demand[:, j] = np.maximum(np.maximum(left - q, u - right), 0) / span
        a = np.minimum(right + span, np.maximum(left - span, u))
        b = np.minimum(right + span, np.maximum(left - span, q))
    rho = np.exp(-h / car.tau_accel)
    quotient = car.tau_accel / h
    gain = np.array([1 - 2 * quotient + 2 * quotient**2 * (1 - rho), 1 - quotient**2 * (1 - rho) ** 2])
    command = state.accel + (ax[:, :2] - state.accel) / gain
    ratios = dict(
        forward=-v / car.backward_tol,
        speed=v / car.speed,
        lateral_slip=np.abs(step.imag) / car.lateral_step_tol,
        yaw_arc=abs(angle) / (car.yaw_step_tol + abs(ds) * np.tan(s) / car.wheelbase),
        steering=np.maximum(0, np.maximum(low, -high)) / s,
        steering_cmd=demand,
        accel=longs(ax),
        lateral_accel=abs(ay) / car.lateral,
        combined=np.hypot(longs(ax), ay / car.lateral),
        accel_cmd=longs((ax[:, 2:] - rho * ax[:, 1:-1]) / (1 - rho)),
        accel_start=longs(command),
    )
    b = np.maximum.reduce([ax / 2.4, -ax / 4.05, abs(ay) / 4.89, abs(w) / 0.95])
    jx, jy = np.diff(ax) / h, np.diff(ay) / h
    b[:, 1:] = np.maximum.reduce(
        [b[:, 1:], abs(np.diff(w) / h) / 1.93, abs(jx) / 4.13, np.hypot(jx, jy) / 8.37]
    )
    return ratios, 1 / (1 + (b * b).mean(1)), v, ax, ay, step.imag


def scalar(p, k, ref):
    obs, road = p["obs"][k], p["road"][k]

    def event(d):
        ids = np.flatnonzero(d <= 0.5)
        return 1 + int(ids[0]) if len(ids) else 0

    def safety(d, D):
        w = min(1, max(0, (float(d.min()) - 0.5) / (D - 0.5)))
        return 1 - (1 - w) ** 2

    c, r = event(obs), event(road)
    safe = min(safety(obs, 10), safety(road, 2))
    prog = 0 if ref is None else np.clip(1 - max(ref - p["advance"][k], 0) / max(ref, 1), 0, 1)
    return dict(
        first_c=c, first_r=r, progress_term=prog, min_obs=min(obs), min_road=min(road), safety=safe
    )


def audit():
    verify_lock()
    inputs = load(OUT / "inputs.npz")
    ds = list(rows(OUT / "replay/decisions.csv"))
    cs = list(rows(OUT / "replay/candidates.csv"))
    proxy = list(rows(CACHE / "dyn_proxy/dynamics.csv"))
    result = []
    err = Counter()
    win_error = 0

    def compare(key, a, b):
        diff = abs(float(a) - float(b))
        check(diff <= 1e-8, (key, a, b))
        err[key] = max(diff, err[key])

    for ii, row in enumerate(ds):
        p = {name: arr[ii] for name, arr in inputs.items()}
        state = Initial(p["v0"], p["delta0"], p["a0"])
        dyn = evaluate(p["poses"], state)
        partial = evaluate(p["poses"], Initial(p["v0"]))
        q, comfort, vmid, ax, ay, res = reconstruct(p["poses"], state)
        ref = None if np.isnan(p["advance"]).any() else max(0, float(np.median(p["advance"])))
        check((ref is not None) == bool(int(row["prog_ok"])), "progress")
        if ref is not None:
            compare("reference", ref, row["p_ref"])
        ranking = []
        for k in range(6):
            old = cs[6 * ii + k]
            base = proxy[6 * ii + k]
            check(all(old[a] == base[a] for a in IDX), "diagnostic ordering")
            z = {a: old[a] for a in IDX}
            bad = []
            peaks = {}
            first = []
            later = []
            for name, vals in q.items():
                a = vals[k]
                pos = int(a.argmax())
                t0 = 3 if name == "accel_cmd" else 1
                maximum = max(0.0, float(a[pos]))
                compare("peak_" + name, maximum, dyn.peaks[name][k])
                peaks[name] = maximum
                z[name + "_peak"] = maximum
                z[name + "_tick"] = pos + t0 if maximum > 0 else None
                if maximum > 1 + 1.0e-9:
                    bad.append(name)
                if t0 == 1 and a[0] > 1 + 1e-9:
                    first.append(name)
                if (a[1 if t0 == 1 else 0 :] > 1 + 1.0e-9).any():
                    later.append(name)
            worst = max(peaks, key=peaks.get)
            V = max(0, peaks[worst] - 1)
            if V <= 1e-9:
                V = 0.0
            F = int(V == 0)
            compare("V", V, old["V"])
            compare("comfort", comfort[k], old["comfort"])
            check(
                F == int(old["F"]) and set(bad) == set(filter(None, old["violations"].split("|"))),
                "dynamics",
            )
            z.update(
                F=F,
                V=V,
                dominant=worst if bad else "-",
                violations=words(bad),
                first_bad=words(first),
                later_bad=words(later),
                first_fail=int(bool(first)),
                later_fail=int(bool(later)),
                only_first=int(bool(first) and not later),
                v0=p["v0"],
                low=int(abs(p["v0"]) < 1),
                delta0=p["delta0"],
                a0=p["a0"],
                v_error=vmid[k, 0] - p["v0"],
                ax1=ax[k, 0],
                ax_rest_max=abs(ax[k, 1:]).max(),
                ay_max=abs(ay[k]).max(),
                lateral_residual_m=abs(res[k]).max(),
                delta_ax_max=abs(np.diff(ax[k])).max(),
                no_initial_F=int(partial.feasible[k]),
                proxy_F=base["feasible"],
                without_ellipse=int(not set(bad) - {"combined"}),
                without_actuator=int(not set(bad) - {"accel_start", "accel_cmd", "steering_cmd"}),
                handover=int(int(old["step"]) == 0),
                comfort=comfort[k],
            )
            if row["scored"] == "1":
                flags = scalar(p, k, ref)
                quality = (6 * flags["safety"] + 7 * flags["progress_term"] + 4 * comfort[k]) / 17
                Q = 0.5 * (1 + quality) if F else 0.5 / (1 + V)
                c, r = flags["first_c"], flags["first_r"]
                if c:
                    S = (0 if r else 5) + 5 * c / 64
                elif r:
                    S = 20 + 40 * r / 64
                else:
                    S = 80 + 20 * Q
                for item, value in (flags | dict(q=quality, Q=Q, S=S)).items():
                    compare(item, value, old[item])
                ranking.append((S, Q, k == p["edge_idx"], -k))
            result.append(z)
        if ranking:
            choice = -max(ranking)[-1]
            win_error += int(choice != int(row["winner"]))
    write(OUT / "diagnostics.csv", result)
    put(
        CACHE / "scores_check.json",
        dict(rows=len(result), independent_first_second_score_winner_diff=win_error, max_abs=err),
    )
    print("scalar audit max", max(err.values()), "different winners", win_error)
    check(win_error == 0, "scalar choice")


if __name__ == "__main__":
    audit()
