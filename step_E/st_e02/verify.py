"""Independent portable verifier, run from anywhere. Requires only NumPy and SciPy."""

import csv
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
import numpy as np
from scipy.interpolate import BSpline, PPoly

ROOT = (
    Path(sys.argv[1]).resolve()
    if len(sys.argv) > 1
    else Path(__file__).resolve().parent
)
sys.path.insert(0, str(ROOT / "frozen_score"))
import dynamics
import progress_score
import scoring


def check(x, msg):
    if not x:
        raise ValueError(msg)


def table(name):
    with (ROOT / "tables" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def reconstruct(z, prefix):
    # Rebuild the common station lattice and integrate an independently evaluated
    # Cartesian tangent and its normal displacement, including one-sided knots.
    arc = z["fit_arc"]
    par = z["fit_t"]
    curve = PPoly(z["base_c"], z["base_x"])
    breaks = np.r_[z["knots"], np.interp(curve.x, par, arc)]
    end = z["parent_u"][-1]
    u = np.unique(
        np.r_[
            z["parent_u"],
            z["at"],
            breaks,
            np.clip(breaks + 1e-7, 0, end),
            np.clip(breaks - 1e-7, 0, end),
            np.linspace(0, end, int(np.ceil(end / z[prefix + "_h"])) + 1),
        ]
    )
    ctrl = z["c"] if prefix == "G" else np.zeros(8)
    lateral = BSpline(z["knots"], np.r_[0.0, 0.0, 0.0, ctrl, ctrl[-1]], 3)

    def frame(u):
        t = np.interp(u, arc, par)
        d = curve(t, 1)
        dd = curve(t, 2)
        vel = np.hypot(*d.T)
        k = (d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / vel**3
        tangent = d / vel[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        off = lateral(u)
        pos = curve(t) + normal * off[:, None]
        deriv = tangent * (1 - k * off)[:, None] + normal * lateral(u, 1)[:, None]
        return pos, deriv

    deriv = frame(u)[1]
    norm = np.hypot(*deriv.T)
    s = np.r_[0.0, np.cumsum(0.5 * (norm[1:] + norm[:-1]) * np.diff(u))]
    keep = np.r_[np.diff(s) > 1e-12, True]
    s, u = s[keep], u[keep]
    s[0] = 0.0
    u[0] = 0.0
    check(
        abs(np.interp(z["at"], u, s) - z[prefix + "_axis_ref"]).max() < 1e-7,
        "station scale",
    )
    return frame, u, s


def score_context(z, main):
    route = z["route"]
    line = route[np.isfinite(route).all(1)]
    off = z["offset"]
    lengths = np.linalg.norm(np.diff(line, axis=0), axis=1)
    if len(line) < 2 or np.any(abs(lengths - 4.0) > 0.51) or line[1, 0] <= line[0, 0]:
        return progress_score.freeze([None] * 6)
    return progress_score.from_waypoints(
        line[:, :2], off[:2], (main["six_x"] + main["six_r"] @ off)[:, :, :2]
    )


def lag(b, initial):
    # Integrate piecewise analytic speed using the net acceleration change.
    v, _, a = initial
    s = 0.0
    out = []
    for cmd in b:
        nxt = cmd + np.exp(-1.0) * (a - cmd)
        dv = 0.1 * (cmd + a - nxt)
        s += v * 0.1 + 0.005 * cmd + 0.01 * (nxt - cmd)
        if a * nxt < 0:
            mid = v - 0.1 * cmd * np.log(-cmd / (a - cmd)) + 0.1 * a
            check(-1e-8 <= mid <= 45 + 1e-8, "between-tick speed")
        v += dv
        a = nxt
        out.append((s, v, a))
        check(-9 - 1e-9 <= cmd <= 6 + 1e-9 and -1e-8 <= v <= 45 + 1e-8, "command")
    return np.array(out)


def score_job(task):
    art, group, base, challengers = task
    with np.load(ROOT / "plans" / (art + ".npz")) as z:
        with np.load(ROOT / "plans" / (art[:-1] + "0.npz")) as main:
            ctx = score_context(z, main)
            i = int(z["sent"])
            raw = main["six_x"][i]
            r0 = main["six_r"][i]
        line = z["route"]
        line = line[np.isfinite(line).all(1), :2]
        offset = z["offset"]
        t = z["time"].astype("<i8")
        check(
            np.array_equal(t, int(z["t0"]) + np.arange(1, 65) * 100000), art + " time"
        )
        axes = {}
        maxerr = maxpose = 0.0
        count = 0

        def compare(x, y):
            nonlocal maxpose
            err = abs(x - y).max()
            check(err <= 1e-7, (art, "reconstruction", err))
            maxpose = max(maxpose, err)

        for mode, item in group.items():
            check(
                ctx.available == bool(int(item["progress_ok"]))
                and (
                    not ctx.available
                    or abs(float(item["p_ref"]) - ctx.reference_m) < 1e-7
                ),
                art + " progress",
            )
            if item["status"] != "OK":
                continue
            count += 1

            def get(s):
                return z[mode + "_" + s]

            x = get("x")
            r = get("r")
            b = get("b")
            s = get("s")
            phi = np.arctan2(r[:, 1, 0], r[:, 0, 0])
            sig = hashlib.sha256(
                t.tobytes() + x.astype("<f8").tobytes() + r.astype("<f8").tobytes()
            ).hexdigest()
            check(sig == item["plan_hash"], art + " hash")
            prefix = (
                "P"
                if (mode == "P" or mode == "OUT" and item["source"] == "P")
                else ("Z0" if mode.startswith("Z") else "G")
            )
            if prefix == "P":
                compare(x, raw)
                compare(r, r0)
            else:
                if prefix not in axes:
                    axes[prefix] = reconstruct(z, prefix)
                frame, u, st = axes[prefix]
                check(
                    s.min() >= -1e-8
                    and s.max() <= st[-1] + 1e-8
                    and np.diff(s).min() >= -1e-8,
                    art + " extent",
                )
                if np.isfinite(b).all():
                    compare(lag(b, z["state"]), np.c_[s, get("v"), get("a")])
                    desired = np.interp(s, st, u)
                else:
                    desired = z["at"][1:]
                compare(desired, get("u"))
                pos, der = frame(desired)
                compare(pos, x[:, :2])
                compare(np.cos(phi), der[:, 0] / np.linalg.norm(der, axis=1))
                compare(np.sin(phi), der[:, 1] / np.linalg.norm(der, axis=1))
                unique, idx = np.unique(z["at"], return_index=True)
                compare(x[:, 2], np.interp(desired, unique, np.r_[0.0, raw[:, 2]][idx]))
                check(abs(r[:, 2, 2] - 1.0).max() < 1e-8, art + " pitch")
            cen = x + r @ offset
            compare(cen, get("center"))
            advance = (
                progress_score.net_progress(line, offset[:2], cen[:, :2])[0]
                if ctx.available
                else None
            )
            obs = get("obs")
            road = get("road")
            check(not get("om").any() and not get("rm").any(), "known")
            q = scoring.score(
                np.c_[x[:, :2], phi][None],
                dynamics.Initial(*z["state"]),
                obs[None],
                road[None],
                ctx,
                advances_m=[advance],
            )
            d = q.dynamics
            for name, val in dict(
                F=d.feasible,
                V=d.violation,
                S=q.s,
                Q=q.q,
                safety=q.safety,
                progress=q.progress_term,
                comfort=d.comfort,
                first_c=q.first_collision_tick,
                first_r=q.first_road_tick,
            ).items():
                err = abs(float(item[name]) - float(val[0]))
                check(err < 1e-7, (art, mode, name, err))
                maxerr = max(maxerr, err)
            for k, trace in d.traces.items():
                check(
                    np.allclose(trace[0], get(k), atol=1e-7, rtol=0, equal_nan=True), k
                )
            events = z[prefix + "_events"]
            used = events[events[:, 1] <= s[-1]]
            hit = used[:, 2] <= 0
            ok = (
                not used[:, 3].any()
                and not hit[-1]
                and not ((~hit[:-1]) & hit[1:]).any()
                and get("box_r")[-1] > 0
            )
            check(
                ok == bool(int(item["road_ok"]))
                and (obs.min() <= 0) == bool(int(item["raw_c"])),
                art + " acceptance",
            )
            if "audit_" + mode + "_native_hit" in z:
                check(
                    z["audit_" + mode + "_native_hit"][1:].any()
                    == bool(int(item["native_collision"])),
                    art + " collision",
                )

        def good(r):
            return (
                r["status"] == "OK"
                and all(
                    r[k] == "1"
                    for k in ("known", "F", "in_bounds", "monotone", "road_ok")
                )
                and int(r["raw_c"]) <= int(base["raw_c"])
            )

        def rank(r):
            return (float(r["S"]), float(r["Q"]))

        for ref, key in [("Z0", "ZT"), ("G", "T")]:
            if key not in group:
                continue
            options = [group[ref]] if good(group[ref]) else []
            if key in challengers:
                options.append(challengers[key])
            winner = max(options, key=rank, default=None)
            check(
                (winner is None and group[key]["status"] == "NO_SOLUTION")
                or (
                    winner is not None
                    and winner["plan_hash"] == group[key]["plan_hash"]
                ),
                art + " " + key,
            )
        final = max([r for r in (base, group["T"]) if good(r)], key=rank)
        check(
            final["plan_hash"] == group["OUT"]["plan_hash"]
            and group["OUT"]["source"] == final["mode"],
            art + " P vs T",
        )
    return count, maxerr, maxpose


def main():
    data = defaultdict(dict)
    for r in table("gate"):
        group = data[r["artifact"]]
        check(r["mode"] not in group, "duplicate")
        group[r["mode"]] = r
    check(len(data) == 2016 and sum(map(len, data.values())) == 9408, "coverage")
    best = defaultdict(dict)
    total = 0
    with gzip.open(ROOT / "tables/candidates.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            art = r["artifact"]
            total += 1
            ref = data[art[:-1] + "0"]["P"]
            ok = all(
                r[k] == "1" for k in ("known", "F", "road_ok", "in_bounds", "monotone")
            ) and int(r["raw_c"]) <= int(ref["raw_c"])
            check(ok == bool(int(r["eligible"])), art + " challenger")
            if ok:
                key = r["key"].split("_")[0]
                high = best[art].get(key)
                if high is None or (float(r["S"]), float(r["Q"])) > (
                    float(high["S"]),
                    float(high["Q"]),
                ):
                    best[art][key] = r
    jobs = [(k, g, data[k[:-1] + "0"]["P"], best[k]) for k, g in data.items()]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        record = list(pool.map(score_job, jobs, chunksize=5))
    print(
        json.dumps(
            dict(
                status="RECOMPUTED",
                artifacts=len(data),
                successful=sum(x[0] for x in record),
                pool=total,
                max_score_error=max(x[1] for x in record),
                max_mapping_error=max(x[2] for x in record),
            )
        )
    )


if __name__ == "__main__":
    main()
