"""R2 search. This module sees only the selected geometry and static scene."""

import hashlib
import json
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from ..path_cost.spatial import Path, Rejected, deform, path_cost, require, spline_knots
from ..stomp_e01.search import matrices, probabilities, spatial_cost
from .curve import Curvature, actual, original


@dataclass(frozen=True)
class Config:
    iterations: int = 8
    near: float | None = 1.25
    protect: bool = True
    repair: bool = True
    rollouts: int = 16
    start: float = 0.42
    end: float = 0.075
    h: float = 10.0
    local: float = 0.35
    version: str = "R2.7"

    @property
    def id(self):
        return hashlib.sha256(
            json.dumps(asdict(self), sort_keys=True).encode()
        ).hexdigest()[:16]


def contact(g, s):
    hit = g <= 0
    first_clear = np.flatnonzero(~hit)
    out = int(first_clear[0]) if len(first_clear) else len(hit)
    again = bool(int(hit[0]) + np.count_nonzero(hit[1:] & ~hit[:-1]) > 1)
    return dict(
        anchor=bool(hit[0]),
        touch=bool(hit[1:].any()),
        minimum=float(g.min()),
        recovery=float(s[out]) if out < len(hit) else float(s[-1] + 1),
        again=again,
        feasible=bool(out < len(hit) and not hit[out:].any()),
    )


def decide(rows, protected):
    valid = [i for i, r in enumerate(rows) if "J" in r]
    lowest = min(valid, key=lambda i: rows[i]["J"])
    safe = [i for i in valid if rows[i]["feasible"]]
    feasible = min(safe, key=lambda i: rows[i]["J"]) if safe else None
    if not protected or feasible is None:
        return lowest, feasible, lowest
    if rows[0]["anchor"]:
        # For a fixed initial overlap, prefer a single fast recovery with
        # minimum excess penetration. Keep the J optimum separately.
        def recovery_rank(i):
            r = rows[i]
            # One parent cell of hysteresis for abrupt changes of initial curvature.
            # The jerk of the cubic offset on the first span is c1/h^3.
            return (
                r["recovery"]
                + 0.25 * (r["onset"] > 0.20 and r["recovery"] > r["first_span"]),
                -r["minimum"],
                r["J"],
            )

        chosen = min(safe, key=recovery_rank)
    else:
        chosen = feasible
    return lowest, feasible, chosen


def repair_seeds(length, urgent, near):
    # Both signs are evaluated. Select by full-body geometry alone.
    if urgent and length > 9:
        # Parametrize seeds by the second derivative at h, not raw coefficient.
        # c1 = d''(h) h^2 for the first three knots h, 2h, 3h.
        for h in (1.25, 1.375, 1.5):
            for strength in (0.24, 0.18, 0.12):
                for shift in (0.3, 0.48, 0.68):
                    for sign in (-1, 1):
                        yield (
                            h,
                            sign
                            * np.array(
                                [
                                    strength * h * h,
                                    shift * 0.83,
                                    shift,
                                    shift * 0.76,
                                    shift * 0.35,
                                    0.0,
                                    0.0,
                                    0.0,
                                ]
                            ),
                        )
    for amplitude in (0.12, 0.25, 0.45, 0.7):
        for sign in (-1, 1):
            yield (
                near,
                sign
                * amplitude
                * np.array([0.28, 0.66, 1.0, 1.0, 0.85, 0.6, 0.3, 0.0]),
            )


def optimize(fit, z, env, seed, cfg):
    start = perf_counter()
    p = fit[0]
    rng = np.random.Generator(np.random.PCG64(seed))
    _, factor, smooth = matrices()
    near = cfg.near
    normalized = None if near is None else tuple(spline_knots(p.u[-1], near) / p.u[-1])
    rows = []
    trace = []
    curvature = {}

    def render(c, kn):
        return deform(p.u, p.xy, p.heading, p.curvature, c, near=kn)

    def evaluate(c, kn, kind, it):
        rec = dict(
            kind=kind,
            iteration=it,
            c=c.tolist(),
            near=kn,
            first_span=min(p.u[-1] / 9, kn if kn is not None else p.u[-1] / 9),
            onset=abs(float(c[0]))
            / min(p.u[-1] / 9, kn if kn is not None else p.u[-1] / 9) ** 3,
        )
        idx = len(rows)
        rows.append(rec)
        try:
            path = render(c, kn)
            if cfg.protect:
                if kn not in curvature:
                    curvature[kn] = Curvature(fit, kn)
                rec["direct_peak"] = curvature[kn].check(c)
            obs, road = env(path)
            score = path_cost(path, obs, road)
            state = contact(road.gap_m, path.s)
            state["feasible"] &= bool(np.min(obs.gap_m) > 0)
            rec.update(score, **state, obs_gap=float(obs.gap_m.min()))
            if kind == "repair":
                return idx, None
            return idx, spatial_cost(
                path, obs, road, score, normalized_knots=normalized
            )
        except Rejected as exc:
            rec["reject"] = str(exc)
            return None

    zero = evaluate(np.zeros(8), near, "zero", -1)
    require(zero is not None, "invalid parent")
    current = zero
    for it, sigma in enumerate(np.geomspace(cfg.start, cfg.end, cfg.iterations)):
        prev = current[0]
        c = np.array(rows[prev]["c"])
        eps = (rng.standard_normal((cfg.rollouts // 2, 8)) @ factor.T) * sigma
        pool = [current]
        for draw in np.clip(c + np.vstack([eps, -eps]), -1.5, 1.5):
            val = evaluate(draw, near, "sample", it)
            if val is not None:
                pool.append(val)
        js = np.array([rows[i]["J"] for i, _ in pool])
        cost = (1 - cfg.local) * js[:, None] + cfg.local * np.vstack(
            [v for _, v in pool]
        )
        prob = probabilities(cost, cfg.h)
        delta = smooth @ np.sum(
            prob * (np.array([rows[i]["c"] for i, _ in pool]) - c), axis=0
        )
        step = None
        if np.linalg.norm(delta) > 1e-12:
            step = evaluate(np.clip(c + delta, -1.5, 1.5), near, "weighted", it)
        champion = pool[int(js.argmin())]
        if step is not None and rows[step[0]]["J"] < js[0] - 1e-10:
            current = step
        elif js.min() < js[0] - 1e-10:
            current = champion
        low, safe, _ = decide(rows, cfg.protect)
        trace.append(
            dict(
                iteration=it,
                sigma=float(sigma),
                previous=prev,
                valid=len(pool) - 1,
                sample=champion[0],
                delta=delta.tolist(),
                proposal=None if step is None else step[0],
                accepted=current[0],
                best_J=low,
                best_feasible=safe,
            )
        )
    t1 = perf_counter()
    main_end = len(rows)

    # Coarse hits cannot become clear in a refinement containing all knots.
    # Refine prospective winners, and every promising initial recovery.
    def certify(idx):
        r = rows[idx]
        if r.get("checked"):
            return
        r["checked"] = True
        if min(r["minimum"], r["obs_gap"]) > 0.35:
            return
        try:
            h = r["near"]
            step = (
                0.01 if r["anchor"] or min(r["minimum"], r["obs_gap"]) < 0.06 else 0.04
            )
            u = np.unique(
                np.r_[
                    np.linspace(0, p.u[-1], int(np.ceil(p.u[-1] / step)) + 1), p.at, p.u
                ]
            )
            path = actual(fit, np.array(r["c"]), h, u)
            obs, road = env(path)
            require(not road.suspect_outside.any(), "unresolved road side")
            # Intermittent separation can fit inside one 1 cm interval.
            # Restrict subdivision to the reachable face of the contact envelope.
            if r["anchor"] or min(road.gap_m.min(), obs.gap_m.min()) < 0.02:
                active = np.flatnonzero(
                    (
                        abs(road.gap_m[:-1]) + abs(road.gap_m[1:])
                        <= 4 * np.diff(path.s) + 1e-8
                    )
                    | (np.diff(road.gap_m <= 0))
                    | (
                        abs(obs.gap_m[:-1]) + abs(obs.gap_m[1:])
                        <= 4 * np.diff(path.s) + 1e-8
                    )
                    | (np.diff(obs.gap_m <= 0))
                )
                if len(active):
                    dense = np.unique(
                        np.r_[
                            u,
                            (
                                u[active, None]
                                + np.diff(u)[active, None] * np.arange(1, 128) / 128
                            ).ravel(),
                        ]
                    )
                    path = actual(fit, np.array(r["c"]), h, dense)
                    obs, road = env(path)
                    require(not road.suspect_outside.any(), "unresolved road side")
            flags = contact(road.gap_m, path.s)
            flags["feasible"] &= bool(obs.gap_m.min() > 0)
            r.update(flags, obs_gap=float(obs.gap_m.min()))
        except Rejected as ex:
            r.update(feasible=False, refine_failure=str(ex))

    def choose():
        while True:
            low, safe, out = decide(rows, True)
            pending = [
                i for i in (safe, out) if i is not None and not rows[i].get("checked")
            ]
            if not pending:
                return low, safe, out
            for i in pending:
                certify(i)

    low, safe, out = choose() if cfg.protect else decide(rows, False)
    trigger = (
        cfg.protect
        and cfg.repair
        and (
            rows[0]["anchor"]
            or safe is None
            or min(rows[out]["minimum"], rows[out]["obs_gap"]) < 0.01
        )
    )
    restart = []
    if trigger:
        # A central static obstacle may require a sustained lateral shift,
        # even when the near-field road is clear. Search both sides.
        if rows[0]["obs_gap"] <= 0 or rows[out]["obs_gap"] < 0.01:
            for ramp in (
                (0.0, 0.10, 0.55, 1, 1, 1, 1, 0.45),
                (0.0, 0.25, 0.9, 1, 1, 1, 0.75, 0.2),
            ):
                for amplitude in (1.2, 1.4, 1.5):
                    for sign in (-1.0, 1.0):
                        evaluate(
                            sign * amplitude * np.asarray(ramp),
                            near,
                            "repair",
                            cfg.iterations,
                        )
        for kn, c in repair_seeds(p.u[-1], rows[0]["anchor"] or safe is None, near):
            evaluate(c, kn, "repair", cfg.iterations)
        low, safe, out = choose()
        for j, radius in enumerate((0.12, 0.045)):
            before = len(rows)
            source = rows[out]
            for scale in (-1.0, 1.0):
                for v in np.eye(8):
                    c = np.clip(np.asarray(source["c"]) + v * radius * scale, -1.5, 1.5)
                    if abs(c[0]) <= 0.20 * min(source["near"], p.u[-1] / 9) ** 3:
                        evaluate(c, source["near"], "repair", cfg.iterations + 1 + j)
            low, safe, out = choose()
            restart.append(
                dict(
                    start=before,
                    stop=len(rows),
                    radius=radius,
                    selected=out,
                    best_J=low,
                    best_feasible=safe,
                )
            )
    t2 = perf_counter()
    selected = rows[out]
    path = render(np.asarray(selected["c"]), selected["near"])
    # The wire plan is a distinct fallback, not a spline with invented controls.
    raw = original(z, p, p.u)
    rk = np.gradient(raw[:, 2], p.u)
    rp = Path(p.u, raw[:, :2], raw[:, 2], rk, p.u, np.zeros(len(p.u)))
    raw_status = {}
    try:
        o, r = env(rp)
        raw_status = path_cost(rp, o, r) | contact(r.gap_m, rp.s)
        if (
            cfg.protect
            and safe is None
            and raw_status["feasible"]
            and o.gap_m.min() > 0
        ):
            u = np.unique(
                np.r_[
                    p.u,
                    p.at,
                    np.linspace(0, p.u[-1], int(np.ceil(p.u[-1] / 0.005)) + 1),
                ]
            )
            x = original(z, p, u)
            dense = Path(
                u, x[:, :2], x[:, 2], np.interp(u, p.u, rk), u, np.zeros(len(u))
            )
            oo, rr = env(dense)
            if (
                not rr.suspect_outside.any()
                and oo.gap_m.min() > 0
                and rr.gap_m.min() > 0
            ):
                out = -1
                path = rp
                selected = raw_status
    except Rejected as e:
        raw_status = dict(reject=str(e))
    o, r = env(path)
    confirm = path_cost(path, o, r)
    require(confirm["J"] == selected["J"], "path replay")
    end = perf_counter()
    result = dict(
        config=asdict(cfg),
        config_id=cfg.id,
        seed=seed,
        all_trials=rows,
        iterations=trace,
        restarts=restart,
        selected=out,
        current=current[0],
        lowest=low,
        feasible=safe,
        raw=raw_status,
        trials=len(rows),
        repair=len(rows) - main_end,
        valid=sum("J" in v for v in rows),
        search_ms=(t1 - start) * 1e3,
        guard_ms=(t2 - t1) * 1e3,
        final_ms=(end - t2) * 1e3,
        solve_ms=(end - start) * 1e3,
    )
    return result, path, o, r
