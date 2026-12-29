"""Retain every scored proposal before the E02 incumbent is reduced."""

from dataclasses import replace
from time import perf_counter_ns

import dynamics
import numpy as np

from step_E.online_de03.conditional import refine
from step_E.online_de03.reference import local_arrays
from step_E.path_cost import Rejected
from step_E.st_e02.geometry import Axis, angles
from step_E.st_e02.planner import Planner
from step_E.st_e02.search import CONFIG, propagate
from .order import explain, verify, winner


def brake_commands(initial):
    """Use v + tau*a as remaining impulse. At zero command both decay continuously."""
    dt = CONFIG["clock_sec"]
    available = initial.speed + CONFIG["lag"] * initial.accel
    if available <= 0:
        return np.empty((0, 64))
    # With tau=dt, each step consumes exactly -b*dt of this quantity.
    starts = dt * np.arange(64)
    return np.array(
        [
            -np.clip((available + b * starts) / dt, 0, -b)
            for b in CONFIG["actions"]
            if b < 0
        ]
    )


def dense(profile, endpoint):
    station, gap, unknown = profile
    n = int(np.searchsorted(station, endpoint, side="right"))
    if not n or not np.isfinite(gap[:n]).all():
        raise ValueError("invalid dense road prefix")
    raw = gap[:n] <= 0
    changes = np.diff(raw.astype(int))
    return dict(
        known=not bool(np.any(unknown[:n])),
        gap_min=float(gap[:n].min()),
        first_raw_m=float(station[raw.argmax()]) if raw.any() else None,
        recovery_m=float(station[np.argmax(changes < 0) + 1])
        if (changes < 0).any()
        else None,
        new_contact=bool((changes > 0).any()),
        ends_raw=bool(raw[-1]),
    )


class RetainedPlanner(Planner):
    """Archive every full evaluation, including old rejections and repeated paths."""

    def __init__(self, feed, static, progress):
        super().__init__(feed, static, progress=progress)
        self.proposals = {}
        self.counts = {}
        self.axis = None

    def evaluate(self, key, profile, axis=None, commands=None, est=None):
        if key in self.counts:
            raise ValueError("duplicate proposal stage")
        if axis is not None:
            self.axis = axis
        rows = super().evaluate(key, profile, axis, commands, est)
        proposed = 1 if commands is None else len(commands)
        trace = self.tree.get(key + "_trace_om")
        propagated = 0 if trace is None else len(trace)
        self.counts[key] = count = dict(
            proposed=proposed,
            propagated=propagated,
            scored=len(rows),
            dense_unknown=0,
            retained=0,
        )
        if commands is not None:
            self.tree[key + "_proposed"] = commands
        for m, vec in rows:
            local_arrays(self.z["t0"], self.z["times"], vec, m["plan_hash"])
            area = dense(profile, m["end_s"])
            if not area["known"]:
                if key == "P":
                    raise ValueError("untrusted parent map")
                count["dense_unknown"] += 1
                continue
            uid = f"{key}:{m['index']}"
            if uid in self.proposals:
                raise ValueError("duplicate proposal index")
            self.proposals[uid] = m, vec, area
            count["retained"] += 1
        return rows

    def brake(self):
        commands = brake_commands(self.initial)
        self.tree["brake_commands"] = commands
        check = self.diagnostics["braking"] = dict(
            commands=len(commands), within_path=0, steer_reachable=0
        )
        if not len(commands):
            return [], "no positive reachable stopping impulse"
        try:
            axis = (
                self.axis if self.axis is not None else Axis(self.z, np.zeros(8), 1.25)
            )
        except Rejected as exc:
            return [], f"no usable fitted path: {exc}"
        s, _, _, reachable, _, _ = propagate(
            self.initial.speed, self.initial.accel, commands
        )
        reachable &= s[:, -1] <= axis.L + 1e-10
        check["within_path"] = int(reachable.sum())
        if not reachable.any():
            return [], "no reachable deceleration within path length and speed limits"
        # The fallback may not prescribe a steering jump to follow the fitted path.
        x, r, _, _ = axis.pose(s[reachable])
        peaks = dynamics.evaluate(
            np.dstack((x[:, :, :2], angles(r))), self.initial
        ).peaks
        turn = np.maximum(peaks["steering"], peaks["steering_cmd"]) <= 1 + 1e-9
        self.tree["brake_steering_cmd"] = peaks["steering_cmd"]
        check["steer_reachable"] = int(turn.sum())
        if not turn.any():
            return [], "initial steering cannot reach the fitted path under braking"
        commands = commands[reachable][turn]
        profile = self.profile("BRAKE", axis)
        rows = self.evaluate(
            "BRAKE", profile, axis, commands, np.full(len(commands), np.nan)
        )
        if not any(m["key"] == "BRAKE" for m, _, _ in self.proposals.values()):
            return rows, "braking prefix outside known map or route support"
        return rows, None

    def finalize(self, old):
        begin = perf_counter_ns()
        p = old.parent
        if not self.proposals or next(iter(self.proposals.values()))[0] is not p:
            raise ValueError("missing unmodified parent")
        need = not any(m["F"] for m, _, _ in self.proposals.values())
        brakes, error = self.brake() if need else ([], None)
        ordinary_raw = p["min_box_r"] <= 0
        pool = []
        for uid, (m, _, area) in self.proposals.items():
            kind = m["key"] if m["key"] in ("P", "BRAKE") else "OPT"
            pool.append(
                dict(
                    id=uid,
                    kind=kind,
                    F=m["F"],
                    S2=float(m["S"]),
                    Q=float(m["Q"]),
                    hash=m["plan_hash"],
                    source=m["source"] if kind == "OPT" else kind,
                    old_eligible=bool(m["eligible"]),
                    old_reject=m["reject"],
                    road_ok=bool(m["road_ok"]),
                    raw_c=bool(m["raw_c"]),
                    raw_r=bool(m["min_box_r"] <= 0),
                    introduced_raw=bool(m["raw_c"] and not p["raw_c"]),
                    introduced_road=bool(m["min_box_r"] <= 0 and not ordinary_raw),
                    buffer_road=bool(m["first_r"]),
                    buffer_obs=bool(m["first_c"]),
                    dense=area,
                )
            )
        best = winner(pool)
        choice = best["id"]
        m, vectors, _ = self.proposals[choice]
        why = explain(pool, best)
        data = dict(
            pool=pool,
            parent_index=int(self.z["sent"]),
            parent_hash=p["plan_hash"],
            out_hash=m["plan_hash"],
            chosen_id=choice,
            reason=why,
            progress_available=bool(self.ctx.available),
            progress_ref=self.ctx.reference_m,
            brake_attempted=need,
            brake_error=error,
            all_F0=best["F"] == 0,
            generation=self.counts,
            brake_records=[m for m, _ in brakes],
            duplicate_hashes=len(pool) - len({v["hash"] for v in pool}),
            old_method=old.method,
            old_output=old.output,
        )
        verify(data)
        self.diagnostics["DE06"] = data
        self.arrays["P_times"] = self.z["times"]
        for field in ("x", "r"):
            self.tree["final_" + field] = np.stack(
                [vec[field] for _, vec, _ in self.proposals.values()]
            )
        # A previous incumbent may have had extra arrays. OUT always describes one row.
        self.arrays = {k: a for k, a in self.arrays.items() if not k.startswith("OUT_")}
        output = dict(m, reason=why, method=best["source"], final_version="DE06")
        self.save("OUT", (output, vectors))
        timings = old.timings_ms.copy()
        timings["accept"] += (perf_counter_ns() - begin) / 1e6
        return replace(
            old,
            method=best["source"],
            output=output,
            vectors=vectors,
            timings_ms=timings,
        )


def run(feed, static, solve, scores, progress):
    k = feed["sent"]
    flags = np.asarray(scores.dynamics.feasible)
    if flags.shape != (6,) or flags.dtype != np.bool_ or (flags.any() and not flags[k]):
        raise ValueError("inconsistent six-way winner")
    feed["repair_seed"] = not bool(flags.any())
    planner = RetainedPlanner(feed, static, progress)
    old = refine(planner, lambda: solve(feed, static))
    p = old.parent
    if (
        p["first_r"] != int(scores.first_road_tick[k])
        or p["first_c"] != int(scores.first_collision_tick[k])
        or p["F"] != int(flags[k])
        or not np.allclose(
            [p["S"], p["Q"]], [scores.s[k], scores.q[k]], rtol=0, atol=1e-7
        )
    ):
        raise ValueError("parent score changed")
    return planner.finalize(old), planner


def optimize(selected, static, solver):
    if selected.terminal or selected.group not in ("D", "E"):
        raise ValueError("DE06 requires a nonterminal D/E decision")
    return run(selected.feed(), static, solver, selected.scores, selected.progress)
