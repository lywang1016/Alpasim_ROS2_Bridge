"""One live decision. No files, simulation driver, truth evaluator, or RNG state here.

Call once per nonterminal node on a NEW E02 Planner for the current winner.
The R2.7 callback must be bound to this same decision, static scene, and seed.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter_ns
import math
import numpy as np
from step_E.path_cost import Rejected
from .r27 import RawReferenceSelected


def gate(first_r, road_ok, gap0, *, repair=False):
    if first_r not in range(65) or road_ok not in (0, 1) or not math.isfinite(gap0):
        raise ValueError("invalid planning road evidence")
    return tuple(s for s, yes in (("future_road", first_r > 0),
                                  ("current_contact", gap0 <= 0),
                                  ("dense_road", not road_ok),
                                  ("all_infeasible", repair)) if yes)


@dataclass(frozen=True)
class Decision:
    reasons: tuple
    gap0: float
    branch: str
    method: str
    parent: dict
    candidate: dict | None
    output: dict | None
    vectors: dict | None
    offsets: tuple
    near: float
    timings_ms: dict


def refine(planner, solve_r27, *, final_fn=None):
    """solve_r27() -> (8 offsets, actual near). Pass the original planner.final in production."""
    if final_fn is None:
        from step_E.st_e02.planner import final as final_fn
    if planner.results:
        raise ValueError("one planner per decision")
    start = perf_counter_ns()
    profile = planner.profile("P", None)
    _, gap, mask, _ = planner.w.roads(np.zeros((1, 3)), np.eye(3)[None])
    if np.any(mask) or not np.isfinite(gap[0]):
        raise ValueError("unknown current road geometry")
    assessed = planner.evaluate("P", profile)
    if not assessed:
        raise ValueError("parent is not evaluable")
    p = assessed[0]
    parent = p[0]
    planner.save("P", p)
    planner.p_raw = parent["raw_c"]
    if parent["known"] != 1 or parent["n_steps"] != 64:
        raise ValueError("incomplete parent")
    repair = bool(planner.z["repair_seed"])
    if repair != (parent["F"] == 0) or (repair and parent["eligible"]):
        raise ValueError("inconsistent parent feasibility")
    reasons = gate(parent["first_r"], parent["road_ok"], float(gap[0]), repair=repair)
    before = perf_counter_ns()
    planner.times["parent"] = (before - start) / 1e6
    mode, branch = ("G", "T") if reasons else ("Z0", "ZT")
    coeff, near = np.zeros(8), 1.25
    speed, result = None, None
    planner.diagnostics["S_v2"] = status = dict(
        all_infeasible=repair, fit_rejection=None, st_called=False)
    try:
        if reasons:
            coeff, near = solve_r27()
            coeff = np.asarray(coeff, dtype=float)
            if (coeff.shape != (8,) or not np.isfinite(coeff).all()
                    or np.any(np.abs(coeff) > 1.5 + 1e-9)
                    or near not in (1.25, 1.375, 1.5)):
                raise ValueError("invalid R2.7 path")
        speed = perf_counter_ns()
        result = planner.optimize(mode, coeff, near, archive=None)
    except (Rejected, RawReferenceSelected) as err:
        # Do not swallow unknown input, integrity errors or software faults.
        status["fit_rejection"] = f"{type(err).__name__}: {err}"
        if speed is None:
            speed = perf_counter_ns()
            coeff, near = np.array([]), 1.25
    status["st_called"] = bool(planner.diagnostics.get(mode, {}).get("st_called",False))
    decide = perf_counter_ns()
    option = result[0] if result is not None else None
    for meta in (parent, option):
        if meta is not None and not all(math.isfinite(meta[k]) for k in ("S", "Q")):
            raise ValueError("nonfinite score")
    if option is not None and not option["eligible"]:
        raise ValueError("optimize must return a legal candidate or None")
    # E02 final names the preferred challenger 'T' in both modes. Preserve
    # its decisions and reasons, and separately record the actual branch.
    out = final_fn(parent, option)
    if out is not None and (not out["F"] or (repair and out["source"] == "P")):
        raise ValueError("cannot execute a repair seed or failed F")
    vectors = None
    method = "NO_VALID_OUTPUT"
    if out is not None:
        use_parent = out["source"] == "P"
        picked = p if use_parent else result
        if picked is None or out["plan_hash"] != picked[0]["plan_hash"] or not out["eligible"]:
            raise ValueError("selection mismatch")
        vectors = picked[1]
        method = "P" if use_parent else option["source"]
        if method not in (("P",) if use_parent else (mode, "SEARCH")):
            raise ValueError("inconsistent path source")
        out = dict(out, e02_source=out["source"], source="P" if use_parent else branch,
                   method=method)
    planner.save("OUT", (out, vectors) if out is not None else None)
    times = {"parent": planner.times["parent"],
             "stomp": (speed - before) / 1e6 if reasons else 0.0,
             "st": (decide - speed) / 1e6,
             "accept": (perf_counter_ns() - decide) / 1e6}
    return Decision(reasons, float(gap[0]), branch, method, parent, option, out, vectors,
                    tuple(float(x) for x in coeff), float(near), times)
