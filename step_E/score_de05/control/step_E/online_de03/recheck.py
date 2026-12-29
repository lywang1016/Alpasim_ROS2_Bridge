"""Re-solve each issued action from an independent snapshot. No online decisions as solver inputs."""

import numpy as np
import json
from step_E.stomp_e01.search import seed_for
from step_E.st_e02.planner import plan_hash
from step_C.online_c02.local import read, require
from .r27 import R27
from .live import json_data


def recompute(key, sel, static, frame, stored, f, live):
    i = key["step"]
    poses = [a for a in frame.boxes if a.channel == 3]
    solver = R27(
        key["run"],
        i,
        np.array([a.pose for a in poses]).reshape(-1, 7),
        np.array([a.size for a in poses]).reshape(-1, 3),
    )
    dec, search = sel.optimize(static, solver)
    echoed = read(live / f"search_{i:03d}.json")
    require(
        dec.method == f["method"] == echoed["method"]
        and dec.branch == echoed["branch"]
        and dec.gap0 == echoed["gap0"]
        and list(dec.reasons) == echoed["reasons"]
        and solver.calls == echoed["calls"] == int(bool(dec.reasons))
        and echoed["st_calls"] == int(search.diagnostics["S_v2"]["st_called"])
        and echoed["metrics"]["S_v2"]==search.diagnostics["S_v2"]
        and echoed["fit_fix"]==solver.fit_fix
        and dec.near == echoed["near"],
        "branch or gate",
    )
    np.testing.assert_array_equal(solver.poses, stored["static_pose"])
    np.testing.assert_array_equal(solver.sizes, stored["static_size"])
    np.testing.assert_array_equal(dec.offsets, echoed["offsets"])
    geom = solver.result
    require((geom is None) == (echoed["r27"] is None), "STOMP invocation")
    if geom:
        stamp = seed_for(key["run"], i, 0)
        require(
            stamp == geom["seed"] == echoed["r27"]["seed"]
            and geom["config_id"] == "e0c144182eed3e95"
            and (geom["selected"] >= 0 or
                 str(search.diagnostics["S_v2"]["fit_rejection"]).startswith("RawReferenceSelected:")) ,
            "R2 seed",
        )
        for k in ["config", "selected", "trials", "all_trials", "repair"]:
            require(
                json.loads(json.dumps(geom[k], default=json_data)) == echoed["r27"][k],
                ("R2 mismatch", i, k),
            )
    else:
        require(dec.near == 1.25 and not any(dec.offsets), "nonzero Z0")
    for name, val in search.arrays.items():
        np.testing.assert_array_equal(val, stored[name], err_msg=name)
    for name, val in search.results.items():
        old = echoed["results"][name]
        require((val is None) == (old is None), ("presence", name))
        if val:
            for k in [
                "plan_hash", "hit_ticks_c","hit_ticks_r","peak_c_m","peak_r_m",
                "integral_c_m_sec","integral_r_m_sec","risk_c","risk_r",
                "F",
                "S",
                "Q",
                "first_c",
                "first_r",
                "road_ok",
                "eligible",
                "source",
                "reason",
                "reject",
            ]:
                require(val[k] == old[k], (i, name, k, val[k], old[k]))
    require(
        [m["plan_hash"] for m in search.pool]
        == [m["plan_hash"] for m in echoed["pool"]],
        "search proposals",
    )
    for rebuilt, recorded in zip(search.pool, echoed["pool"], strict=True):
        for k in ("F", "V", "raw_c", "monotone", "in_bounds", "road_ok", "eligible",
                  "reject", "first_c", "first_r", "S", "Q", "risk_r", "risk_c",
                  "end_s", "safety", "progress", "comfort", "index", "key"):
            require(rebuilt[k] == recorded[k], ("rebuilt pool", i, rebuilt["key"], k))
    mode = "G" if dec.reasons else "Z0"
    if search.diagnostics["S_v2"]["fit_rejection"]:
        metrics = search.diagnostics.get(mode, {})
    else:
        metrics = search.diagnostics[mode]
    with np.load(live / f"tree_{i:03d}.npz", allow_pickle=False) as ar:
        require(set(ar.files) == set(search.tree), "tree inventory")
        for k, v in search.tree.items():
            if "_trace_" in k or k.endswith(("_schedules", "_ids", "_valid", "_counts", "_known")):
                np.testing.assert_array_equal(ar[k], v, err_msg=k)
    p, o, x = dec.parent, dec.candidate, dec.output
    require(
        x
        and x["known"]
        == x["eligible"]
        == x["road_ok"]
        == x["F"]
        == x["monotone"]
        == x["in_bounds"]
        == 1
        and x["n_steps"] == 64
        and (p["raw_c"] or not x["raw_c"]),
        "invalid OUT",
    )
    out_hash = plan_hash(sel.future.times, stored["OUT_x"], stored["OUT_r"])
    require(
        out_hash == x["plan_hash"]
        and p["plan_hash"]
        == plan_hash(sel.future.times, sel.xyz[sel.winner], sel.rot[sel.winner]),
        "canonical digest",
    )
    expected = (
        p
        if p["eligible"] and (o is None or (p["S"], p["Q"]) >= (o["S"], o["Q"]))
        else o
    )
    require(expected and expected["plan_hash"] == out_hash, "independent acceptance")
    gate = dict(
        first_r=p["first_r"],
        road_ok=p["road_ok"],
        t0_gap_m=dec.gap0,
        stomp_calls=solver.calls,
        st_calls=echoed["st_calls"],
        branch=dec.branch,
        p_ok=p["eligible"],
        p_s=p["S"],
        p_q=p["Q"],
        p_hash=p["plan_hash"],
        option_method=o["source"] if o else "NONE",
        option_s=o["S"] if o else None,
        option_q=o["Q"] if o else None,
        option_hash=o["plan_hash"] if o else None,
        out_method=dec.method,
        out_hash=out_hash,
        out_F=x["F"],
        optimizer_ms=(f["opt_end"] - f["opt_start"]) / 1e6,
    )
    diff = np.linalg.norm(stored["P_x"] - stored["OUT_x"], axis=1)

    # Same-clock point displacement includes speed changes. Separately compare lateral geometry
    # at matched travelled arc lengths, only where both paths are supported.
    def arc(x):
        return np.cumsum(
            np.linalg.norm(np.diff(x[:, :2], axis=0, prepend=np.zeros((1, 2))), axis=1)
        )

    a, b = map(arc, [stored["P_x"], stored["OUT_x"]])
    shared = np.linspace(0, min(a[-1], b[-1]), 129)

    def at(v, xx):
        return np.stack(
            [np.interp(shared, np.r_[0, v], np.r_[0, col]) for col in xx[:, :2].T],
            axis=1,
        )

    shape_gap = np.linalg.norm(at(a, stored["P_x"]) - at(b, stored["OUT_x"]), axis=1)
    diag = dict(
        **key,
        method=dec.method,
        fit_rejection=search.diagnostics["S_v2"]["fit_rejection"],
        fit_fix=solver.fit_fix,
        branch=dec.branch,
        reasons="|".join(dec.reasons),
        near=dec.near,
        offset_nonzero=int(any(dec.offsets)),
        **{f"c{k}": v for k, v in enumerate(dec.offsets)},
        r27_seed=geom["seed"] if geom else None,
        selected=geom["selected"] if geom else None,
        trials=geom["trials"] if geom else 0,
        repair=geom["repair"] if geom else 0,
        static_boxes=len(poses),
        strong=int("strong_layers" in metrics),
        rescored=len(search.pool),
        no_option=int(o is None),
        method_changed=int(dec.method != "P"),
        changed=int(out_hash != p["plan_hash"]),
        same_time_m=diff.max(),
        same_arc_m=shape_gap.max(),
        arc_delta_m=np.max(abs(a - b)),
        advance_delta_m=b[-1] - a[-1],
        reason=x["reason"],
        out_S=x["S"],
        out_Q=x["Q"],
        **{"axis_" + k: v for k, v in metrics.items()},
    )
    plans = []
    for name, value in search.results.items():
        row = dict(**key, plan=name, exists=int(value is not None))
        if value:
            row.update(value)
        plans.append(row)
    return gate, diag, plans, echoed["timings"], dec
