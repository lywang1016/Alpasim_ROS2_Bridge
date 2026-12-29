"""DE05 post-seal checks. Inputs are reconstructed from the raw ASL, SDK and causal sessions."""

import numpy as np
from step_E.st_e02.geometry import World
from step_E.st_e02.planner import plan_hash
from step_C.online_c02.local import read
from independent import compare6, check, plans


def node(key, sel, static, stored, f, live):
    group = key["group"]
    pure = group in ("B", "C")
    k = sel.winner
    check(
        stored["group"] == group == f["group"] and stored["score_version"] == "S_v2_DE05",
        "group",
    )
    w = World(sel.feed(), *static)
    cpp = w.query(sel.xyz, sel.rot)
    gaps, six = compare6(sel.query["layers"], cpp, sel.scores, sel.edge, k, stored)
    n = int(six["F"].sum())
    repair = int(not pure and not sel.terminal and n == 0)
    check(
        stored["all_infeasible"] == (n == 0) and f["repair_only"] == bool(repair),
        "all F=0",
    )
    extra = dict(
        feasible=n,
        all_infeasible=int(n == 0),
        repair_only=repair,
        fit_rejected=0,
        plans_checked=0,
        all_obs_hit=int(bool(six["first_c"].all())),
        all_road_hit=int(bool(six["first_r"].all())),
        **{"cpp_" + a: b for a, b in gaps.items()},
    )
    search = live / f"search_{key['step']:03d}.json"
    tree = live / f"tree_{key['step']:03d}.npz"
    if pure or sel.terminal:
        check(not search.exists() and not tree.exists(), "unexpected optimizer")
    else:
        a = read(search)
        with np.load(tree, allow_pickle=False) as ar:
            traces = {name: ar[name] for name in ar.files if "_trace_" in name}
        extra["fit_rejected"] = int(bool(a["metrics"]["S_v2"]["fit_rejection"]))
        extra["plans_checked"] = plans(
            traces,
            a["results"],
            a["pool"],
            k,
            six,
            a["calls"],
            a["st_calls"],
            a["reasons"],
            a["gap0"],
            a["method"],
            a["branch"],
            a["metrics"]["S_v2"],
        )
        check(a["method"] == f["method"], "method")
    return extra


def pure_choice(key, sel, static, frame, stored, f, live):
    from step_B.online_de04.pure import selected_plan

    dec = selected_plan(sel)
    w = sel.winner
    for k, v in dec.vectors.items():
        np.testing.assert_array_equal(stored["OUT_" + k], v)
    h = plan_hash(sel.future.times, sel.xyz[w], sel.rot[w])
    check(
        f["method"] == "P"
        and f["original_idx"] == w
        and h == dec.output["plan_hash"]
        and f["opt_start"] == f["opt_end"],
        "B/C wire mismatch",
    )
    s = sel.scores
    gate = dict(
        first_r=int(s.first_road_tick[w]),
        stomp_calls=0,
        st_calls=0,
        branch="PURE",
        p_s=s.s[w],
        p_q=s.q[w],
        p_hash=h,
        option_method="NONE",
        out_method="P",
        out_hash=h,
        out_F=int(s.dynamics.feasible[w]),
        optimizer_ms=0.0,
    )
    return gate, dict(**key, method="P", branch="PURE", changed=0), [], {}, dec
