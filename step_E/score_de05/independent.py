"""Offline only. Derive DE05 from signed traces, separately from scoring.py."""

import numpy as np


def check(ok, why):
    if not ok:
        raise ValueError(why)


def close(a, b, name, tol=1.0e-7):
    a, b = np.asarray(a), np.asarray(b)
    check(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), name)
    err = float(np.max(np.abs(a.astype(float) - b.astype(float)), initial=0.0))
    check(err <= tol, (name, err))
    return err


def metrics(z, q):
    out = {}
    for kind, grid, box in [("c", "obs", "box_o"), ("r", "road", "box_r")]:
        d, b = np.asarray(z[grid]), np.asarray(z[box])
        check(d.shape == b.shape and d.ndim == 2 and d.shape[1] == 64, "horizon")
        check(np.isfinite(d).all() and np.isfinite(b).all(), "unknown")
        h = (b if kind == "r" else d) <= 0.5
        n = h.sum(1)
        k = np.where(n, 1 + np.argmax(h, axis=1), 0)
        p = np.where(h, np.maximum(0.5 - b, 0.0), 0.0)
        weight = p / (0.5 + p)
        risk = (np.where(n, 65 - k, 0) + n + weight.sum(1) + 64 * weight.max(1)) / 256
        out.update(
            {
                "first_" + kind: k,
                "ticks_" + kind: n,
                "peak_" + kind + "_m": p.max(1),
                "integral_" + kind + "_m_sec": p.sum(1) / 10,
                "risk_" + kind: risk,
            }
        )
    c, r = out["risk_c"], out["risk_r"]
    out["S"] = np.select(
        [(c > 0) & (r > 0), c > 0, r > 0],
        [5 - (10 * c + 5 * r) / 3, 10 - 5 * c, 60 - 40 * r],
        80 + 20 * np.asarray(q),
    )
    return out


def quality(z, feasible, violation, progress, comfort):
    def term(name, upper):
        x = np.clip((z[name].min(1) - 0.5) / (upper - 0.5), 0, 1)
        return 1 - (1 - x) ** 2

    safety = np.minimum(term("obs", 10), term("road", 2))
    q0 = (6 * safety + 7 * np.asarray(progress) + 4 * np.asarray(comfort)) / 17
    return np.where(feasible, (1 + q0) / 2, 0.5 / (1 + np.asarray(violation)))


def compare6(l, cpp, sc, edge, winner, stored=None):
    check(not any(x[k].any() for x in (l, cpp) for k in ("om", "rm")), "unknown cells")
    err = {}
    for g, s, k in [("obs", "signed_o", "box_o"), ("road", "signed_r", "box_r")]:
        err[g] = close(l[g], cpp[g], g)
        err[s] = close(l[s], cpp[k], s)
        close(l[g] <= 0.5, cpp[g] <= 0.5, g + " hit")
        if g == "road":
            close(l[s] <= 0.5, cpp[k] <= 0.5, "signed crossing")
            if stored is not None:
                close(stored["hit_r_grid"], cpp[g] <= 0.5, "grid diagnostics")
                close(stored["hit_r_geom"], cpp[k] <= 0.5, "body diagnostics")
        if stored is not None:
            close(stored[s], l[s], s)
            close(
                stored["hit_c" if g == "obs" else "hit_r"],
                cpp[g if g == "obs" else k] <= 0.5,
                g + " persisted hit",
            )
    dyn = sc.dynamics
    q = quality(cpp, dyn.feasible, dyn.violation, sc.progress_term, dyn.comfort)
    expected = metrics(cpp, q) | dict(Q=q, F=dyn.feasible)
    for k, a in dict(c=sc.obstacle, r=sc.road).items():
        for n in ("first", "ticks", "risk", "peak_m", "integral_m_sec"):
            key = n.replace("_m", "_" + k + "_m") if "_m" in n else n + "_" + k
            close(getattr(a, n), expected[key], key)
    for name, v in [("S", sc.s), ("Q", sc.q)]:
        err[name] = close(v, expected[name], name)
    if stored is not None:
        for k, v in expected.items():
            close(stored[k], v, k)
    idx = max(
        range(6), key=lambda j: (bool(dyn.feasible[j]), sc.s[j], sc.q[j], j == edge, -j)
    )
    check(idx == winner, "F-first ranking")
    return err, expected


def plans(
    tree, results, pool, winner, six, calls, st, reasons, gap, method, branch, diag
):
    p = results["P"]
    records = [p] + list(pool)
    ref = "G" if branch == "T" else "Z0"
    if results.get(ref):
        records.append(results[ref])
    z = {}
    for k in ("om", "rm", "road", "obs", "box_r", "box_o", "hit_c", "hit_r", "hit_r_grid", "hit_r_geom"):
        z[k] = np.stack(
            [tree[m["key"] + "_trace_" + k][int(m["index"])] for m in records]
        )
    check(not z["om"].any() and not z["rm"].any(), "scored unknown")
    for k, h in [("obs", "hit_c"), ("road", "hit_r_grid"), ("box_r", "hit_r_geom"), ("box_r", "hit_r")]:
        close(z[h], z[k] <= 0.5, h)
    q = quality(
        z,
        *[np.array([m[k] for m in records]) for k in ("F", "V", "progress", "comfort")],
    )
    expected = metrics(z, q) | dict(Q=q)
    for name, v in expected.items():
        field = "hit_" + name if name.startswith("ticks") else name
        close([m[field] for m in records], v, field)
        close(p[field], six[name][winner], "P " + field)
    for m in records:
        ok = (
            m["F"]
            and m["monotone"]
            and m["in_bounds"]
            and m["road_ok"]
            and (p["raw_c"] or not m["raw_c"])
        )
        check(
            m["n_steps"] == 64 and m["known"] and bool(m["eligible"]) == bool(ok),
            "eligibility",
        )
    repair = not six["F"].any()
    why = [
        r
        for r, b in [
            ("future_road", p["first_r"] > 0),
            ("current_contact", gap <= 0),
            ("dense_road", not p["road_ok"]),
            ("all_infeasible", repair),
        ]
        if b
    ]
    check(
        list(reasons) == why
        and calls == int(bool(why))
        and branch == ("T" if why else "ZT"),
        "gate",
    )
    check(st == int(diag["st_called"]) and (st or diag["fit_rejection"]), "speed gate")
    check(diag["all_infeasible"] == repair and bool(p["F"]) != repair, "repair")
    seq = ([results[ref]] if results.get(ref) else []) + list(pool)

    def best(items):
        return max(
            (m for m in items if m["eligible"]),
            key=lambda m: (m["S"], m["Q"]),
            default=None,
        )

    for name, item in [(branch, best(seq)), ("OUT", best([p] + seq))]:
        val = results.get(name)
        check(
            (not item and not val)
            or (
                item
                and val
                and item["plan_hash"] == val["plan_hash"]
                and item["S"] == val["S"]
                and item["Q"] == val["Q"]
                and item["F"] == val["F"] == 1
            ),
            name,
        )
    check(method == (item["source"] if item else "NO_VALID_OUTPUT"), "wire source")
    return len(records)


def stop_record(stop, choices, ledger, search):
    """Use the controller ledger only after sealing and checking the sent/done prefix."""
    i, t = stop["step"], stop["t0_us"]
    check(
        i + 1 == len(choices)
        and choices[-1]["t0_us"] == t
        and choices[-1]["method"] == "NO_VALID_OUTPUT",
        "stop step",
    )
    states = {int(r["timestamp_us"]): r for r in ledger}
    check(max(states) == t, "stop time")

    def state_at(stamp):
        pose = [
            float(states[stamp][k]) for k in ("x", "y", "z", "qx", "qy", "qz", "qw")
        ]
        check(np.isfinite(pose).all(), "invalid last position")
        return dict(time_us=stamp, pose=pose)

    last = None
    if i:
        prev = choices[-2]
        check(
            prev["step"] == i - 1
            and prev["t0_us"] == t - 100000
            and prev["method"] in ("P", "G", "Z0", "SEARCH"),
            "previous dispatch",
        )
        last = dict(step=i - 1, method=prev["method"], **state_at(t - 100000))
    return stop | dict(
        last_success=last,
        stop_state=state_at(t),
        causes=search["reasons"],
        status=search["metrics"]["S_v2"],
        parent_rejection=search["results"]["P"]["reject"],
    )
