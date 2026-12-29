"""Read-only verification using ordered poses, signed layers and the six-way baseline."""

import hashlib
from collections import Counter
from statistics import median

import numpy as np
from step_C.offline_c01.Trajectory_Score_v1 import dynamics, progress_score
from step_E.score_de05.independent import check, close, metrics, quality


def local_hash(t, x, r):
    h = hashlib.sha256()
    for a, dtype in ((t, "<i8"), (x, "<f8"), (r, "<f8")):
        h.update(np.ascontiguousarray(a, dtype=dtype).tobytes())
    return h.hexdigest()


LENGTH_VERSION = "xy_length_median_v1"


def _timed_lengths(x, r, offset):
    """Independent length readback from poses, not the planner's stored values."""
    x, r = np.asarray(x, dtype=float), np.asarray(r, dtype=float)
    check(x.ndim == 3 and x.shape[1:] == (64, 3), "position shape")
    check(r.shape == x.shape + (3,) and np.shape(offset) == (3,), "rotation or offset")
    centers = x + r @ offset
    check(np.isfinite(centers).all(), "nonfinite centers")
    start = np.broadcast_to(offset[:2], (len(centers), 1, 2))
    xy = np.concatenate((start, centers[:, :, :2]), axis=1)
    return np.linalg.norm(np.diff(xy, axis=1), axis=-1).sum(axis=-1)


def check_length_progress(a, f, offset):
    """Check raw SDK order and the immutable six-proposal reference for B-E."""
    check(f["progress_version"] == LENGTH_VERSION, "progress version")
    lengths = _timed_lengths(a["sdk_xyz"], a["sdk_rot"], offset)
    check(len(lengths) == 6 and f["progress_ok"], "six valid lengths")
    close(a["advance"], lengths, "original lengths")
    ref = median(lengths)
    close(f["p_ref"], ref, "length reference")
    scores = np.clip(1. - np.maximum(ref - lengths, 0.) / max(1., ref), 0., 1.)
    close(a["progress"], scores, "six progress scores")


def inspect_pool(a, tree, meta, f, offset):
    summary = meta["metrics"]["DE06"]
    k = f["winner"]
    ticks = a["times"]
    check(
        summary["parent_index"] == k
        and not f["repair_only"]
        and f["repair_seed"] == (not a["F"].any()),
        "parent or repair marker",
    )
    check(
        np.array_equal(a["P_times"], ticks)
        and np.array_equal(ticks, f["t0_us"] + np.arange(1, 65) * 100000)
        and np.array_equal(a["sdk_xyz"][k], a["P_x"])
        and np.array_equal(a["sdk_rot"][k], a["P_r"]),
        "original parent was modified",
    )
    version = f.get("progress_version")
    if version is not None:
        check_length_progress(a, f, offset)
    advances = a["advance"]
    available = bool(np.isfinite(advances).all())
    ref = max(0.0, median(advances)) if available else None
    check(
        f["progress_ok"] == available == summary["progress_available"]
        and ref == summary["progress_ref"] == f["p_ref"],
        "original progress reference",
    )
    mode = "G" if meta["branch"] == "T" else "Z0"
    result = meta["results"]
    records = [result["P"]]
    if result.get(mode):
        records.append(result[mode])
    records.extend(meta["pool"])
    records.extend(summary["brake_records"])
    counts = summary["generation"]
    scored = Counter(m["key"] for m in records)
    expected = []
    for tag, c in counts.items():
        check(
            scored[tag] == c["scored"] == c["dense_unknown"] + c["retained"],
            "scored count",
        )
        proposed = 1 if tag in ("P", mode) else len(tree[tag + "_proposed"])
        propagated = len(tree[tag + "_trace_om"]) if tag + "_trace_om" in tree else 0
        check(
            proposed == c["proposed"]
            and propagated == c["propagated"]
            and proposed >= propagated >= c["scored"],
            "proposal count",
        )
        if tag not in ("P", mode, "BRAKE"):
            stage = tag.split("_")[-1]
            check(
                meta["metrics"][mode][stage + "_proposed"] == proposed
                and meta["metrics"][mode][stage + "_rescored"] == c["scored"],
                "search accounting",
            )
        if tag not in ("P", mode) and propagated:
            valid = np.flatnonzero(tree[tag + "_valid"]).tolist()
            check(
                valid == [m["index"] for m in records if m["key"] == tag],
                "omitted complete schedule",
            )
    check(
        set(scored) <= set(counts)
        and sum(v["retained"] for v in counts.values()) == len(summary["pool"]),
        "pool ledger",
    )
    for m in records:
        tag = m["key"] if m["key"] in ("P", "BRAKE") else mode
        n = np.searchsorted(tree[tag + "_distance"], m["end_s"], side="right")
        check(n > 0, "empty road prefix")
        if not tree[tag + "_mask"][:n].any():
            expected.append(m)
    pool = summary["pool"]
    check(
        len(pool) == len(expected) and pool and pool[0]["kind"] == "P", "retained set"
    )
    x, r = tree["final_x"], tree["final_r"]
    check(
        x.shape == (len(pool), 64, 3)
        and r.shape == (len(pool), 64, 3, 3)
        and np.isfinite(x).all()
        and np.isfinite(r).all(),
        "complete poses",
    )
    state = dynamics.Initial(*a["control"])
    dyn = dynamics.evaluate(
        np.dstack((x[:, :, :2], np.arctan2(r[:, :, 1, 0], r[:, :, 0, 0]))), state
    )
    z = {
        key: np.stack([tree[m["key"] + "_trace_" + key][m["index"]] for m in expected])
        for key in ("road", "obs", "box_o", "box_r", "rm", "om")
    }
    check(not z["rm"].any() and not z["om"].any(), "unknown map in pool")
    prog = np.zeros(len(pool))
    if version == LENGTH_VERSION:
        lengths = _timed_lengths(x, r, offset)
        close([m["advance"] for m in expected], lengths, "lengths of finalists")
        prog = np.clip(1. - np.maximum(ref - lengths, 0.) / max(1., ref), 0., 1.)
    elif available:
        route = a["route"]
        route = route[np.isfinite(route).all(1), :2]
        for i, center in enumerate(x + r @ offset):
            adv, _ = progress_score.net_progress(route, offset[:2], center[:, :2])
            check(adv is not None, "unknown advance")
            prog[i] = np.clip(1.0 - max(0.0, ref - adv) / max(ref, 1.0), 0.0, 1.0)
    close([m["progress"] for m in expected], prog, "progress of finalists")
    q = quality(z, dyn.feasible, dyn.violation, prog, dyn.comfort)
    s = metrics(z, q)["S"]
    close([v["Q"] for v in pool], q, "DE06 Q")
    close([v["S2"] for v in pool], s, "DE06 S2")
    close([v["F"] for v in pool], dyn.feasible, "DE06 F")
    for i, (v, m) in enumerate(zip(pool, expected, strict=True)):
        kind = m["key"] if m["key"] in ("P", "BRAKE") else "OPT"
        check(
            v["id"] == f"{m['key']}:{m['index']}"
            and v["kind"] == kind
            and v["hash"] == m["plan_hash"] == local_hash(ticks, x[i], r[i])
            and (v["F"], v["S2"], v["Q"]) == (m["F"], m["S"], m["Q"])
            and v["raw_c"] == bool(z["obs"][i].min() <= 0)
            and v["raw_r"] == bool(z["box_r"][i].min() <= 0)
            and v["introduced_raw"] == (v["raw_c"] and not pool[0]["raw_c"])
            and v["old_reject"] == m["reject"],
            "candidate association",
        )
    j = max(
        range(len(pool)), key=lambda i: (pool[i]["F"], pool[i]["S2"], pool[i]["Q"], -i)
    )
    best = pool[j]
    need = not any(v["F"] for v in pool if v["kind"] != "BRAKE")
    extra = [v for v in pool if v["kind"] == "BRAKE"]
    check(
        summary["brake_attempted"] is need
        and (need or not extra)
        and bool(summary["brake_error"]) == (need and not extra),
        "braking condition",
    )
    check(
        summary["chosen_id"] == best["id"]
        and summary["all_F0"] == (not best["F"])
        and summary["parent_hash"] == pool[0]["hash"]
        and summary["out_hash"]
        == best["hash"]
        == f["out_local_hash"]
        == result["OUT"]["plan_hash"]
        and best["source"] == f["method"]
        and np.array_equal(a["OUT_x"], x[j])
        and np.array_equal(a["OUT_r"], r[j]),
        "winning row",
    )
    return dict(
        final_version="DE06",
        parent_local_hash=pool[0]["hash"],
        out_local_hash=best["hash"],
        chosen_id=best["id"],
        pool_size=len(pool),
        out_F=best["F"],
        parent_F=pool[0]["F"],
        out_S2=best["S2"],
        out_Q=best["Q"],
        parent_S2=pool[0]["S2"],
        parent_Q=pool[0]["Q"],
        all_F0=summary["all_F0"],
        brake_attempted=need,
        reason=summary["reason"],
        legacy_method=summary["old_method"],
        progress_ref_same=True,
    )
