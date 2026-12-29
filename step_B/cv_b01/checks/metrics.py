"""Post-seal diagnostics. Keep the S2 repeat separate from the five scenes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..a01r_io import RUNS, check, digest, load_fields, metadata, read, write
from ..assess_local import ratio
from ..sample_check import HORIZONS
from .replay import check_seal

SCENES = ("S1c", "S2", "S3", "S4", "S5")


def confusion(a, b):
    tp, fp, fn, tn = (int(m.sum()) for m in (a & b, a & ~b, ~a & b, ~a & ~b))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def first(hit):
    return np.where(hit.any(-1), hit.argmax(-1) + 1, 0)


def quant(values, q):
    return np.quantile(values, q) if len(values) else "NA"


def window(a, b):
    p, t = first(a), first(b)
    both = (p > 0) & (t > 0)
    diff = (p[both] - t[both]) / 10
    return dict(
        **confusion(p > 0, t > 0),
        forecast_median_s=quant(p[p > 0] / 10, 0.5),
        recorded_median_s=quant(t[t > 0] / 10, 0.5),
        earlier=(diff < 0).sum(),
        equal=(diff == 0).sum(),
        later=(diff > 0).sum(),
        bias_s=ratio(diff.sum(), len(diff)),
        mae_s=ratio(abs(diff).sum(), len(diff)),
        abs_p90_s=quant(abs(diff), 0.9),
    )


def order(s, q, edge):
    indices = np.arange(6)
    return int(np.lexsort((-indices, indices == edge, q, s))[-1])


def evaluate(f, root, dest):
    src = check_seal(root)
    table = root / "assessment"
    lock = json.loads((f / "result/lock.json").read_text())["files"]
    for name, h in lock.items():
        check(digest(f / "result" / name) == h, name)
    truth = load_fields(f / "result/inputs.npz", "run step t0_us edge_idx obs road")
    ref = load_fields(f / "cache/layers.npz", "obs road om rm obs_id")
    for name in ("obs", "road"):
        np.testing.assert_array_equal(ref[name], truth[name])
    c = {
        (r["run"], int(r["step"]), int(r["idx"])): r
        for r in read(f / "result/replay/candidates.csv")
    }
    rows = read(table / "paired.csv")
    decisions = read(src / "decisions.csv")
    plans = read(table / "candidates.csv")
    old = {(r["run"], round(float(r["seconds"]) * 10)): r for r in read(table / "horizons.csv")}
    lookup = {
        (run, i): k for k, (run, i) in enumerate(zip(truth["run"], truth["step"], strict=True))
    }
    check(len(lookup) == 1056 and len(rows) == 678 and len(plans) == 4068, "counts")
    predicted, actual, road, labels = [], [], [], []
    errors = defaultdict(list)
    mismatch, details, checks = [], [], []
    for run in RUNS:
        _, clock, tracks, edges = metadata(run)
        id_map = {k: j for j, k in enumerate(tracks)}
        names = np.array(list(tracks))
        with np.load(f / "cache" / f"{run}.npz", allow_pickle=False) as data:
            actors = data["actors"]
        dmax = smax = 0.0
        for i in range(clock.nodes):
            n = len(labels)
            ci = lookup[run, i]
            r, rec = rows[n], decisions[n]
            edge, b, oracle = [int(r[k]) for k in ("edge", "b", "c")]
            check(
                (run, i, edge) == (r["run"], int(r["step"]), edges[i])
                and (rec["run"], int(rec["step"]), int(rec["b"])) == (run, i, b),
                "pair alignment",
            )
            z = load_fields(
                src / run / f"{i:03d}.npz", "key now poses counts vel s q road obs om rm"
            )
            a, t, u = z["obs"], ref["obs"][ci], ref["road"][ci]
            check(np.isfinite([a, t, u]).all(), "nonfinite")
            for k in ("om", "rm"):
                check(not z[k].any() and not ref[k][ci].any(), "unknown")
            dmax = max(dmax, float(np.max(abs(z["road"] - u))))
            check(order(z["s"], z["q"], edge) == b, "B rank")
            cr = [c[run, i, j] for j in range(6)]
            check(
                order([float(v["S"]) for v in cr], [float(v["Q"]) for v in cr], edge) == oracle,
                "C rank",
            )
            for name, k in (("edge", edge), ("b", b), ("c", oracle)):
                for suffix, hits in (
                    ("ref_hit", t <= 0.5),
                    ("ref_raw", t <= 0),
                    ("road", u <= 0.5),
                ):
                    check(int(r[name + "_" + suffix]) == hits[k].any(), "selected risk")
            check(int(rec["all_risky"]) == np.all(((a <= 0.5) | (u <= 0.5)).any(1)), "all risky")
            p0, t0, pr, tr, ur = map(first, (a <= 0.5, t <= 0.5, a <= 0, t <= 0, u <= 0.5))
            for j in range(6):
                row = plans[n * 6 + j]
                check(
                    (run, i, j, p0[j], t0[j])
                    == (
                        row["run"],
                        int(row["step"]),
                        int(row["idx"]),
                        int(row["forecast_first"]),
                        int(row["recorded_first"]),
                    ),
                    "first tick",
                )
                check(
                    (int(row["fp"]), int(row["fn"]))
                    == (p0[j] > 0 and t0[j] == 0, p0[j] == 0 and t0[j] > 0),
                    "FP/FN",
                )
                check(t0[j] == int(cr[j]["first_c"]) and ur[j] == int(cr[j]["first_r"]), "C first")
                smax = max(
                    smax,
                    abs(z["s"][j] - float(row["b_score"])),
                    abs(float(row["c_score"]) - float(cr[j]["S"])),
                )
                obj = ref["obs_id"][ci, j, t0[j] - 1] if t0[j] else -1
                check(not t0[j] or 0 <= obj < len(names), "risk object")
                details.append(
                    {
                        "run": run,
                        "step": i,
                        "idx": j,
                        "edge": int(j == edge),
                        "b": int(j == b),
                        "c": int(j == oracle),
                        "b_q": z["q"][j],
                        "c_q": cr[j]["Q"],
                        "b_raw_tick": pr[j],
                        "ref_raw_tick": tr[j],
                        "road_tick": ur[j],
                        "b_first_s": p0[j] / 10 if p0[j] else "NA",
                        "ref_first_s": t0[j] / 10 if t0[j] else "NA",
                        "ref_first_key": names[obj] if t0[j] else "NA",
                        "diff_s": (p0[j] - t0[j]) / 10 if p0[j] and t0[j] else "NA",
                    }
                )
            ids = np.array([id_map[k] for k in z["key"]], int)
            has = np.zeros(len(names), bool)
            has[ids] = True
            for h in HORIZONS:
                end = actors[i + h]
                live = np.isfinite(end[:, 0])
                hit = live[ids]
                e = np.linalg.norm(z["poses"][h - 1, hit, :2] - end[ids[hit], :2], axis=-1)
                errors[run, h].extend(e)
                only_b, only_t = names[has & ~live], names[live & ~has]
                mismatch.append(
                    {
                        "run": run,
                        "step": i,
                        "tick": h,
                        "matched": len(e),
                        "predicted_only": len(only_b),
                        "recorded_only": len(only_t),
                        "predicted_keys": "|".join(only_b),
                        "recorded_keys": "|".join(only_t),
                        "max_m": max(e) if e.size else "NA",
                        "max_id": z["key"][hit][e.argmax()] if e.size else "NA",
                    }
                )
            labels.append(run)
            predicted.append(a)
            actual.append(t)
            road.append(u)
        checks.append(
            {
                "run": run,
                "points": clock.nodes * 384,
                "unknown": 0,
                "max_road_error_m": dmax,
                "max_s_error": smax,
                "rank_mismatches": 0,
            }
        )
        check(dmax == 0 and smax <= 1e-8, run)
    write(dest / "point_checks.csv", checks)
    write(dest / "first_times.csv", details)
    write(dest / "object_matches.csv", mismatch)
    pred, gt, roads = np.array(predicted), np.array(actual), np.array(road)
    horizons, windows, ticks, selection = [], [], [], []
    for group in (*SCENES, "FIRST5", "R1"):
        group_runs = SCENES if group == "FIRST5" else (group,)
        mask = np.isin(labels, group_runs)
        a, b, u = pred[mask], gt[mask], roads[mask]
        for layer, pa, ta in (
            ("obstacle_0.5", a <= 0.5, b <= 0.5),
            ("raw", a <= 0, b <= 0),
            ("obstacle_or_road_0.5", (a <= 0.5) | (u <= 0.5), (b <= 0.5) | (u <= 0.5)),
        ):
            windows.append(dict(run=group, layer=layer, n=len(a) * 6, **window(pa, ta)))
            for h in range(1, 65):
                ticks.append(
                    dict(
                        run=group,
                        layer=layer,
                        seconds=h / 10,
                        n=len(a) * 6,
                        **confusion(pa[:, :, h - 1], ta[:, :, h - 1]),
                    )
                )
        for h in HORIZONS:
            e = np.array([v for run in group_runs for v in errors[run, h]])
            ref_rows = [old[run, h] for run in group_runs]
            totals = {
                k: sum(int(v[k]) for v in ref_rows)
                for k in (
                    "matched",
                    "predicted_only",
                    "recorded_only",
                    "occ_tp",
                    "occ_fp",
                    "occ_fn",
                    "candidate_tp",
                    "candidate_fp",
                    "candidate_fn",
                )
            }
            p, q, r = (totals["occ_" + k] for k in ("tp", "fp", "fn"))
            cm = confusion(a[:, :, h - 1] <= 0.5, b[:, :, h - 1] <= 0.5)
            check(
                len(e) == totals["matched"]
                and all(totals["candidate_" + k] == cm[k] for k in ("tp", "fp", "fn")),
                "horizon",
            )
            for k in ("predicted_only", "recorded_only"):
                check(
                    sum(z[k] for z in mismatch if z["run"] in group_runs and z["tick"] == h)
                    == totals[k],
                    k,
                )
            if group != "FIRST5":
                np.testing.assert_allclose(
                    [e.mean(), np.median(e), np.quantile(e, 0.9), ratio(p, p + q + r)],
                    [
                        float(ref_rows[0][k])
                        for k in ("mean_xy_m", "median_xy_m", "p90_xy_m", "raw_iou")
                    ],
                    atol=1e-10,
                    rtol=0,
                )
            horizons.append(
                dict(
                    run=group,
                    seconds=h / 10,
                    windows=len(a),
                    **totals,
                    mean_m=e.mean(),
                    median_m=np.median(e),
                    p90_m=np.quantile(e, 0.9),
                    max_m=e.max(),
                    raw_iou=ratio(p, p + q + r),
                    raw_precision=ratio(p, p + q),
                    raw_recall=ratio(p, p + r),
                    candidate_tn=cm["tn"],
                    candidate_precision=cm["precision"],
                    candidate_recall=cm["recall"],
                )
            )
        for include in (True, False):
            indexes = [i for i in np.flatnonzero(mask) if include or not int(rows[i]["terminal"])]
            active = [rows[i] for i in indexes]
            ms = [float(decisions[i]["query_and_score_ms"]) for i in indexes]
            sel = dict(
                run=group,
                subset="all" if include else "nonterminal",
                n=len(active),
                candidates=6 * len(active),
                b_diff_edge=sum(r["b"] != r["edge"] for r in active),
                c_diff_edge=sum(r["c"] != r["edge"] for r in active),
                b_diff_c=sum(r["b"] != r["c"] for r in active),
                all_risky_b=sum(int(decisions[i]["all_risky"]) for i in indexes),
                all_risky_c=np.all(
                    ((gt[indexes] <= 0.5) | (roads[indexes] <= 0.5)).any(2), axis=1
                ).sum(),
                **{f"ms_p{q}": quant(ms, q / 100) for q in (50, 90, 95, 99)},
                ms_max=max(ms),
            )
            for k in ("edge", "b", "c"):
                chosen = [int(v[k]) for v in active]
                val = gt[indexes, chosen]
                road_min = roads[indexes, chosen].min(1)
                sel.update(
                    {
                        k + "_" + key: value
                        for key, value in dict(
                            obs=(val.min(1) <= 0.5).sum(),
                            raw=(val.min(1) <= 0).sum(),
                            road=(road_min <= 0.5).sum(),
                            either=((val.min(1) <= 0.5) | (road_min <= 0.5)).sum(),
                            **confusion(pred[indexes, chosen].min(1) <= 0.5, val.min(1) <= 0.5),
                        ).items()
                    }
                )
            selection.append(sel)
    for name, items in (
        ("by_horizon", horizons),
        ("window", windows),
        ("by_tick", ticks),
        ("selection", selection),
    ):
        write(dest / f"{name}.csv", items)
    print(
        "PASS",
        len(rows),
        "re-ranked sets,",
        len(details),
        "candidates,",
        len(rows) * 384,
        "exact road samples. C01 lock and first hits verified.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("c01", "run", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    evaluate(args.c01, args.run, args.dest)
