"""Paired window analysis. Seed results and groups remain separate."""

import json
from collections import Counter, defaultdict

import numpy as np

from .export import EXTRA, MAIN, ROOT, TAB, rows, write

RISKS = "halo_c halo_r raw_c road_grid native_collision native_10Hz native_hit native_road_fail body_hit body_road_fail dense_review".split()
PAIRS = "P-Z0 Z0-G Z0-ZT G-T ZT-T P-OUT T-OUT".split()
NUM = "S Q F V safety progress comfort advance end_v end_s wait dense_stopped_ms dense_max_jerk dense_ax_abs dense_lat dense_joint dense_inverse dense_steer_rate peak_steering_cmd min_obs min_road min_native body_min col_first col_duration raw_duration native_duration body_duration".split()


def mean(x):
    return float(np.mean(x)) if x else None


def summary(scope, group, n):
    d = dict(
        **scope,
        total=n,
        paired=len(group),
        failed=n - len(group),
        progress_count=sum(r["progress_ok"] for r in group),
        stopped=sum(r["wait"] > 0 for r in group),
        moving_end=sum(r["end_v"] > 0.05 for r in group),
        triggered=Counter(r["method"] for r in group),
        reasons=Counter(r["reason"] for r in group),
    )
    for k in RISKS:
        d[k] = sum(x[k] for x in group)
    for k in NUM:
        a = [r[k] for r in group if r[k] is not None]
        d["mean_" + k] = mean(a)
        d["max_" + k] = max(a, default=None)
    for k in ("triggered", "reasons"):
        d[k] = json.dumps(d[k], sort_keys=True)
    return d


def add(frames, area, ids, agg, trans, changes, details):
    ext = area["seed"] != 0
    for mode in ["P"] + EXTRA if ext else MAIN:
        agg.append(
            summary(
                dict(**area, mode=mode),
                [frames[k][mode] for k in ids if mode in frames[k]],
                len(ids),
            )
        )
    for name in ["G-T", "P-OUT", "T-OUT"] if ext else PAIRS:
        u, w = name.split("-")
        pairs = [
            (frames[k][u], frames[k][w])
            for k in ids
            if u in frames[k] and w in frames[k]
        ]
        common = dict(
            **area,
            pair=name,
            total=len(ids),
            valid=len(pairs),
            unknown=0,
            failed=len(ids) - len(pairs),
        )
        diff = {**common}
        for field in NUM:
            vals = [
                b[field] - a[field]
                for a, b in pairs
                if b[field] is not None and a[field] is not None
            ]
            diff[field + "_delta"] = mean(vals)
            diff[field + "_n"] = len(vals)
        diff.update(
            improved=sum(b["S"] > a["S"] for a, b in pairs),
            lower=sum(b["S"] < a["S"] for a, b in pairs),
            unchanged_plan=sum(b["plan_hash"] == a["plan_hash"] for a, b in pairs),
        )
        changes.append(diff)
        for flag in RISKS:
            count = Counter((a[flag], b[flag]) for a, b in pairs)
            trans.append(
                dict(
                    **common,
                    risk=flag,
                    n00=count[0, 0],
                    n01=count[0, 1],
                    n10=count[1, 0],
                    n11=count[1, 1],
                )
            )
        if area["scene"] == "ALL" and area["subset"] == "all":
            for a, b in pairs:
                details.append(
                    dict(
                        artifact=b["artifact"],
                        pair=name,
                        branch=b["branch"],
                        name=b["name"],
                        reason=b["reason"],
                        method=b["method"],
                        before_event=b["before_event"],
                        introduced="|".join(k for k in RISKS if not a[k] and b[k]),
                        removed="|".join(k for k in RISKS if a[k] and not b[k]),
                        **{k: str(a[k]) + str(b[k]) for k in RISKS},
                        **{
                            k + "_delta": b[k] - a[k]
                            if a[k] is not None and b[k] is not None
                            else None
                            for k in NUM
                        },
                        **{
                            id + "_" + k: q[k]
                            for id, q in [("from", a), ("to", b)]
                            for k in (
                                "col_first",
                                "target",
                                "side",
                                "native_first",
                                "body_first",
                                "col_duration",
                                "min_native",
                            )
                        },
                    )
                )


def main():
    group = defaultdict(dict)
    for r in rows(TAB / "modes.csv"):
        for k in set(
            NUM
            + RISKS
            + [
                "replicate",
                "step",
                "before_event",
                "progress_ok",
                "first_c",
                "first_r",
                "dense_stopped_ms",
                "dense_terminal_v",
                "interpolated_hit",
            ]
        ) - {"halo_c", "halo_r", "road_grid"}:
            r[k] = float(r[k]) if r[k] else None
        r["halo_c"] = int(r["first_c"] > 0)
        r["halo_r"] = int(r["first_r"] > 0)
        r["road_grid"] = int(r["min_road"] <= 0)
        for field in RISKS:
            r[field] = int(r[field])
        group[r["artifact"]][r["mode"]] = r
    sets = defaultdict(list)
    edge = []
    s4 = []
    case = []
    turns = []
    timing = []
    for art, g in group.items():
        if art[-1] != "0":
            g["P"] = group[art[:-1] + "0"]["P"]
        p = g["P"]
        out = g["OUT"]
        b = out["branch"]
        seed = int(out["replicate"])
        scene = out["scene"]
        step = int(out["step"])
        for tag in ["ALL", scene]:
            sets[b, seed, tag, "all"].append(art)
            if out["before_event"]:
                sets[b, seed, tag, "pre_history"].append(art)
        if scene == "S4":
            for a, z in [(9, 60), (12, 60)]:
                if a <= step <= z:
                    sets[b, seed, scene, f"{a}-{z}"].append(art)
        if seed == 0 and (
            p["native_collision"] or out["native_collision"] or scene == "S4"
        ):
            with np.load(ROOT / "post" / b / art / "frames.npz") as f:
                gap = f[out["alias"] + "_native_gap"]
                tg = f["P_native_gap"]
                latest = float(gap[-1])
            kind = (
                ("removed" if p["native_collision"] else "absent")
                if not out["native_collision"]
                else ("retained" if p["native_collision"] else "new")
            )
            dt = out["lead_s"] if type(out["lead_s"]) == float else float(out["lead_s"])
            offset = dt - float(p["lead_s"])
            end = bool(out["col_first"] and out["col_first"] >= 5.9)
            row = dict(
                artifact=art,
                branch=b,
                scene=scene,
                step=step,
                method=out["method"],
                result=kind,
                p_t=p["col_first"],
                out_t=out["col_first"],
                p_id=p["target"],
                out_id=out["target"],
                p_side=p["side"],
                out_side=out["side"],
                p_duration=p["col_duration"],
                out_duration=out["col_duration"],
                p_min=p["min_native"],
                out_min=out["min_native"],
                lead_1p5=offset,
                strategy="ahead"
                if offset > 0.2
                else "yield"
                if offset < -0.2
                else "hold",
                wait=out["wait"],
                station_delta=out["end_s"] - p["end_s"],
                end_v=out["end_v"],
                progress_ok=out["progress_ok"],
                p_tail_gap=tg[-1],
                final_gap=latest,
                last_half_min=gap[-6:].min(),
                tail_closing=int(latest < gap[-6] - 0.01),
                near_edge=int(latest <= 0.5),
                tail_first=int(end),
                p_tail_first=int((p["col_first"] or 0) >= 5.9),
                delay_s=out["col_first"] - p["col_first"]
                if out["col_first"] and p["col_first"]
                else None,
                after_horizon="UNKNOWN",
                interpolated_box_hit=int(out["interpolated_hit"]),
                P_buffer=int(p["first_c"]),
                OUT_buffer=int(out["first_c"]),
            )
            edge.append(row)
            if scene == "S4":
                s4.append(row)
        if scene == "S5":
            for mode in ("G", "T", "OUT"):
                m = g[mode]
                case.append(
                    dict(
                        artifact=art,
                        name=m["name"],
                        mode=mode,
                        seed=seed,
                        method=m["method"],
                        F=m["F"],
                        end_s=m["end_s"],
                        S=m["S"],
                        Q=m["Q"],
                        collision=m["native_collision"],
                        native_road_fail=m["native_road_fail"],
                        body_road_fail=m["body_road_fail"],
                        dense_review=m["dense_review"],
                        flags=m["dense_flags"],
                        lateral=m["dense_lat"],
                        maximum_joint=m["dense_joint"],
                        native_t0=m["native_t0"],
                        body_t0=m["body_t0"],
                        recovery=m["native_recovery"],
                        margin=m["body_min"],
                    )
                )
    ag = []
    tr = []
    ab = []
    for (b, seed, scene, subset), ids in sets.items():
        add(
            group,
            dict(branch=b, seed=seed, scene=scene, subset=subset),
            ids,
            ag,
            tr,
            ab,
            turns,
        )
    write("aggregate", ag)
    write("risk_transitions", tr)
    write("ablation", ab)
    write("paired", turns)
    write("introduced", [r for r in turns if r["introduced"]])
    write("S4_windows", s4)
    write("horizon", edge)
    write("S5_seeds", case)
    write("disappeared", [r for r in edge if r["result"] == "removed"])
    times = rows(TAB / "timings.csv")
    for branch in ["E", "D"]:
        for sub in ("main", "extra"):
            records = [
                r
                for r in times
                if r["branch"] == branch
                and (int(r["replicate"]) == 0) == (sub == "main")
            ]
            for key in list(times[0])[8:]:
                a = [float(r[key]) for r in records if r[key]]
                if not a:
                    continue
                timing.append(
                    dict(
                        branch=branch,
                        scope=sub,
                        field=key,
                        unit="KiB" if key == "rss_kib" else "ms",
                        n=len(a),
                        mean=np.mean(a),
                        p50=np.median(a),
                        p95=np.percentile(a, 95),
                        p99=np.percentile(a, 99),
                        max=max(a),
                        over100=sum(i > 100 for i in a) / len(a)
                        if key != "rss_kib"
                        else None,
                    )
                )
    write("latency", timing)
    print(len(ag), len(tr), len(ab), len(turns))
    for r in ag:
        if r["scene"] == "ALL" and r["mode"] == "OUT" and not r["seed"]:
            print(
                [
                    r[k]
                    for k in (
                        "branch",
                        "subset",
                        "paired",
                        "native_collision",
                        "native_road_fail",
                        "body_road_fail",
                        "dense_review",
                        "triggered",
                    )
                ]
            )


if __name__ == "__main__":
    main()
