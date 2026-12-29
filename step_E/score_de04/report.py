"""Join only sealed DE04 pairs. Fixed inputs and re-optimised historical frames stay separate."""

from collections import Counter, defaultdict
from pathlib import Path
import csv
import os
import sys
import numpy as np
from verify import rows, read, check
from step_D.online_de04.protocol import ORDER

P, O, T, G, ORIG = [Path(os.environ[n]) for n in ("P", "O", "T", "G", "ORIG")]
ROOT = O / "closed_loop"
TABLE = O / "tables"
SCENES = ("S1c", "S2", "S3", "S4", "S5")
GROUPS = "BCDE"
SCALARS = "U_common collision_any fault offroad collision_any_frames offroad_frames progress_at_end progress_scored driven_xy_m v_last_mps a_rms_mps2 jerk_rms_mps3 steer_rate_rms_rad_s planning_ms planning_p95_ms chain_ms optimizer_ms body_touch_frames halo_frames p_raw out_raw".split()


def write(name, data, columns=()):
    data = list(data)
    with (TABLE / (name + ".csv")).open("w", newline="") as f:
        names = list(dict.fromkeys(list(columns) + [k for r in data for k in r]))
        writer = csv.DictWriter(f, fieldnames=names, restval="NA")
        writer.writeheader()
        writer.writerows(
            {k: v if v is not None else "NA" for k, v in r.items()} for r in data
        )


def mean(values):
    return float(np.mean(values)) if len(values) else None


def values(rs, name):
    return [float(r[name]) for r in rs if r.get(name) not in ("NA", "", None)]


def ave(rs, name):
    return mean(values(rs, name))


def total(rs, name):
    return int(sum(values(rs, name)))


def fmt(x, d=4):
    return "NA" if x is None or x == "NA" else f"{float(x):.{d}f}"


def path_stats(label, gate):
    live = Path(gate["job"]) / "live"
    rows = []
    if label[0] in "BC":
        return rows
    for p in sorted(live.glob("search_*.json")):
        a = read(p)
        i = int(p.stem.split("_")[-1])
        solver = a["r27"]
        r = a["results"]
        mode = "G" if a["calls"] else "Z0"
        ref = r.get(mode)
        s = solver["selected"] if solver else -1
        picked = solver["all_trials"][s] if s >= 0 else None
        m = a["metrics"].get(mode, {})
        status = a["metrics"]["S_v2"]
        rows.append(
            dict(
                label=label,
                step=i,
                called=a["calls"],
                repair_only=int(status["all_infeasible"]),
                reasons="|".join(a["reasons"]),
                selected=s,
                fit_fix=a["fit_fix"],
                rejection=status["fit_rejection"],
                produced=int(s >= 0),
                valid=int(bool(solver and solver["valid"])),
                max_k=m.get("max_k"),
                max_offset=m.get("max_offset"),
                length=m.get("length"),
                reference=mode,
                checked=picked["checked"] if picked else None,
                geometric_feasible=int(bool(picked and picked["feasible"])),
                has_axis=int("length" in m),
                reference_available=int(bool(ref)),
                reference_F=ref["F"] if ref else None,
                reference_road=ref["road_ok"] if ref else None,
                st=a["st_calls"],
                option_ok=int(bool(r.get(a["branch"]))),
                F_recovered=int(bool(r["OUT"] and r["OUT"]["F"])),
                method=a["method"],
                actual_issue=int(i < gate["intervals"]),
            )
        )
    return rows


def attempt_rows():
    attempts = []
    for req in sorted((P / "runs").glob("*/*/request.json")):
        job = req.parent
        label = job.parent.name
        n = (
            sum(1 for _ in (job / "live/choices.jsonl").open())
            if (job / "live/choices.jsonl").is_file()
            else 0
        )
        g = (
            read(P / "reviews" / label / "gate.json")
            if (P / "reviews" / label / "gate.json").is_file()
            else {}
        )
        attempts.append(
            dict(
                label=label,
                path=str(job),
                directory=job.name,
                seed=read(req)["seed"],
                status=g.get("status", "pending")
                if str(job) == g.get("job")
                else "technical_or_other",
                finished=int((job / "finished.json").exists()),
                choices=n,
                stop=int((job / "live/no_output.json").exists()),
            )
        )
    return attempts


def collect(labels):
    sessions = []
    allsteps = []
    allnodes = []
    allstages = []
    first = Counter()
    rejected = Counter()
    recovery = []
    contacts = []
    trade = []
    for label in labels:
        folder = ROOT / label
        g = read(P / "reviews" / label / "gate.json")
        group, run = label.split("-")
        base = dict(
            label=label,
            group=group,
            run=run,
            status=g["status"],
            session=g["session"],
            nodes=g["nodes"],
            intervals=g["intervals"],
            U_common="NA",
            seal=g["seal"],
        )
        if g["status"] != "PASS":
            sessions.append(base)
            continue
        check(read(folder / "export.json")["seal"] == g["seal"], "receipt")

        def load(file):
            return rows(folder / (file + ".csv"))

        (o,) = load("outcome")
        stages = path_stats(label, g)
        allstages.extend(stages)
        decisions = load("decisions")
        allsteps.extend(decisions)
        pilot = load("pilot")
        allnodes.extend([z | dict(label=label) for z in pilot])
        actions = decisions[:-1]
        checks = load("delivery")
        costs = load("costs")[:-1]
        risk = load("plan_risk")
        shape = load("optimizer")
        moves = load("road")
        episodes = read(folder / "segments.json")
        for event in read(folder / "episodes.json"):
            first_fault = event["first_fault_us"]
            contacts.append(
                event
                | dict(
                    last_step=(event["last_us"] - int(o["first_decision_us"]))
                    // 100000,
                    first_fault_step=None
                    if first_fault is None
                    else (first_fault - int(o["first_decision_us"])) // 100000,
                    score_end_step=(
                        int(o["score_end_us"]) - int(o["first_decision_us"])
                    )
                    // 100000,
                    first_in_score=int(event["start_us"] <= int(o["score_end_us"])),
                    fault_in_score=int(
                        first_fault is not None
                        and first_fault <= int(o["score_end_us"])
                    ),
                    U=o["U_common"],
                )
            )
        recovery.extend(episodes)
        for phase in [
            "body_touch",
            "body_halo",
            "grid_touch",
            "grid_halo",
            "offroad",
            "collision_any",
        ]:
            spans = [e for e in episodes if e["kind"] == phase]
            base.update(
                {
                    phase + "_episodes": len(spans),
                    phase + "_recovered": sum(not e["right_censored"] for e in spans),
                    phase + "_first_clear_s": spans[0]["time_to_first_clear_s"]
                    if spans
                    else None,
                }
            )
        cycle = np.array(
            [
                sum(
                    float(row[k])
                    for k in ("snapshot_ms", "score_ms", "optimizer_ms", "prepare_ms")
                )
                for row in costs
            ]
        )
        base.update(o)
        base.update(
            planning_ms=cycle.mean(),
            planning_median_ms=np.median(cycle),
            planning_p95_ms=np.percentile(cycle, 95),
            optimizer_ms=ave(costs, "optimizer_ms"),
            chain_ms=ave(costs, "chain_ms"),
            hook_ms=ave(costs, "hook_ms"),
            control_over_100ms=int((cycle > 100).sum()),
            control_n=len(checks),
            exact_mpc=total(checks, "out_mpc"),
            max_reference_m=g["max_ref_m"],
            max_reference_rad=g["max_ref_rad"],
            body_min_gap_m=min(values(moves, "gap_m")),
            body_touch_frames=total(moves, "body_touch"),
            halo_frames=total(moves, "body_halo"),
            body_exposure_m_s=sum(max(0, 0.5 - v) for v in values(moves, "gap_m"))
            * 0.1,
            raw_contacts=len(read(folder / "episodes.json")),
            traces=read(folder / "export.json")["rows"],
        )
        for tag, prefix in [("P", "p"), ("OUT", "out")]:
            rs = [r for r in risk if r["plan"] == tag]
            check(len(rs) == g["intervals"], "risk")
            for field, key in [
                ("grid_obs_tick", "raw"),
                ("grid_road_tick", "raw_road"),
                ("native_collision_tick", "native_future_collision"),
                ("native_offroad_tick", "native_future_offroad"),
                ("halo_road_tick", "road_hit"),
                ("halo_obs_tick", "obs_hit"),
            ]:
                base[prefix + "_" + key] = sum(float(r[field]) > 0 for r in rs)
        for k in (
            "all_infeasible",
            "repair_only",
            "all_obs_hit",
            "all_road_hit",
            "stomp_calls",
            "st_calls",
            "optimizer_adopted",
            "optimizer_eligible",
            "pool_legal",
            "pool_size",
            "pool_unknown_or_unsupported",
        ):
            base[k] = total(actions, k)
        for name in ("pure", "retain", "speed", "reshape", "zero_refit"):
            base[name] = sum(r["kind"] == name for r in actions)
        base["changed_wire"] = len(checks) - total(checks, "matches_parent")
        base["issued_nonzero_1cm"] = sum(
            d["kind"] == "reshape" and float(a["axis_max_offset"]) > 0.01
            for a, d in zip(shape, actions)
        )
        base["all_infeasible_nodes"] = total(decisions, "all_infeasible")
        base["timing_near_stop"] = sum(
            float(r["next_vx"]) < 0.5 for r in load("controls")[:-1]
        )
        for z in load("scores"):
            pop = "terminal" if int(z["step"]) == g["intervals"] else "action"
            for role in ["SDK", "winner"] if z["win"] == "1" else ["SDK"]:
                for kind in "cr":
                    first[group, run, pop, role, kind, int(z["first_" + kind])] += 1
        if group in "DE":
            for d in actions:
                rejected[group, run, "decision", d["decision_reason"]] += 1
                for n in ("p", "ref", "option", "out"):
                    if d.get(n + "_F") in (None, "NA"):
                        continue
                    for kind in "cr":
                        first[
                            group, run, "action", n, kind, int(d[n + "_first_" + kind])
                        ] += 1
                if d["kind"] != "retain":
                    row = dict(
                        label=label,
                        step=d["step"],
                        kind=d["kind"],
                        reason=d["decision_reason"],
                        p_eligible=d["p_eligible"],
                        first_r=d["p_first_r"],
                        out_first_r=d["out_first_r"],
                        first_c=d["p_first_c"],
                        out_first_c=d["out_first_c"],
                    )
                    for k in (
                        "integral_r_m_sec",
                        "integral_c_m_sec",
                        "peak_r_m",
                        "peak_c_m",
                        "risk_c",
                        "risk_r",
                        "comfort",
                        "progress",
                        "end_s",
                        "S",
                    ):
                        p, q = float(d["p_" + k]), float(d["out_" + k])
                        row.update({"P_" + k: p, "OUT_" + k: q, "delta_" + k: q - p})
                    row["small_gain_large_loss"] = int(
                        -0.02 <= row["delta_integral_r_m_sec"] <= 0
                        and row["P_integral_r_m_sec"] > 0
                        and row["delta_comfort"] <= -0.10
                    )
                    row["road_area_worse"] = int(row["delta_integral_r_m_sec"] > 1.0e-9)
                    row["road_peak_worse"] = int(row["delta_peak_r_m"] > 1.0e-9)
                    row["short_half"] = int(row["OUT_end_s"] < 0.5 * row["P_end_s"])
                    trade.append(row)
            for z in load("trace_index"):
                if z["key"] == "SDK":
                    continue
                tag = z["key"] if z["key"] in ("P", "G", "Z0") else "SEARCH"
                rejected[
                    group, run, tag, "eligible" if z["eligible"] == "1" else z["reject"]
                ] += 1
        sessions.append(base)
    write("sessions", sessions)
    write(
        "contacts",
        contacts,
        ["label", "actor", "first_step", "last_step", "first_kind"],
    )
    write("attempts", attempt_rows())
    write("steps", allsteps)
    write("pilot", allnodes)
    write("path_stages", allstages)
    write("tradeoffs", trade)
    write(
        "small_gain_large_loss",
        [v for v in trade if v["small_gain_large_loss"]],
        list(trade[0]) if trade else ("label", "step"),
    )
    write("recovery", recovery, ["label", "kind"])
    write(
        "first_touch",
        [
            dict(group=g, run=r, population=a, role=b, layer=k, first_tick=f, count=n)
            for (g, r, a, b, k, f), n in sorted(first.items())
        ],
    )
    write(
        "reasons",
        [
            dict(group=g, run=r, role=t, reason=w, count=n)
            for (g, r, t, w), n in sorted(rejected.items())
        ],
    )
    return sessions, allsteps, allstages, trade


def summarize(sessions, steps, stages, trade):
    summary = []
    hist = []
    compare = []
    port = []
    by_label = {s["label"]: s for s in sessions if s["status"] == "PASS"}
    for g in GROUPS:
        allruns = [s for s in sessions if s["group"] == g]
        valid = [s for s in allruns if s["status"] == "PASS"]
        nodes = [s for s in steps if s["label"][0] == g]
        ctrl = [s for s in nodes if s["issued"] == "1"]
        pool = [s for s in stages if s["label"][0] == g]
        forced = [s for s in pool if s["repair_only"]]
        t = [s for s in trade if s["label"][0] == g]
        for k, r in [("all_nodes", nodes), ("control", ctrl)]:
            counts = Counter(int(s["feasible"]) for s in r)
            hist.append(
                dict(
                    group=g,
                    population=k,
                    n=len(r),
                    **{"F" + str(i): counts[i] for i in range(7)},
                    six_halo_obs=total(r, "all_obs_hit"),
                    six_halo_road=total(r, "all_road_hit"),
                )
            )
        summary.append(
            dict(
                group=g,
                scheduled=5,
                official_fault=total(valid, "internal_fault"),
                official_offroad=total(valid, "internal_offroad"),
                completed=len(valid),
                full=int(len(valid) == 5),
                runs="|".join(s["run"] for s in valid),
                no_output=sum(s["status"] == "NO_VALID_OUTPUT" for s in allruns),
                nodes=len(nodes),
                controls=len(ctrl),
                F0=total(nodes, "all_infeasible"),
                F0_control=total(ctrl, "all_infeasible"),
                forced=len(forced),
                forced_geometry=total(forced, "geometric_feasible"),
                forced_st=total(forced, "st"),
                forced_restored=total(forced, "F_recovered"),
                forced_path_rate=ave(forced, "geometric_feasible"),
                forced_restore_rate=ave(forced, "F_recovered"),
                stomp=total(pool, "called"),
                returned=total(pool, "produced"),
                path_feasible=total(pool, "geometric_feasible"),
                st=total(pool, "st"),
                option_ok=total(pool, "option_ok"),
                adopted=total(ctrl, "optimizer_adopted"),
                issued_optimized=sum(
                    s["actual_issue"] and s["method"] not in ("P", "NO_VALID_OUTPUT")
                    for s in pool
                ),
                eligible_p=total(ctrl, "p_eligible"),
                controlled_change=total(valid, "changed_wire"),
                passed_mpc=total(valid, "exact_mpc"),
                comfort_flags=total(t, "small_gain_large_loss"),
                road_worse=total(t, "road_area_worse"),
                peak_worse=total(t, "road_peak_worse"),
                short_half=total(t, "short_half"),
                **{
                    n: total(valid, n)
                    for n in [
                        "pure",
                        "retain",
                        "speed",
                        "reshape",
                        "zero_refit",
                        "issued_nonzero_1cm",
                        "collision_any",
                        "offroad",
                        "fault",
                        "body_touch_frames",
                        "p_raw",
                        "out_raw",
                        "traces",
                    ]
                },
                **{
                    n: ave(valid, n)
                    for n in SCALARS
                    if n
                    not in (
                        "collision_any",
                        "offroad",
                        "fault",
                        "body_touch_frames",
                        "p_raw",
                        "out_raw",
                    )
                },
            )
        )
    for g, c in [("D", "B"), ("E", "C")]:
        comp = g + "-" + c
        pairs = []
        for r in SCENES:
            ref = by_label.get(c + "-" + r)
            new = by_label.get(g + "-" + r)
            if not (new and ref):
                compare.append(dict(pair=comp, run=r, supported=0))
                continue
            check(
                new["evaluation_end_us"] == ref["evaluation_end_us"]
                and new["first_decision_us"] == ref["first_decision_us"]
                and new["session"] != ref["session"],
                "pair",
            )
            rec = dict(
                pair=comp,
                run=r,
                supported=1,
                evaluation_end_us=new["evaluation_end_us"],
            )
            for key in SCALARS:
                x, y = float(ref[key]), float(new[key])
                rec.update({c + "_" + key: x, g + "_" + key: y, "delta_" + key: y - x})
            compare.append(rec)
            pairs.append(rec)
        port.append(
            dict(
                pair=comp,
                n=len(pairs),
                runs="|".join(r["run"] for r in pairs),
                u_wins=sum(r["delta_U_common"] > 1.0e-9 for r in pairs),
                u_losses=sum(r["delta_U_common"] < -1.0e-9 for r in pairs),
                **{"delta_" + k: ave(pairs, "delta_" + k) for k in SCALARS},
            )
        )
    write("groups", summary)
    write("feasible_histogram", hist)
    write("paired_scenes", compare)
    write("paired_summary", port)
    return summary, hist, compare, port


def offline_tables():
    fixed = rows(T / "all/de03_fixed_pairs.csv")
    by_key = defaultdict(dict)
    input_scores = {}
    for rec in rows(Path(os.environ["K"]) / "fixtures/pairs.csv"):
        input_scores[rec["label"], int(rec["step"]), rec["plan"]] = rec
    details = []
    for label in ("E-S5", "D-S5"):
        for m in rows(ORIG / "reviews" / label / "plans.csv"):
            by_key[label, int(m["step"])][m["plan"]] = m
    for r in fixed:
        lab = r["label"]
        i = int(r["step"])
        p, t = [by_key[lab, i][n] for n in ("P", "T")]
        for n, item in [("P", p), ("T", t)]:
            check(
                abs(float(input_scores[lab, i, n]["Q"]) - float(item["Q"])) < 1.0e-8,
                "old plan alignment",
            )
        dc = float(t["comfort"]) - float(p["comfort"])
        da = float(r["T_integral_m_sec"]) - float(r["P_integral_m_sec"])
        details.append(
            dict(
                **r,
                old_S_P=p["S"],
                old_S_T=t["S"],
                P_comfort=p["comfort"],
                T_comfort=t["comfort"],
                delta_comfort=dc,
                delta_road_area=da,
                delta_peak=float(r["T_peak_m"]) - float(r["P_peak_m"]),
                small_gain_large_loss=int(
                    r["new"] == "T"
                    and r["old"] == "P"
                    and -0.02 <= da <= 0
                    and dc <= -0.1
                ),
            )
        )
    write("fixed_de03_tradeoffs", details)
    return details


def main(partial=False):
    TABLE.mkdir(exist_ok=True)
    available = [
        label
        for label in ORDER
        if (ROOT / label / "export.json").is_file()
        or (
            (P / "reviews" / label / "gate.json").is_file()
            and read(P / "reviews" / label / "gate.json")["status"] != "PASS"
        )
    ]
    check(partial or len(available) == 20, "unverified sessions")
    results = collect(available)
    stats = summarize(*results)
    details = offline_tables()
    print(
        "tables",
        len(available),
        len(results[1]),
        len(results[2]),
        len(results[3]),
        len(details),
    )
    if not partial:
        from actor_s4 import measure

        measure(O)
        from narrative import document

        document(O, results, stats, details)
        from figures_de04 import figures

        figures(O, results, stats)


if __name__ == "__main__":
    main("--partial" in sys.argv)
