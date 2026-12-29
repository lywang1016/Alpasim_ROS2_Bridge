"""Post-seal evaluator. No imports from this module in any planning container."""

import numpy as np
import evaluate
import scene_checks
from a_pilot import native, telemetry, metrics, geometry, event_qc
from a_pilot.common import readj, savej, table, safe, require
from a_pilot.qc_restore import read_csv
from release import ROOT
from step_C.online_c02.clock import Clock


def evidence(job, out, clock, asset):
    raw = native.layout(job / "native")
    out.mkdir()
    first, last = clock["first"], clock["last"]
    boundary = Clock(first, clock["planned_last"], clock["source_last"])
    require(
        (last, clock["intervals"]) == (boundary.last, boundary.intervals),
        "common cutoff differs",
    )
    window, rows = native.official(raw, out, boundary.intervals)
    require(all(window["checks"].values()) and rows[-1]["ts"] == last, "scoring clock")
    savej(out / "summary.json", dict(score=window))
    verified = evaluate.official(raw, out, out / "aggregate")
    model = telemetry.records(job / "trace", "model")
    x, q, sim, cfg, actors = native.read_world(
        raw, asset, out, {t: r["index"] for t, r in model.items()}, terminal_us=last
    )
    require(np.array_equal(x["t_us"], [r["ts"] for r in rows]), "official/ASL clocks")
    require(
        q["same_decision_grid"]
        and q["camera_checks"]
        and q["prefix_controls"] == 22
        and q["calibration_count"] == 6,
        "camera or clock",
    )
    side = telemetry.trace_summary(
        job / "trace", x, read_csv(out / "camera-times.csv"), out, terminal_us=last
    )
    require(side["instrumented"], "telemetry alignment")
    gt = sim.ego_recorded_ground_truth_trajectory
    line = gt.to_linestring()
    reach = float(
        line.project(gt.interpolate_to_timestamps(np.array([last])).to_point())
    )
    denominator = reach if reach > 0 else line.length
    require(denominator > 0, "zero GT projection denominator")
    error = max(
        abs(r["progress"] * line.length / denominator - r["progress_rel_to_total"])
        for r in rows
    )
    require(error < 1e-7, "native progress denominator")
    savej(
        out / "denominator.json",
        dict(gt_line_m=line.length, reachable_gt_m=reach, max_delta=error),
    )
    p = readj(ROOT / "step_A/protocol.json")
    motion, mt = metrics.motion(x, p)
    plans, steps = metrics.plans(x | dict(a=x["issued"], a_q=x["issued_q"]))
    table(out / "motion.csv", mt)
    table(out / "matched.csv", plans["matched_windows"])
    table(out / "roots.csv", steps)
    snapshots = []
    geo, proximity, contacts, _ = geometry.measure(
        sim, rows, actors, p, [], snapshots=snapshots
    )
    events, pairs = event_qc.analyze(
        rows,
        snapshots,
        proximity,
        motion["travel_m"] / 1000,
        geo["threshold_s"],
        geo["ttc_cap_s"],
        complete=True,
    )
    table(out / "pairs.csv", pairs, event_qc.PAIR_COLUMNS)
    table(out / "proximity.csv", proximity)
    savej(out / "contacts.json", contacts)
    t = x["t_us"]
    maps, _, areas = scene_checks.layers(
        asset,
        verified["scene_id"].removeprefix("clipgt-"),
        sim,
        t,
        0,
        x["box"],
        actors,
        mt,
        p["stop_mps"],
        out,
    )
    pet = {
        k: scene_checks.screen_pet(sim, t, x[v], actors, areas, out, k)
        for k, v in (("reference", "gt"), ("executed", "box"))
    }
    dynamic = {a["id"] for a in actors if a["static"] is False}
    distances = []
    for ts in t:
        at = sim.actor_polygons.get_polygons_at_time(int(ts))
        ego = at.boxes[at.get_idx_for_agent("EGO")].footprint
        distances.append(
            min(
                (
                    ego.distance(at.boxes[i].footprint)
                    for i, a in enumerate(at.agent_ids)
                    if str(a) in dynamic
                ),
                default=None,
            )
        )
    wrong = [r.get("wrong_lane") for r in rows[:-1]]
    stop = scene_checks.stopped_intervals(mt)
    measures = dict(
        motion=motion,
        first_step=plans["executed_first_step"],
        matched=plans["matched_windows"],
        execution=q,
        telemetry=side,
        geo=geo,
        events=events,
        score=window,
        official=verified,
        pet=pet,
        maps=maps,
        stopped=stop,
        wrong_lane_s=sum(v == 1 for v in wrong) / 10
        if any(v in (0, 1) for v in wrong)
        else None,
        wrong_lane_valid_s=sum(v in (0, 1) for v in wrong) / 10,
        dynamic_min_m=min((v for v in distances if v is not None), default=None),
        observed_dynamic=sum(v is not None for v in distances),
        denominator=readj(out / "denominator.json"),
    )
    savej(out / "measures.json", measures)
    return safe(measures)


def values(m):
    # Aggregate only at the final stage. Nulls retain their opportunity denominators.
    h = m["official"]
    s = h["score_metrics"]
    w = m["score"]
    full = w["after_handover"]
    ev = m["events"]
    r = ev["rollout"]
    y, z, ab = [
        int(s[k]) for k in ("collision_at_fault", "offroad", "left_corridor_laterally")
    ]
    b = ev["collision_time_blocks"]
    row = dict(
        X=h["score"],
        Y=y,
        Z=z,
        AA=max(y, z),
        AB=ab,
        AC=h["dist_traveled_m"],
        AD=s["gt_dist_traveled_m"],
        AE=s["progress_clipped_rel"],
        AF=s["progress_rel"],
        AG=s["progress_score"],
        AH=s["dist_to_gt_trajectory"],
        AI=s["lateral_dist_to_gt_trajectory"],
        AJ=h["score_end_s"],
        AK=w["absolute_delta"],
        AL=int(r["collision"]),
        AM=int(r["fault"]),
        AN=int(r["offroad"]),
        AO=int(r["fault_or_off"]),
        AP=int(r["any_or_off"]),
        AQ=int(r["fault_or_off"] and not (y or z)),
        AR=int(bool(y or z or ab or r["fault_or_off"])),
        AS=m["motion"]["travel_m"],
        AT=w["recorded_end_s"],
        AU=full["collision_any"]["duration_s"],
        AV=full["fault"]["duration_s"],
        AW=full["collision_any"]["first_s"],
        AX=b["total"],
        AY=b["at_onset"],
        AZ=b["ever"],
        BA=ev["pair_episodes"]["total"],
        BB=ev["pair_episodes"]["ever"],
        BC=ev["pair_directions"]["front"],
        BD=ev["pair_directions"]["lateral"],
        BE=ev["pair_directions"]["rear"],
        BF=m["dynamic_min_m"],
        BG=m["geo"]["min_static_clearance_xy_m"],
        BH=m["geo"]["static_frames"],
    )
    for phase, cols in zip(
        ("full", "before_first_contact", "outside_contact", "during_contact"),
        ("BI BJ BK BL BM", "BN BO BP BQ BR", "BS BT BU BV BW", "BX BY BZ CA CB"),
        strict=True,
    ):
        v = ev["ttc"][phase]
        for key, field in zip(
            cols.split(),
            ("valid_s", "below_s", "unknown_s", "censored_s", "min_measured_s"),
            strict=True,
        ):
            row[key] = v[field]
    low = ev["ttc"]["full"]["below_any"]
    row.update(CC=int(low) if low is not None else None, CD=int(row["BI"] > 0))
    for cols, key in (
        ("CE CF CG CH CI CJ CK", "reference"),
        ("CL CM CN CO CP CQ CR", "executed"),
    ):
        items = m["pet"][key]
        obs = [r["pet_s"] for r in items if r["pet_s"] is not None]
        counts = [
            sum(r["status"] == s for r in items)
            for s in ("censored", "overlap", "coverage_gap")
        ]
        row.update(
            zip(
                cols.split(),
                [
                    len(items),
                    len(obs),
                    *counts,
                    min(obs, default=None),
                    sum(obs) / len(obs) if obs else None,
                ],
                strict=True,
            )
        )
    mo = m["motion"]
    speed = mo["signals"]["speed_mps"]
    stops = [
        x
        for x in m["maps"]["stop_samples"]
        if x["approach_samples"] >= 2
        and (x["index"] > x["approach_samples"] or x["threshold_met"])
    ]
    row.update(
        CS=mo["along_recorded_net_m"],
        CT=mo["reference_net_m"],
        CU=speed["mean"],
        CV=speed["max"],
        CW=mo["stop_s"],
        CX=mo["stop_episodes"],
        CY=sum(z["moving_again_s"] is not None for z in m["stopped"]),
        CZ=m["wrong_lane_s"],
        DA=len(stops) if m["maps"]["matched_rails"] else None,
        DB=sum(not x["threshold_met"] for x in stops) if stops else None,
        DC=None,
        DD=None,
        DE=None,
        DF=None,
    )
    for name, keys in zip(
        (
            "a_lon_mps2",
            "a_lat_mps2",
            "jerk_lon_mps3",
            "jerk_lat_mps3",
            "yaw_rate_radps",
        ),
        (("DH", "DI"), ("DJ", "DK"), ("DL", "DM"), ("DN", "DO"), ("DP", "DQ")),
        strict=True,
    ):
        row[keys[0]] = mo["signals"][name]["rms"]
        row[keys[1]] = mo["signals"][name]["peak_abs"]
    err = m["first_step"]
    q = m["execution"]
    control = q["command_stats"]["driven_commands"]
    row.update(
        DR=mo["hard_brake_episodes"],
        DS=mo["hard_brake_s"],
        DT=mo["max_deceleration_mps2"],
        DU=err["xy_m"]["mean"],
        DV=err["xy_m"]["p95_abs"],
        DW=err["lateral_m"]["rms"],
        DX=err["speed_mps"]["rms"],
        DY=control["u_steering_angle"]["rms"],
        DZ=control["u_longitudinal_actuation"]["rms"],
        EA=q["decisions"],
        EB=q["controls"],
        EC=q["solver_failure_steps"],
        ED=q["coerced_steps"],
        EE=q["measured_tie_breaks"],
    )
    for keys, v in zip(
        ("EF EG EH EI", "EJ EK EL EM", "EN EO EP EQ", "ER ES ET EU"),
        m["matched"],
        strict=True,
    ):
        for k, f in zip(
            keys.split(),
            ("all_n", "matched_n", "matched_ADE_m", "matched_FDE_m"),
            strict=True,
        ):
            row[k] = v[f]
    end = m["matched"][-1]
    row.update(
        EV=end["matched_t0_mean_m"],
        EW=end["matched_displacement_ADE_m"],
        EX=end["matched_displacement_FDE_m"],
    )
    return row
