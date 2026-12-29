"""Local O 0fceec9 reference check. Preserve the native value, never replace it."""
import math
from .common import require, one

FLAGS = ("collision_any", "collision_front", "collision_lateral", "collision_rear",
         "offroad", "left_corridor_laterally")
NEED = FLAGS + ("dist_to_gt_trajectory", "gt_dist_traveled_m", "progress_rel_to_total")
EXTRA = ("progress", "progress_rel", "lateral_dist_to_gt_trajectory", "dist_traveled_m",
         "wrong_lane", "eval_relevant", "open_loop_collision", "min_distance_to_lane_boundary_m",
         "min_distance_to_obstacle_m", "safety_monitor_triggered", "img_is_black")


def finite(x):
    return isinstance(x, (float, int)) and math.isfinite(x)


def score(g, p, fault, offroad, lateral):
    require(all(finite(x) for x in (g, p, fault, offroad, lateral)), "Missing score input")
    require(g >= 0 and all(x in (0, 1) for x in (fault, offroad, lateral)), "Invalid score input")
    progress = 1.0 if g < 5 else min(1.0, max(p, 0.0)/.8)
    return progress, 0.0 if (fault or offroad or lateral) else progress


def interval(rows, field):
    """Count contiguous mask runs. Direction changes need not start new contacts."""
    flags = [r[field] for r in rows]
    name="flag_blocks" if field in ("fault","fault_or_off") else "episodes"
    count=sum(int(f and (i==0 or not flags[i-1] or rows[i]["ts"]-rows[i-1]["ts"]!=100000))
              for i,f in enumerate(flags))
    return dict(any=int(any(flags)),sampled_points=sum(flags),
                first_s=next(((r["ts"]-rows[0]["ts"])/1e6 for r in rows if r[field]), None),
                duration_s=sum(1 for a,b in zip(rows, rows[1:]) if a[field] and b["ts"]-a["ts"]==100000)/10,
                **{name:count})


def evaluate_official(long_rows, summary, cfg, expected_steps=None):
    failed = summary.get("n_failed_rollouts")
    require(type(failed) is int and failed == 0, "Technical failure or invalid n_failed_rollouts")
    r = one(summary["rollouts"], "native rollout")
    require(r.get("score_metrics") and finite(r.get("score")), "No scored native rollout")
    spec = cfg["scene_score"]
    signature = (spec["progress_saturation_threshold"], spec["min_gt_distance_for_full_score_m"],
                 cfg["aggregation_modifiers"]["max_dist_to_gt_trajectory"])
    require(signature == (.8, 5, 4), "Score version mismatch. Preserve native data and check configuration")
    by_time, all_fields, unknown = {}, set(), set()
    for d in long_rows:
        require(d["rollout_id"] == r["rollout_id"], "Mismatched rollout_id")
        key = d["name"]
        all_fields.add(key)
        if key not in NEED + EXTRA:
            continue
        t = int(d["timestamps_us"])
        rec = by_time.setdefault(t, {"ts": t})
        if not d["valid"]:
            if d.get("invalid_is_unknown"):
                unknown.add(t)
            continue
        require(key not in rec, f"Duplicate field {key} at {t}")
        rec[key] = d["values"] if finite(d["values"]) else None
    starts = [t for t in by_time if (by_time[t].get("eval_relevant") or 0) > 0]
    require(starts, "No valid handover marker. Do not treat warmup as driving")
    t0 = min(starts)
    rows = [by_time[t] for t in sorted(by_time) if t >= t0]
    require(len(rows) >= 2, "Insufficient post-handover data")
    for row in rows:
        require(all(finite(row.get(k)) for k in NEED), "Incomplete full-window safety or progress data")
        require(all(row[k] in (0, 1) for k in FLAGS), "Invalid event value")
        require(bool(row["collision_any"]) == any(row[k] for k in FLAGS[1:4]), "Inconsistent collision union")
        row["fault"] = int(row["collision_front"] or row["collision_lateral"])
        row["any_or_off"] = int(row["collision_any"] or row["offroad"])
        row["fault_or_off"] = int(row["fault"] or row["offroad"])
        row["t_s"] = (row["ts"]-t0)/1e6
    cut = next((i for i, x in enumerate(rows)
                if x["any_or_off"] or x["dist_to_gt_trajectory"] >= 4), len(rows)-1)
    last = rows[cut]
    kept = rows[:cut+1]
    require(not any(x["ts"] in unknown for x in kept), "Unknown value in scored window")
    for i, row in enumerate(rows):
        row["in_score"] = i <= cut
    g, p = last["gt_dist_traveled_m"], last["progress_rel_to_total"]
    h = {key: int(any(x[key] for x in kept)) for key in ("fault", "offroad", "left_corridor_laterally")}
    progress, recomputed = score(g, p, *h.values())
    ref = dict(progress_clipped_rel=p, gt_dist_traveled_m=g, progress_score=progress,
               collision_at_fault=h["fault"], offroad=h["offroad"],
               left_corridor_laterally=h["left_corridor_laterally"])
    matches = {k: finite(r["score_metrics"].get(k)) and abs(r["score_metrics"][k]-v) <= 1e-9
               for k, v in ref.items()}
    checks = dict(score_exact=abs(r["score"]-recomputed) <= 1e-9 and all(matches.values()),
                  clock_10hz=all(b["ts"]-a["ts"] == 100000 for a, b in zip(rows, rows[1:])),
                  planned_duration=expected_steps is not None and len(rows)-1 == expected_steps,
                  mask_continuous=all((x.get("eval_relevant") or 0) > 0 for x in rows))
    fields = FLAGS+("fault", "any_or_off", "fault_or_off")
    report = dict(official_U=r["score"], recomputed_U=recomputed,
                  absolute_delta=abs(r["score"]-recomputed), native_fields=len(all_fields),
                  native_components=ref, components_agree=matches,
                  official_end_s=last["t_s"], recorded_end_s=rows[-1]["t_s"],
                  score_frames=len(kept), full_frames=len(rows), expected_driven_steps=expected_steps,
                  end_triggers=[k for k in ("collision_any", "offroad") if last[k]]
                     + (["reference_distance"] if last["dist_to_gt_trajectory"] >= 4 else []),
                  in_score={k: interval(kept, k) for k in fields},
                  after_handover={k: interval(rows, k) for k in fields},
                  max_reference_distance_m=max(x["dist_to_gt_trajectory"] for x in rows),
                  checks=checks)
    return report, rows


def pdms_style(values):
    keys = ["NC", "DAC", "TTC", "EP", "Comfort"]
    absent = [k for k in keys if not finite(values.get(k))]
    for k in keys:
        if k not in absent:
            require(0 <= values[k] <= 1, "PDMS-style input outside [0,1]")
    s = None
    if not absent:
        s = values["NC"]*values["DAC"]*(5*values["TTC"]+5*values["EP"]+2*values["Comfort"])/12
    return {"value":s, "missing":absent, "components":{k:values.get(k) for k in keys}}
