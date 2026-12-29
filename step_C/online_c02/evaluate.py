"""Common-endpoint ASL replay through the installed native evaluator and aggregator."""

import sys

from a_pilot.score import NEED, evaluate_official
from eval.accumulator import EvalDataAccumulator
from eval.aggregation import processing
from eval.aggregation.modifiers import RemoveTimestepsAfterEvent
from eval.scenario_evaluator import ScenarioEvaluator, SimulationResult
from eval.schema import EvalConfig
from omegaconf import OmegaConf

from .local import (
    DT_US,
    Path,
    a_job,
    config,
    get_source,
    layout,
    messages,
    np,
    os,
    pl,
    read,
    require,
    save,
    write,
)
from .validate import job_for


def reconstruct(raw, job, vm, cfg, last):
    acc = EvalDataAccumulator(cfg=cfg)
    request = None
    for e in messages(raw["asl"]):
        kind = e.WhichOneof("log_entry")
        if kind == "driver_request":
            request = e.driver_request.time_now_us
        acc.handle_message(e)
        if kind == "driver_return" and request == last:
            break
    require(request == last, "no terminal policy record")
    md = config(job / "native/run_metadata.yaml")
    inputs = acc.build_scenario_eval_input(run_uuid=md["run_uuid"], run_name=md["run_name"], vec_map=vm)
    sim = SimulationResult.from_scenario_input(inputs, cfg)
    require(sim.timestamps_us[-1] == last, "terminal inclusion")
    gt = sim.ego_recorded_ground_truth_trajectory
    line = gt.to_linestring()
    d = float(line.project(gt.interpolate_to_timestamps(np.array([last])).to_point()))
    df = ScenarioEvaluator(cfg).evaluate(inputs, score_candidates=True).metrics_df
    return df, d, line.length, sim


def evaluate(label):
    mode, r = label.split("-")
    job = a_job(r) if mode == "A" else job_for(label)
    clock, _, vm, info = get_source(r)
    dest = Path(os.environ["X"]) / "eval" / label
    dest.mkdir(parents=True, exist_ok=True)
    raw = layout(job / "native")
    cfg = OmegaConf.merge(EvalConfig, OmegaConf.load(raw["config"]))
    full = pl.read_parquet(raw["parquet"])
    original = read(raw["summary"])
    report, old = evaluate_official(full.to_dicts(), original, config(raw["config"]))
    require(
        report["checks"]["score_exact"]
        and old[-1]["ts"] == (clock.source_last if mode == "A" else clock.last),
        "native full",
    )
    df, d, g, sim = reconstruct(raw, job, vm, cfg, clock.last)
    require("offroad" in df["name"].to_list() and not cfg.candidate_trajectories.enabled, "native map")
    modifiers = [
        RemoveTimestepsAfterEvent(
            pl.col("dist_to_gt_trajectory") >= cfg.aggregation_modifiers.max_dist_to_gt_trajectory
        )
    ]
    agg = processing.aggregate_and_write_metrics_results_txt(
        df, additional_modifiers=modifiers, scene_score_config=cfg.scene_score
    )
    require(not agg.warnings, agg.warnings)
    processing.write_results_summary_json(
        agg.df_wide_avg_t,
        agg.df_wide_avg_t_clip_rollout,
        str(dest),
        failed_rollouts=[],
        scene_score_config=cfg.scene_score,
    )
    summary = read(dest / "results-summary.json")
    cur, rr = evaluate_official(df.to_dicts(), summary, config(raw["config"]), clock.intervals)
    require(cur["checks"]["score_exact"] and rr[-1]["ts"] == clock.last, "common score")
    print(
        label,
        cur["checks"],
        (rr[0]["ts"] - clock.first) // DT_US,
        len(rr),
        clock.nodes,
        d,
        g,
        flush=True,
    )
    delta = 0.0
    pdiff = 0.0
    for x, y in zip(rr, old):
        require(x["ts"] == y["ts"], "unmatched time")
        delta = max(
            delta,
            *(
                abs(x[z] - y[z])
                for z in (*NEED, "progress")
                if z != "progress_rel_to_total" or mode != "A"
            ),
        )
        den = d if d > 0 else g
        pdiff = max(pdiff, abs(x["progress"] * g / den - x["progress_rel_to_total"]))
        x["gt_line_m"] = g
        x["reachable_gt_m"] = d
        x["along_gt_m"] = x["progress"] * g
        x["old_progress_rel_to_total"] = y["progress_rel_to_total"]
    require(delta < 1e-7 and pdiff < 1e-7, (delta, pdiff))
    if mode != "A":
        require(abs(cur["official_U"] - report["official_U"]) < 1e-9, "native short replay")
    fields = (
        "collision_any",
        "collision_front",
        "collision_lateral",
        "collision_rear",
        "fault",
        "offroad",
        "left_corridor_laterally",
    )
    data = dict(
        label=label,
        group=mode,
        run=r,
        session=raw["asl"].parent.name,
        evaluation_end_us=clock.last,
        first_decision_us=clock.first,
        first_eval_us=rr[0]["ts"],
        score_end_us=rr[cur["score_frames"] - 1]["ts"],
        internal_nodes=cur["score_frames"],
        eval_nodes=len(rr),
        score_end_reason="+".join(cur["end_triggers"]) or "clock",
        U_common=cur["official_U"],
        U_native_full=report["official_U"] if mode == "A" else None,
        native_at_cut=report["official_U"] if mode != "A" else None,
        old_end_us=old[-1]["ts"],
        gt_line_m=g,
        reachable_gt_m=d,
        net_along_gt_m=rr[-1]["along_gt_m"] - rr[0]["along_gt_m"],
        progress_at_end=rr[-1]["progress_rel_to_total"],
        progress_scored=cur["native_components"]["progress_clipped_rel"],
        long_at_cut=rr[-1]["old_progress_rel_to_total"],
        internal_fault=cur["native_components"]["collision_at_fault"],
        internal_offroad=cur["native_components"]["offroad"],
        raw_check_max=delta,
        den_check_max=pdiff,
        reference_max_m=cur["max_reference_distance_m"],
    )
    for field in fields:
        block = cur["after_handover"][field]
        data[field] = block["any"]
        data[field + "_us"] = next((v["ts"] for v in rr if v[field]), None)
        data[field + "_frames"] = block["sampled_points"]
    write(dest / "times.csv", rr)
    df.write_parquet(dest / "common.parquet")
    save(dest / "checks.json", dict(original=report, common=cur))
    save(dest / "result.json", data)
    print(label, data["U_common"], data["U_native_full"], data["score_end_reason"], flush=True)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        evaluate(label)
