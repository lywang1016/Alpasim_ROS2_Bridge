"""Independent scoring and evidence reconstruction. Runs inside the pinned native environment."""

from pathlib import Path
import math
import numpy as np
import polars as pl
from omegaconf import OmegaConf
from eval.aggregation.main import _aggregate_metrics, RemoveTimestepsAfterEvent
from eval.schema import EvalConfig

from a_pilot import native, pipeline
from a_pilot.common import digest, readj, require, savej, one
from a_pilot.qc_restore import read_csv
import batch_results
import geometry_support
import review_pet
import scene_checks
import verify_tables

ROOT = Path(__file__).resolve().parent


def official(files, report, output):
    """Re-run the native reductions without video generation, then check the independent window."""
    output.mkdir()
    cfg = OmegaConf.merge(OmegaConf.structured(EvalConfig), OmegaConf.load(files["config"]))
    require(not cfg.allow_aggregation_with_failed_rollouts, "Partial official aggregation")
    raw = pl.read_parquet(files["parquet"])
    require("offroad" in raw["name"].unique(), "Missing offroad coverage, quarantine native default")
    result = _aggregate_metrics(
        [files["config"].parent],
        output,
        [
            RemoveTimestepsAfterEvent(
                pl.col("dist_to_gt_trajectory") >= cfg.aggregation_modifiers.max_dist_to_gt_trajectory
            )
        ],
        scene_score_config=cfg.scene_score,
    )
    old = readj(files["summary"])
    new = readj(output / "results-summary.json")
    r = one(old["rollouts"], "original rollout")
    y = one(new["rollouts"], "reconstructed rollout")
    require(old["n_failed_rollouts"] == new["n_failed_rollouts"] == 0, "Native technical failure")
    require(
        r["rollout_id"] == files["asl"].parent.name == one(raw["rollout_id"].unique(), "raw id"),
        "Rollout identity",
    )
    require(r["scene_key"] == one(raw["scene_key"].unique(), "scene"), "Mixed scenes")
    require(
        all(r[k] == y[k] for k in ("rollout_id", "scene_key", "run_uuid", "status")), "Native identity"
    )
    require(
        r["score_metrics"].keys() == y["score_metrics"].keys() and len(y["score_metrics"]) == 9,
        "Score schema",
    )
    flag = "offroad_or_collision_at_fault"
    distance = "dist_traveled_m"
    errors = [abs(r["score"] - y["score"])]
    for group, names in (("score_metrics", y["score_metrics"]), ("metrics", [distance, flag])):
        errors.extend(abs(r[group][k] - y[group][k]) for k in names)
    rows = [x for x in read_csv(report / "windows.csv") if x["in_score"] == "True"]
    require(
        [int(i["ts"]) for i in rows] == sorted(result.df_wide_modified["timestamps_us"].to_list()),
        "Official time mask",
    )
    d = float(rows[-1][distance])
    u = max(int(x["fault_or_off"]) for x in rows)
    independent = readj(report / "summary.json")["score"]["recomputed_U"]
    errors.extend(
        [abs(d - y["metrics"][distance]), abs(u - y["metrics"][flag]), abs(independent - y["score"])]
    )
    require(all(math.isfinite(x) and x <= 1e-9 for x in errors), "Official score or distance mismatch")
    return dict(
        run_uuid=one(raw["run_uuid"].unique(), "runtime id"),
        aggregate_run_uuid=r["run_uuid"],
        rollout_id=r["rollout_id"],
        scene_id=r["scene_key"].split("@")[0],
        score=y["score"],
        score_metrics=y["score_metrics"],
        score_frames=len(rows),
        score_end_s=float(rows[-1]["t_s"]),
        dist_traveled_m=d,
        offroad_or_collision_at_fault=u,
        max_error=max(errors),
        native_status=r["status"],
    )


def evaluate(job, out, repo, cache, plan):
    """Read original sources. Re-evaluations use a new output tree and never change acceptance."""
    setup = readj(job / "setup/verified.json")
    alias = setup["alias"]
    timing = readj(plan / (alias + "-timing.json"))
    require(setup["expected"] == timing["expected"], "Timing mismatch")
    report = out / "report"
    qc = out / "qc"
    pipeline.evaluate(
        job / "native",
        cache,
        report,
        timing["expected"],
        ROOT / "protocol.json",
        trace=job / "trace",
        repo=repo,
    )
    files = native.layout(job / "native")
    metrics = official(files, report, out / "aggregation")
    require(metrics["scene_id"] == setup["clip"], "Wrong recorded scene")
    scene_checks.audit(job, report, qc, plan)
    recovery = readj(qc / "recovery.json")
    if recovery["pet"] or recovery["executed_screen"]:
        savej(qc / "intervals.json", review_pet.inspect(job, out))
    # A re-evaluated development record cannot register a formal identity.
    rep = setup.get("replicate_id", 1)
    split = setup.get("split", "historical")
    item = batch_results.Completed(job, out, timing, rep, split)
    geometry_support.generate(item, out / "geometry")
    tables = out / "tables"
    batch_results.build([item], tables)
    verified = one(verify_tables.verify([item], tables), "verified table")
    stats = readj(report / "summary.json")
    decisions = stats["execution"]["decisions"]
    rows = read_csv(report / "decisions.csv")
    require(len(rows) == decisions == timing["expected"], "Wrong number of decisions")
    for i, row in enumerate(rows):
        candidates = row["k_hashes"].split("|")
        k = int(row["selected_index"])
        require(
            len(candidates) == 6
            and 0 <= k < 6
            and candidates[k] == row["a_hash"]
            and int(row["decision"]) == i,
            "Candidate order or selection",
        )
    with np.load(qc / "visibility.npz", allow_pickle=False) as v:
        require(
            np.array_equal(v["actor_mask"], np.isfinite(v["actor_states"]).all(axis=-1)), "Actor mask"
        )
        require(v["slots"].shape == (verified["roots"], 85), "Incomplete history or future")
    data = dict(
        **metrics,
        decisions=decisions,
        candidates=6 * decisions,
        roots=verified["roots"],
        selected=stats["execution"]["selected_confirmed"],
        event_counts=stats["events"]["rollout"],
        calibration_count=stats["execution"]["calibration_count"],
        links=recovery["recording"]["input_links"],
        entries=recovery["speeds"]["transitions"],
        surface=recovery["layers"]["surface"]["status"],
        rng=stats["timing"]["rng_snapshots"],
        gate_sha256=digest(qc / "gate.json"),
        asl_sha256=readj(report / "sources.json")["asl"]["sha256"],
    )
    require(
        data["roots"] > 0 and recovery["roots"]["navigation"] == data["roots"],
        "Navigation/6.4 s coverage",
    )
    savej(out / "evaluation.json", data)
    return data
