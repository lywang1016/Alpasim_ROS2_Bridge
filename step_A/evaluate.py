"""Independent scoring and evidence reconstruction. Runs inside the pinned native environment."""

from pathlib import Path

import numpy as np
import polars as pl
from eval.aggregation.main import RemoveTimestepsAfterEvent, _aggregate_metrics
from eval.schema import EvalConfig
from omegaconf import OmegaConf

import batch_results
import geometry_support
import review_pet
import scene_checks
import verify_tables
from a_pilot import native, pipeline
from a_pilot.common import digest, one, readj, require, savej
from a_pilot.qc_restore import read_csv
from acceptance import scoring_rows, verified_score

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
    rows = scoring_rows(report)
    require(
        [int(i["ts"]) for i in rows] == sorted(result.df_wide_modified["timestamps_us"].to_list()),
        "Official time mask",
    )
    window = readj(report / "summary.json")["score"]
    metrics = verified_score(
        old,
        new,
        window,
        one(raw["run_uuid"].unique(), "runtime id"),
        rows,
    )
    require(
        metrics["rollout_id"]
        == files["asl"].parent.name
        == one(raw["rollout_id"].unique(), "raw id"),
        "Rollout identity",
    )
    require(
        old["rollouts"][0]["scene_key"] == one(raw["scene_key"].unique(), "scene"), "Mixed scenes"
    )
    return metrics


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
