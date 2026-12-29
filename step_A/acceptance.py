"""Validate native 0fceec9 scoring evidence at evaluation and archive readback."""

import csv
import hashlib
import math

from a_pilot.common import one, require
from a_pilot.score import score

# Order from eval.aggregation.scene_score._hard_failure_reason.
FAILURES = ("collision_at_fault", "offroad", "left_corridor_laterally")
FIELDS = (
    *FAILURES,
    "progress_clipped_rel",
    "progress_rel",
    "progress_score",
    "gt_dist_traveled_m",
    "dist_to_gt_trajectory",
    "lateral_dist_to_gt_trajectory",
)
DISTANCE = "dist_traveled_m"
INCIDENT = "offroad_or_collision_at_fault"
TOLERANCE = 1e-9


def number(row, name):
    value = row.get(name)
    require(type(value) in (int, float) and math.isfinite(value), f"Missing or non-finite {name}")
    return value


def scored_rollout(summary):
    """A failed technical rollout may also have status 'fail' and score zero."""
    failed = summary.get("n_failed_rollouts")
    require(type(failed) is int and failed == 0, f"Invalid n_failed_rollouts: {failed!r}")
    require(
        type(summary["schema_version"]) is int
        and summary["schema_version"] == 1
        and summary["scene_score_enabled"] is True,
        "Unknown native schema or disabled scene score",
    )
    r = one(summary["rollouts"], "scored native rollout")
    require(r["status"] in ("pass", "fail"), f"Unknown native status: {r['status']!r}")
    m = r["score_metrics"]
    require(isinstance(m, dict) and m.keys() == set(FIELDS), "Invalid native score schema")
    raw = r["metrics"]
    require("error" not in raw, "Native technical failure row")
    for name in FIELDS:
        value = number(m, name)
        if name != "progress_score":
            require(value == number(raw, name), "Native metric conflict: " + name)
    for name in ("scene_key", "rollout_id", "run_uuid"):
        require(r[name] and r[name] == raw[name], "Native identity conflict: " + name)
    flags = [m[k] for k in FAILURES]
    progress, expected = score(m["gt_dist_traveled_m"], m["progress_clipped_rel"], *flags)
    reason = next((k for k in FAILURES if m[k]), None)
    passed = reason is None
    require(
        r["passed"] is passed
        and r["status"] == ("pass" if passed else "fail")
        and r["failure_reason"] == reason,
        f"Contradictory status, passed or failure_reason (expected {reason!r})",
    )
    require(
        0 <= number(r, "score") <= 1
        and r["score"] == (m["progress_score"] if passed else expected)
        and abs(m["progress_score"] - progress) <= TOLERANCE,
        "Native score inconsistent with scoring window",
    )
    require(
        number(raw, DISTANCE) >= 0 and number(raw, INCIDENT) == max(flags[:2]),
        "Native distance or incident conflict",
    )
    return r


def scoring_rows(report):
    with (report / "windows.csv").open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["in_score"] == "True"]


def verified_score(original, rebuilt, window, run_uuid, rows):
    """Join the scored original, native reaggregation and independent time window."""
    r, y = scored_rollout(original), scored_rollout(rebuilt)
    for key in ("rollout_id", "scene_key", "run_uuid", "status", "passed", "failure_reason"):
        require(r[key] == y[key], "Native reaggregation differs: " + key)
    # force_same_run=True with exactly one distinct Parquet run_uuid.
    require(
        isinstance(run_uuid, str)
        and run_uuid
        and hashlib.sha256(run_uuid.encode()).hexdigest() == r["run_uuid"],
        "Runtime and aggregate run_uuid mismatch",
    )
    require(
        rows
        and len(rows) == window["score_frames"]
        and float(rows[-1]["t_s"]) == number(window, "official_end_s"),
        "Independent window mismatch",
    )
    distance = float(rows[-1][DISTANCE])
    incident = max(int(x["fault_or_off"]) for x in rows)
    errors = [abs(r["score"] - y["score"])]
    for group, names in (("score_metrics", FIELDS), ("metrics", (DISTANCE, INCIDENT))):
        errors.extend(abs(r[group][k] - y[group][k]) for k in names)
    independent = number(window, "recomputed_U")
    require(
        window["checks"]["score_exact"] is True and number(window, "official_U") == r["score"],
        "Independent report disagrees with native score",
    )
    errors.extend(
        (
            abs(distance - y["metrics"][DISTANCE]),
            abs(incident - y["metrics"][INCIDENT]),
            abs(independent - y["score"]),
            abs(independent - r["score"]),
        )
    )
    require(
        all(math.isfinite(x) and x <= TOLERANCE for x in errors),
        "Official score or distance mismatch",
    )
    return {
        "run_uuid": run_uuid,
        "aggregate_run_uuid": r["run_uuid"],
        "rollout_id": r["rollout_id"],
        "scene_id": r["scene_key"].split("@")[0],
        "score": r["score"],
        "score_metrics": r["score_metrics"],
        "recomputed_U": independent,
        "score_frames": window["score_frames"],
        "score_end_s": window["official_end_s"],
        "dist_traveled_m": distance,
        "offroad_or_collision_at_fault": incident,
        "max_error": max(errors),
        "native_status": r["status"],
        "passed": r["passed"],
        "failure_reason": r["failure_reason"],
        "n_failed_rollouts": original["n_failed_rollouts"],
    }
