# SPDX-License-Identifier: Apache-2.0
"""Step 6D clip accounting, engineering checks and human review links."""
import csv
import io
import json
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter
from pathlib import Path

from alpasim_dataset_tools import capture_identity as ci

GIB = 2**30


def notes(row):
    issues = []
    if row.get("raw_ok"):
        if row["map_status"] == "XODR_ONLY":
            issues.append("XODR · lamp state and edge classes unknown")
        elif row["raw_lane_sources"] != 1:
            issues.append("check lane source")
        if row["expected"] < 200:
            issues.append("short capture span")
        if row["asl_requested"] > row["asl_recovered"]:
            issues.append("unrecovered images")
    if not row.get("labels_ok"):
        return issues
    if row["map_status"] == "PARQUET_LANES" and not row["shared_lanes"]:
        issues.append("no shared lane IDs")
    if row["empty_road_frames"] or row["unseeded_frames"]:
        issues.append("check road alignment")
    if row["projected_heads"] and not row["confirmed_heads"]:
        issues.append("no confirmed lights")
    if row["sign_conflicts"] or row["camera_conflicts"]:
        issues.append("sign conflict")
    if row["ambiguous_waits"]:
        issues.append("ambiguous wait")
    if row["light_lanes"] > row["with_wait"]:
        issues.append("incomplete wait links")
    if row["missing_tables"] and row["map_status"] != "XODR_ONLY":
        issues.append("partial map tables")
    return issues


def summary(rows, info, root):
    data = dict(info)
    raw = [r for r in rows if r.get("raw_ok")]
    ann = [r for r in rows if r.get("labels_ok")]
    total = info["dataset_scenes"]
    data.update(
        raw_ok=len(raw),
        labels_ok=len(ann),
        statuses=Counter(r["status"] for r in rows),
        split=Counter(r["bev_split"] for r in rows),
        revision=Counter(r["hf_revision"] for r in rows),
        captured_by_split=Counter(r["bev_split"] for r in raw),
        annotated_by_split=Counter(r["bev_split"] for r in ann),
        frames=sum(r["frames"] for r in raw),
        labeled_frames=sum(r["frames"] for r in ann),
        replayed_frames=sum(r.get("replayed_frames", 0) for r in ann),
        rail_checks={
            r["clip_id"]: r["rail_distances"] for r in ann if "rail_distances" in r
        },
        actor_boxes_checked=sum(r.get("actor_boxes_checked", 0) for r in ann),
        control_observations_checked=sum(
            r.get("control_observations_checked", 0) for r in ann
        ),
        min_coverage=min((r["coverage"] for r in raw), default=None),
        shortest_longest_run=min((r["longest"] for r in raw), default=None),
        mesh_clips=sum(r["mesh"] for r in raw),
        asl_recovered=sum(r["asl_recovered"] for r in raw),
        asl_requested=sum(r["asl_requested"] for r in raw),
        map_status=Counter(r["map_status"] for r in raw),
        grid_ready=sum(
            r["raw_lane_sources"] == 1 or r["map_status"] == "XODR_ONLY" for r in raw
        ),
        annotated_by_map=Counter(r["map_status"] for r in ann),
        labeled_frames_by_map={
            k: sum(r["frames"] for r in ann if r["map_status"] == k)
            for k in sorted({r["map_status"] for r in ann})
        },
        signal_unavailable_xodr=[
            r["clip_id"] for r in ann if r["map_status"] == "XODR_ONLY"
        ],
        ignored_tmp=sum(p.is_dir() for p in (root / "raw").glob("test_clip_*.tmp")),
        unfinished_products=sum(
            p.is_dir() for p in (root / "annotations").glob(".building-*")
        ),
        review_flags=Counter(n for r in rows for n in r["review"]),
        recipes=sorted({r["recipe_sha256"] for r in ann}),
        recipe_families=sorted({r["recipe_family"] for r in ann}),
        failures=[
            dict(
                scene_id=r["scene_id"],
                status=r["status"],
                reason=r.get("error", r.get("last_capture", "")),
            )
            for r in rows
            if r["status"] in ("raw_error", "label_error", "missing", "pending")
        ],
    )
    checks = {
        "unique_plan": len({r["scene_id"] for r in rows})
        == len(rows)
        == info["target"]
        > 0,
        "all_raw_verified": len(raw) == len(rows),
        "collector_ok": info["capture_returncode"] in (0, None),
        "no_run_error": not data["errors"],
    }
    if info["mode"] != "collect":
        checks.update(
            all_labels_verified=len(ann) == len(rows),
            compatible_recipes=len(data["recipe_families"]) == 1,
            all_frames_labeled=data["frames"] == data["labeled_frames"],
        )
    if info.get("replay"):
        checks["all_grids_replayed"] = data["replayed_frames"] == data["frames"] > 0
    data["checks"] = checks
    data["result"] = "PASS" if all(checks.values()) else "INCOMPLETE"
    for key in (
        "projected_heads",
        "confirmed_heads",
        "mapped_stops",
        "projected_signs",
        "confirmed_signs",
        "unmatched_detections",
        "sign_detections",
        "light_lanes",
        "with_wait",
        "sign_conflicts",
        "camera_conflicts",
        "empty_road_frames",
        "unseeded_frames",
        "ambiguous_waits",
    ):
        data[key] = sum(r[key] for r in ann)
    for key in (
        "light_labels",
        "light_reasons",
        "sign_labels",
        "signal_counts",
        "actor_frames",
        "grid_frames",
    ):
        counter = Counter()
        for r in ann:
            counter.update(r[key])
        data[key] = counter
    for key, source in (("raw", raw), ("annotation", ann)):
        size = sum(r[key + "_bytes"] for r in source)
        data[key + "_bytes"] = size
        data["projected_" + key + "_gib"] = (
            round(total * size / len(source) / GIB, 2) if source else None
        )
    data["free_gib"] = round(shutil.disk_usage(root).free / GIB, 2)
    data["projected_capture_hours"] = (
        round(total * info["capture_seconds"] / info["new_captures"] / 3600, 2)
        if info["new_captures"] and info["capture_returncode"] == 0
        else None
    )
    data["projected_label_hours"] = (
        round(total * sum(r["label_seconds"] for r in ann) / len(ann) / 3600, 2)
        if ann
        else None
    )
    concerns = data["review_notes"] = []
    if data["grid_ready"] < len(raw):
        concerns.append("Some raw maps have no supported, unambiguous lane source.")
    if data["map_status"].get("XODR_ONLY"):
        concerns.append(
            "XODR uses the recorded ROS vector map. Lamp states, barriers and tall curbs remain unknown. "
            "Select XODR in the filter to review these clips."
        )
    if len(data["recipes"]) > 1 and len(data["recipe_families"]) == 1:
        concerns.append(
            "Verified compatible Step 6D releases. Original recipe hashes are retained."
        )
    if ann:
        if not data["confirmed_heads"]:
            concerns.append(
                "No lamp state confirmed in this batch. Check projections, scale and visibility."
            )
        if not data["confirmed_signs"]:
            concerns.append(
                "No sign confirmed in this batch. Check the mapped inventory and camera detections."
            )
        if not data["grid_frames"].get("signal_complete"):
            concerns.append("No single-color waiting line in the local grids.")
    data["interpretation"] = (
        "PASS covers pipeline integrity only. Counts of confirmed observations do not measure accuracy. "
        "Unknown observations, missing optional mesh and multiple wait associations are retained for review. "
        "Size and time projections are rough totals excluding scratch, logs, auditing, retries and archives."
    )
    return data


def write(root, out, rows, info):
    for row in rows:
        row["review"] = notes(row)
    data = summary(rows, info, root)
    text = io.StringIO()
    columns = list(
        dict.fromkeys(
            [
                "scene_id",
                "clip_id",
                "status",
                "bev_split",
                "hf_revision",
                "frames",
                "coverage",
                "longest",
                "review",
                "error",
                *(k for r in rows for k in r),
            ]
        )
    )
    writer = csv.DictWriter(text, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                k: (
                    json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (list, dict))
                    else v
                )
                for k, v in row.items()
            }
        )
    # Only embed the fields displayed by the local viewer.
    keys = (
        "scene_id clip_id status hf_revision bev_split map_status rail_distances frames expected "
        "longest coverage projected_heads "
        "confirmed_heads projected_signs confirmed_signs raw_bytes annotation_bytes pages review error last_capture"
    )
    view = dict(stats=data, clips=[{k: r.get(k) for k in keys.split()} for r in rows])
    payload = json.dumps(view, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = (
        Path(__file__)
        .with_suffix(".html")
        .read_text(encoding="utf8")
        .replace("@@BATCH@@", payload)
    )
    with tempfile.TemporaryDirectory(prefix=".report-", dir=out) as tmp:
        work = Path(tmp)
        ci.atomic_json(work / "summary.json", data)
        (work / "clips.csv").write_text(text.getvalue(), encoding="utf8")
        (work / "index.html").write_text(html, encoding="utf8")
        with zipfile.ZipFile(work / "audit.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("summary.json", "clips.csv"):
                z.write(work / name, name)
        if (out / "audit.zip").is_file():
            history = out / "history"
            if history.is_symlink():
                raise ValueError("Unexpected report history symlink")
            history.mkdir(exist_ok=True)
            shutil.copyfile(out / "audit.zip", history / (uuid.uuid4().hex + ".zip"))
        for name in ("clips.csv", "index.html", "audit.zip", "summary.json"):
            (work / name).replace(out / name)
    return data
