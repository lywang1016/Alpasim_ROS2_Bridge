#!/usr/bin/env python3
"""Audit/rebuild scene identities, then join an annotation split and pin test scenes.

No environment paths, model imports or dataset mutation. Only index/report files
are written; scene_identity.json inside each finalized clip is authoritative.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import io
import json
from pathlib import Path
import random
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "src/alpasim_dataset_tools"))
from alpasim_dataset_tools.capture_identity import (
    INDEX_FIELDS,
    scan_complete_clips,
    write_scene_index,
)


def join_split(rows, split_manifest):
    clips = {
        row["clip_id"]: {**row, "split": "excluded", "sample_count": 0} for row in rows
    }
    anchors = set()
    with Path(split_manifest).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            clip_id, split, anchor = row["clip_id"], row["split"], row["anchor_id"]
            if split not in ("train", "validation", "test"):
                raise ValueError(f"Unexpected split at line {line_number}: {split}")
            if clip_id not in clips:
                raise ValueError(
                    f"Split references clip absent from the verified collection: {clip_id}"
                )
            if anchor in anchors:
                raise ValueError(f"Duplicate split anchor: {anchor}")
            anchors.add(anchor)
            prefix, stamp_text = anchor.rsplit("_", 1)
            if prefix != clip_id:
                raise ValueError(f"Anchor/clip mismatch: {anchor}, {clip_id}")
            stamp = int(stamp_text)
            target = clips[clip_id]
            first, last = target["first_sim_time_ns"], target["last_sim_time_ns"]
            if first is None or last is None or not int(first) <= stamp <= int(last):
                raise ValueError(
                    f"Anchor is outside this recorded clip: {anchor}. Check that this is the split from the new collection."
                )
            if target["split"] not in ("excluded", split):
                raise ValueError(f"Clip crosses splits: {clip_id}")
            target["split"] = split
            target["sample_count"] += 1
    if not anchors:
        raise ValueError("Split manifest is empty")
    return sorted(clips.values(), key=lambda row: row["clip_id"])


def build_outputs(rows, *, dataset_root, split_manifest, test_scene_count=10, seed=42):
    joined = join_split(rows, split_manifest)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=[*INDEX_FIELDS, "split", "sample_count"])
    writer.writeheader()
    writer.writerows(joined)
    outputs = {"scene_split_index.csv": buffer.getvalue()}
    for split in ("train", "validation", "test"):
        scenes = sorted(row["scene_id"] for row in joined if row["split"] == split)
        outputs[split + "_scene_ids.txt"] = "".join(scene + "\n" for scene in scenes)
    test_rows = sorted(
        (row for row in joined if row["split"] == "test"),
        key=lambda row: row["scene_id"],
    )
    selected = random.Random(seed).sample(
        test_rows, min(test_scene_count, len(test_rows))
    )
    selected.sort(key=lambda row: row["scene_id"])
    fixed = {
        "format": "alpasim_fixed_test_scenes_v1",
        "dataset_root": str(Path(dataset_root).resolve()),
        "split_manifest": str(Path(split_manifest).resolve()),
        "selection": "seeded sampling of verified test scenes; selection is frozen by this file",
        "seed": seed,
        "requested_scene_count": test_scene_count,
        "actual_scene_count": len(selected),
        "scenes": selected,
    }
    outputs["fixed_test_scenes.json"] = (
        json.dumps(fixed, ensure_ascii=False, indent=2) + "\n"
    )
    outputs["fixed_test_scene_ids.txt"] = "".join(
        row["scene_id"] + "\n" for row in selected
    )
    summary = {
        "status": "PASS",
        "verified_clips": len(rows),
        "unique_logical_scenes": len(rows),
        "split_scene_counts": dict(Counter(row["split"] for row in joined)),
        "fixed_test_scene_count": len(selected),
    }
    outputs["scene_index_summary.json"] = json.dumps(summary, indent=2) + "\n"
    return outputs, summary


def publish_outputs(directory, outputs, force=False):
    directory = Path(directory)
    for name, text in outputs.items():
        path = directory / name
        if path.exists() and path.read_text(encoding="utf-8") != text and not force:
            raise FileExistsError(
                f"{path} differs from this selection. Keep the existing fixed set, or use --force to deliberately replace it."
            )
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        path = directory / name
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--test-scene-count", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    root = args.dataset_root.expanduser().resolve()
    if args.test_scene_count < 1:
        parser.error("test-scene-count must be positive")
    try:
        if not root.is_dir():
            raise FileNotFoundError(root)
        rows = scan_complete_clips(root)
        if not rows:
            raise ValueError("No verified complete clips found")
        index = write_scene_index(root, rows)
        if args.split_manifest:
            outputs, summary = build_outputs(
                rows,
                dataset_root=root,
                split_manifest=args.split_manifest.expanduser(),
                test_scene_count=args.test_scene_count,
                seed=args.seed,
            )
            directory = args.output_dir or root / "reports/scene_splits"
            publish_outputs(directory, outputs, args.force)
            summary["output_dir"] = str(directory.resolve())
        else:
            summary = {
                "status": "PASS",
                "verified_clips": len(rows),
                "unique_logical_scenes": len(rows),
                "scene_index": str(index),
                "next": "After annotation, supply --split-manifest to export split mapping and a fixed small test set.",
            }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(
            json.dumps(
                {"status": "FAIL", "error": str(exc)}, ensure_ascii=False, indent=2
            )
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
