# SPDX-License-Identifier: Apache-2.0
"""Audit the frozen NuRec capture catalog against NVIDIA's Alpamayo split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from alpasim_dataset_tools import capture_identity as ci

from ros2_ws.scripts import run_gt_dataset_streaming_static_occupancy as capture

REPO = "nvidia/PhysicalAI-Autonomous-Vehicles"
REVISION = "bde0359c8eb260a80b62b7e92efc1ef67347bfb8"
SPLIT = "splits/alpamayo_aligned.parquet"
# LFS object digest published by the dataset repository at REVISION.
DIGEST = "4f8cb229a1217a1dd350aeee1c1b982460e78694ee0ea644c46e619641101694"
SNAPSHOT = Path("datasets--nvidia--PhysicalAI-Autonomous-Vehicles/snapshots") / REVISION
OFFICIAL = ("train", "test", "alpasim")
GROUPS = (*OFFICIAL, "unmatched")
ALPASIM_REV = "cce331e89940a8a5e42160b1fe94dc13fb43ad8d"
SUITES = {
    "curated_train": "150fc8e07b160cce909063530069bffaabc2087cc96653527b25a64f8aadf62f",
    "curated_val": "95841578375cfa8a021f3cea0b8ca35ede43e007511c6e65103583a0b8f90921",
    "public_2601_eval_filtered": "41633df4c4a6e43f3413c53f6063af918dad646cc0231faa5c4cc9accacdcada",
}
CURATED = ("curated_train", "curated_val", "outside_curated")
# Sorted logical IDs from public_2604, public_2601, local 0.96.0 public_2601
# and public_2507 merged with the recorder's candidate generator.
REFERENCE_IDS = "4751c043865cb40f77206a1ab37e8588b3286791ce9e9ff693c41e2937767b33"


def locate_split(raw, *, split_file=None, paav_root=None, offline=False):
    if split_file is not None:
        return split_file.expanduser().absolute()

    # A previous probe stores <probe directory>/hub/<repo>/snapshots/<rev>/...
    # Only look for the exact pinned file, never load an arbitrary probe report.
    if paav_root is not None:
        roots = [paav_root.expanduser().absolute()]
    else:
        roots = [raw.parent, *sorted(p.parent for p in raw.parent.glob("*/hub"))]
    for root in roots:
        path = root / "hub" / SNAPSHOT / SPLIT
        if path.is_file():
            return path

    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(REPO, SPLIT, repo_type="dataset", revision=REVISION)
    if isinstance(cached, str):
        return Path(cached)
    if offline:
        raise FileNotFoundError(
            "No pinned split in cache. Supply --paav-root DIR or --split-file FILE."
        )
    print(f"Downloading only {REPO}@{REVISION}/{SPLIT} (11 MB)", flush=True)
    try:
        return Path(
            hf_hub_download(
                repo_id=REPO, filename=SPLIT, repo_type="dataset", revision=REVISION
            )
        )
    except Exception as exc:
        raise RuntimeError(
            f"Split download failed ({type(exc).__name__}). Check HF access for {REPO}, "
            "or use --paav-root with the directory used for paav_jepa_probe.py."
        ) from exc


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_split(path):
    if sha256(path) != DIGEST:
        raise ValueError(
            f"Unexpected file or revision at {path}. Need {SPLIT} at {REVISION}."
        )
    data = pd.read_parquet(path)
    if "clip_id" in data.columns:
        data = data.set_index("clip_id")
    if data.index.nlevels != 1 or data.index.hasnans or "split" not in data:
        raise ValueError("Expected one clip_id and one split label per row")
    ids = data.index.astype(str).str.lower()
    if (
        not ids.is_unique
        or not ids.str.fullmatch("[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}").all()
    ):
        raise ValueError("Duplicate or non-UUID clip_id in official table")
    if not len(data) or not data["split"].isin(OFFICIAL).all():
        raise ValueError("Missing or unknown partition in official split")
    return dict(zip(ids, data["split"], strict=True))


def read_suites(directory, offline):
    result = {}
    for name, digest in SUITES.items():
        path = directory / (name + ".csv")
        if path.is_file():
            data = path.read_bytes()
        elif offline:
            raise FileNotFoundError(f"Missing cached public AlpaSim suite {path}")
        else:
            url = f"https://raw.githubusercontent.com/NVlabs/alpasim/{ALPASIM_REV}/data/scenes/scene_suites/{name}.csv"
            print(f"Fetching public AlpaSim suite {name}", flush=True)
            with urlopen(url, timeout=25) as stream:
                data = stream.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(
                f"Wrong AlpaSim suite version or incomplete download: {path}"
            )
        if not path.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(path)
        table = {}
        for item in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
            scene = item["clip_id"]
            ci.scene_uuid(scene)
            if scene in table:
                raise ValueError(f"Duplicate {scene} in {name}")
            table[scene] = ci.canonical_uuid(item["uuid"])
        result[name] = table
    if result["curated_train"].keys() & result["curated_val"].keys():
        raise ValueError("Challenge train and validation share logical scenes")
    return result


def protocol_fields(scene, labels, suites):
    clip_id = ci.scene_uuid(scene)
    split = labels.get(clip_id, "unmatched")
    challenge = next(
        (name for name in CURATED[:2] if scene in suites[name]), CURATED[2]
    )
    edge = scene in suites["public_2601_eval_filtered"]
    return dict(
        paav_clip_id=clip_id,
        official_split=split,
        curated_split=challenge,
        edge_875=edge,
        strict_candidate=split == "train" and challenge == "curated_train" and not edge,
    )


def join_catalog(raw, labels, suites, expected=None):
    manifest = ci.control_dir(raw) / "candidates.csv"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"No frozen catalog at {manifest}. Check RAW or run jepa collect RAW --dry-run."
        )
    fingerprint = sha256(manifest)
    entries = capture.load_candidates(manifest, 1, sys.maxsize)
    if not entries or (expected is not None and len(entries) != expected):
        raise ValueError(
            f"Found {len(entries)} distinct scenes, expected {expected or 'a nonempty catalog'}"
        )
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        row_count = sum(1 for _ in csv.DictReader(stream))
    if row_count != sum(len(entry["candidates"]) for _, entry in entries):
        raise ValueError(
            "Repeated scene/artifact pair or non-positive index in candidate CSV"
        )
    complete = {c["scene_id"]: c for c in ci.scan_complete_clips(raw)}
    rows = []
    for scene, entry in entries:
        variants = entry["candidates"]
        ranks = {int(v["candidate_rank"]) for v in variants}
        if ranks != set(range(1, len(variants) + 1)) or any(
            int(v.get("candidate_count", len(variants))) != len(variants)
            or not v["release"]
            for v in variants
        ):
            raise ValueError(f"Missing or inconsistent candidate rows for {scene}")
        clip = complete.pop(scene, {})
        if clip and not any(
            v["uuid"] == clip["artifact_uuid"] and v["release"] == clip["release"]
            for v in variants
        ):
            raise ValueError(
                f"Recorded artifact or release absent from the catalog for {scene}"
            )
        # The artifact UUID can change across releases. Only the scene suffix
        # identifies a Physical AI AV clip.
        rows.append(
            dict(
                scene_index=entry["index"],
                scene_id=scene,
                **protocol_fields(scene, labels, suites),
                candidate_count=len(variants),
                releases="|".join(sorted({v["release"] for v in variants})),
                recorded_clip=clip.get("clip_id", ""),
                recorded_release=clip.get("release", ""),
                recorded_artifact_uuid=clip.get("artifact_uuid", ""),
            )
        )
    if complete:
        raise ValueError(
            f"Completed scene outside the frozen catalog: {next(iter(complete))}"
        )
    if sha256(manifest) != fingerprint:
        raise ValueError(
            "Capture catalog changed during audit, rerun with a stable snapshot"
        )
    return rows, fingerprint


def counts(labels):
    totals = Counter(labels)
    return {group: totals[group] for group in GROUPS}


def summarize(rows, fingerprint, labels):
    captured = [row for row in rows if row["recorded_clip"]]
    groups = counts(r["official_split"] for r in rows)
    releases = sorted(
        {version for row in rows for version in row["releases"].split("|")}
    )
    scene_list = "".join(scene + "\n" for scene in sorted(r["scene_id"] for r in rows))
    scene_digest = hashlib.sha256(scene_list.encode("ascii")).hexdigest()
    return {
        "alpasim_commit": ALPASIM_REV,
        "logical_ids_sha256": scene_digest,
        "matches_reference_ids": scene_digest == REFERENCE_IDS,
        "curated_by_paav": {
            subset: counts(
                r["official_split"] for r in rows if r["curated_split"] == subset
            )
            for subset in CURATED
        },
        "edge_875_by_paav": counts(r["official_split"] for r in rows if r["edge_875"]),
        "edge_875_by_curated": {
            subset: sum(r["curated_split"] == subset and r["edge_875"] for r in rows)
            for subset in CURATED
        },
        "paav_train_outside_edge": sum(
            r["official_split"] == "train" and not r["edge_875"] for r in rows
        ),
        "strict_candidates": sum(r["strict_candidate"] for r in rows),
        "format": "nurec_paav_split_audit_v1",
        "dataset": REPO,
        "revision": REVISION,
        "split_file": SPLIT,
        "split_sha256": DIGEST,
        "official_totals": dict(sorted(Counter(labels.values()).items())),
        "candidate_csv_sha256": fingerprint,
        "artifact_candidates": sum(r["candidate_count"] for r in rows),
        "unique_scenes": len(rows),
        "scenes_with_fallbacks": sum(r["candidate_count"] > 1 for r in rows),
        "catalog_split_counts": groups,
        "by_release_including_fallbacks": {
            release: counts(
                r["official_split"] for r in rows if release in r["releases"].split("|")
            )
            for release in releases
        },
        "recorded_scenes": len(captured),
        "recorded_split_counts": counts(r["official_split"] for r in captured),
        "recorded_preview": captured[:10],
        "unmatched_preview": [
            r["scene_id"] for r in rows if r["official_split"] == "unmatched"
        ][:10],
        "notes": [
            "Counts refer to logical scenes. Release groups overlap.",
            "PAI train, challenge train and Edge evaluation are separate memberships. Match by logical scene.",
            "Strict candidate = official train AND curated_train AND outside Edge 875. This is a proposed filter.",
            "Keep test, alpasim and unmatched out of PAI-aligned training.",
            "No map, sensor quality, label availability or window count is inferred from split membership.",
        ],
    }


def publish(output, rows, report):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".splits-") as tmp:
        work = Path(tmp)
        with (work / "scene_split.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (work / "strict_candidate_scene_ids.txt").write_text(
            "".join(r["scene_id"] + "\n" for r in rows if r["strict_candidate"]),
            encoding="utf-8",
        )
        (work / "summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        target = output / work.name.lstrip(".")
        work.rename(target)
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "raw", type=Path, help="Capture root with capture_control/candidates.csv"
    )
    p.add_argument("output", type=Path, help="Parent directory for a new split report")
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--paav-root", type=Path, help="Directory used by paav_jepa_probe.py"
    )
    source.add_argument(
        "--split-file", type=Path, help="Use an explicit pinned split Parquet file"
    )
    p.add_argument(
        "--suites", type=Path, help="Local directory with the three pinned public CSVs"
    )
    p.add_argument(
        "--offline", action="store_true", help="Never download missing metadata"
    )
    p.add_argument(
        "--expect-scenes", type=int, help="Fail on a different number of unique scenes"
    )
    args = p.parse_args(argv)
    raw = args.raw.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not (ci.control_dir(raw) / "candidates.csv").is_file():
        p.error(
            "Missing RAW/capture_control/candidates.csv. Use the original capture root."
        )
    path = locate_split(
        raw, split_file=args.split_file, paav_root=args.paav_root, offline=args.offline
    )
    labels = read_split(path)
    cache = (
        args.suites.expanduser().resolve()
        if args.suites
        else output / "suites" / ALPASIM_REV
    )
    suites = read_suites(cache, args.offline or args.suites is not None)
    rows, fingerprint = join_catalog(raw, labels, suites, args.expect_scenes)
    report = summarize(rows, fingerprint, labels)
    target = publish(output, rows, report)
    print(f"Verified {SPLIT} at {REVISION} ({len(labels):,} clips)")
    print(
        f"NuRec: {len(rows):,} scenes from {report['artifact_candidates']:,} artifact candidates"
    )
    print("Catalog:", json.dumps(report["catalog_split_counts"]))
    print("Same logical IDs as 2,369-scene reference:", report["matches_reference_ids"])
    print("Challenge x PAI:", json.dumps(report["curated_by_paav"]))
    print("Edge 875 x PAI:", json.dumps(report["edge_875_by_paav"]))
    print("PAI train outside Edge 875:", report["paav_train_outside_edge"])
    print("Of those, in curated_train:", report["strict_candidates"])
    print("Recorded:", json.dumps(report["recorded_split_counts"]))
    for item in report["recorded_preview"]:
        print(
            item["recorded_clip"],
            item["scene_id"],
            item["official_split"],
            item["curated_split"],
            "Edge875=",
            item["edge_875"],
        )
    if not report["matches_reference_ids"]:
        print(
            "Note: this catalog differs from the reference. All counts above use your own snapshot."
        )
    if not report["catalog_split_counts"]["train"]:
        print(
            "No official train scenes in this catalog. Do not train on the evaluation splits."
        )
    print("Report:", target / "summary.json")
    print("Index:", target / "scene_split.csv")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        sys.exit(f"Split audit stopped: {exc}")
