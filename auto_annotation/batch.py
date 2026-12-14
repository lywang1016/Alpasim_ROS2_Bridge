# SPDX-License-Identifier: Apache-2.0
"""Run and resume an isolated six-camera GT pilot or a single production phase."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import batch_audit
from auto_annotation import batch_labels as labels
from auto_annotation import batch_plan, batch_report, maps

ROOT = Path(__file__).resolve().parents[1]


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=("plan", "pilot", "collect", "annotate", "verify"),
        help="plan saves a pilot list only, pilot collects and labels it, collect and annotate use all scenes",
    )
    p.add_argument(
        "root",
        type=Path,
        help="Dedicated dataset directory containing raw, annotations, plans and reports",
    )
    p.add_argument(
        "--require-mount",
        type=Path,
        help="Abort before writing if this disk is not mounted",
    )
    p.add_argument(
        "--count",
        type=int,
        help="Pilot size 20 to 30, default 25. Existing plan is reused",
    )
    p.add_argument(
        "--full", action="store_true", help="Verify the full list instead of the pilot"
    )
    p.add_argument(
        "--no-capture",
        action="store_true",
        help="Use only recordings in the existing pilot plan. Missing scenes stay missing.",
    )
    p.add_argument(
        "--deep",
        action="store_true",
        help="Replay BEV and traffic evidence during full verification. Automatic for pilot verification.",
    )
    p.add_argument("--pace", type=float, default=1.0)
    p.add_argument(
        "--threads", type=int, default=2, help="CPU threads for each ONNX model"
    )
    p.add_argument("--min-free-gib", type=float, default=8.0)
    p.add_argument(
        "--rebuild-invalid",
        action="store_true",
        help="Recompute changed products, archiving the old directory on success. Does not repair raw data",
    )
    args = p.parse_args(argv)
    if args.count is not None and (
        not 20 <= args.count <= 30 or args.mode not in ("plan", "pilot")
    ):
        p.error("--count requires plan or pilot and a value from 20 to 30")
    if args.deep and args.mode != "verify":
        p.error("--deep only applies to verify")
    if args.no_capture and args.mode != "pilot":
        p.error("--no-capture applies only to pilot")
    if args.full and args.mode != "verify":
        p.error("--full applies only to verify")
    if args.rebuild_invalid and args.mode not in ("pilot", "annotate"):
        p.error("--rebuild-invalid applies only to pilot or annotate")
    if (
        not 0 < args.pace <= 5
        or not 1 <= args.threads <= 32
        or not 0 <= args.min_free_gib < 1e6
    ):
        p.error("Invalid --pace, --threads or disk reserve")
    args.root = args.root.expanduser().resolve()
    if args.require_mount:
        args.require_mount = args.require_mount.expanduser().resolve()
    return args


def check_path(args):
    root, mount = args.root, args.require_mount
    if mount and (
        not mount.is_mount() or not root.is_relative_to(mount) or root == mount
    ):
        raise ValueError(
            f"Expected a mounted drive at {mount} and a dataset directory below it"
        )
    if (
        root == Path("/")
        or root == Path.home()
        or root == ROOT
        or root.is_mount()
        or any(root.glob("test_clip_*"))
    ):
        raise ValueError(
            "Use a dedicated parent for raw/ and annotations/, outside any existing raw directory"
        )
    for part in (
        "raw",
        "plans",
        "annotations",
        "reports",
        "archive",
        "raw/capture_control",
        "batch.lock",
    ):
        if (root / part).is_symlink():
            raise ValueError(f"Unexpected symlink at {root / part}")
    if (root / "raw" / "capture_control" / "batch.lock").is_symlink():
        raise ValueError("Unexpected capture lock symlink")
    if (args.mode in ("annotate", "verify") or args.no_capture) and not (
        root / "raw"
    ).is_dir():
        raise ValueError(f"No raw recordings under {root}")
    root.mkdir(parents=True, exist_ok=True)


def choose(args):
    pilot = args.mode in ("pilot", "plan") or (args.mode == "verify" and not args.full)
    path = args.root / "plans" / ("pilot.json" if pilot else "all.json")
    if path.is_symlink():
        raise ValueError("Plan cannot be a symbolic link")
    if path.exists():
        data = batch_plan.read(path)
        if (data["pilot_size"] is not None) != pilot or (
            args.count is not None and args.count != data["pilot_size"]
        ):
            raise ValueError(
                f"Existing plan differs. Resume without --count or choose a separate root. {path}"
            )
    else:
        if args.mode == "verify" or args.no_capture:
            raise ValueError(f"No existing selection to verify at {path}")
        data = batch_plan.cohort((args.count or 25) if pilot else None)
        ci.atomic_json(path, data)
    scenes = data["scenes"]
    print(
        f"{args.mode} · {len(scenes)} scenes · {dict(Counter(r['split'] for r in scenes))} · {path}",
        flush=True,
    )
    return path, scenes


def capture(args, path):
    cmd = [
        "/bin/bash",
        str(ROOT / "ros2_ws/scripts/jepa"),
        "collect",
        str(args.root / "raw"),
        "--bev-v2",
        "--batch-plan",
        str(path),
        "--pace",
        str(args.pace),
        "--min-free-gib",
        str(args.min_free_gib),
    ]
    # The host launcher installs its own ROS and AlpaSim paths. Never pass model handles to the recorder.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    with subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True) as child:
        try:
            code = child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:
                child.terminate()
            child.wait()
            raise
    if code in (-signal.SIGTERM, -signal.SIGINT, 130):
        raise KeyboardInterrupt
    return code


def recordings(raw):
    out, ids = {}, set()
    for r in ci.scan_complete_clips(raw):
        if r["recording_uuid"] in ids:
            raise ValueError(f"Duplicate recording UUID in {raw}")
        ids.add(r["recording_uuid"])
        out[r["scene_id"]] = r["clip_id"]
    return out


def last_attempts(raw):
    path = raw / "reports/jepa_capture.csv"
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf8") as fp:
        return {r["scene_id"]: r["status"] for r in csv.DictReader(fp)}


def process(args, row, pref, models, version, pages):
    root = args.root
    clip = root / "raw" / row["clip_id"]
    dest = root / "annotations" / clip.name
    row["status"] = "raw_error"
    src = labels.inspect(clip, pref, decode=True)
    row.update(src.metrics, raw_ok=True)
    if args.mode == "collect":
        row["status"] = "captured"
        return
    row["status"] = "label_error"
    if args.mode == "verify":
        record = labels.validate(src, dest, pages=pages)
        if not args.full or args.deep:
            row.update(batch_audit.replay(src, dest))
            if (
                src.metrics["map_status"] == "PARQUET_LANES"
                and record["metrics"]["shared_lanes"] == 0
            ):
                row["rail_distances"] = batch_audit.unmatched_rails(src)
        status = "verified"
    else:
        try:
            record, status = labels.publish(src, root, models, version, pages)
        except Exception:
            if not (args.rebuild_invalid and dest.is_dir() and not dest.is_symlink()):
                raise
            record, status = labels.publish(
                src, root, models, version, pages, replace=True
            )
    row.update(record["metrics"])
    row.update(
        status=status,
        labels_ok=True,
        annotation_bytes=record["products"]["bytes"]
        + (dest / "complete.json").stat().st_size,
        label_seconds=record["seconds"],
        recipe_sha256=record["recipe"]["sha256"],
        recipe_family=labels.recipe_family(record["recipe"]),
        pages=record["pages"],
    )


def run(args):
    check_path(args)
    with ci.ExclusiveLease(args.root / "batch.lock"):
        path, scenes = choose(args)
        if args.mode == "plan":
            return 0
        return execute(args, path, scenes)


def execute(args, path, scenes):
    root, mode = args.root, args.mode
    raw = root / "raw"
    raw.mkdir(exist_ok=True)
    out = root / "reports" / (mode + ("-full" if args.full else ""))
    if out.is_symlink() or (out / "errors.log").is_symlink():
        raise ValueError(f"Unexpected report symlink at {out}")
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    rows = [
        dict(
            scene_id=p["scene_id"],
            artifact_uuid=p["preferred_artifact_uuid"],
            hf_revision=p["hf_revision"],
            bev_split=p["split"],
            status="pending",
        )
        for p in scenes
    ]
    info = dict(
        mode=mode,
        scope=path.stem,
        split_sha256=maps.SPLIT_SHA,
        target=len(rows),
        dataset_scenes=len(maps.selection()),
        replay=mode == "verify" and (not args.full or args.deep),
        capture_seconds=0,
        new_captures=0,
        capture_returncode=None,
        errors=[],
    )
    interrupted = False
    models = version = None

    def progress(stage):
        ci.atomic_json(
            out / "progress.json",
            dict(
                stage=stage,
                target=len(rows),
                counts=Counter(r["status"] for r in rows),
                elapsed_s=round(time.monotonic() - start, 1),
            ),
        )

    try:
        progress("preflight")
        if mode in ("pilot", "annotate"):
            print("Checking both local ONNX models", flush=True)
            models = labels.load_models(args.threads)
            version = labels.recipe(models)
            info["recipe_sha256"] = version["sha256"]
        before = recordings(raw)
        wanted = {r["scene_id"] for r in rows}
        if (
            mode in ("pilot", "collect")
            and not args.no_capture
            and wanted.difference(before)
        ):
            if shutil.disk_usage(root).free < args.min_free_gib * 2**30:
                raise RuntimeError(f"Not enough free space before capture on {root}")
            progress("recording")
            t = time.monotonic()
            info["capture_returncode"] = capture(args, path)
            info["capture_seconds"] = round(time.monotonic() - t, 3)
            if info["capture_returncode"]:
                info["errors"].append(
                    "Collector returned a failure. Inspect raw/reports/jepa_capture.csv and logs."
                )
        with ci.ExclusiveLease(ci.control_dir(raw) / "batch.lock"):
            ready = recordings(raw)
            info["new_captures"] = len(wanted.intersection(ready).difference(before))
            attempts = last_attempts(raw)
            for row in rows:
                s = row["scene_id"]
                if s not in ready:
                    row.update(
                        status="missing", last_capture=attempts.get(s, "not_attempted")
                    )
                else:
                    row["clip_id"] = ready[s]
            stage = "auditing" if mode in ("verify", "collect") else "annotating"
            progress(stage)
            for i, (row, pref) in enumerate(zip(rows, scenes, strict=True), 1):
                if row["status"] == "missing":
                    continue
                if (
                    mode != "verify"
                    and shutil.disk_usage(root).free < args.min_free_gib * 2**30
                ):
                    raise RuntimeError(
                        f"Less than {args.min_free_gib} GiB free. Resume after making space."
                    )
                print(
                    f"[{i}/{len(rows)}] {row['clip_id']} {row['scene_id']}", flush=True
                )
                ts = time.monotonic()
                try:
                    process(args, row, pref, models, version, path.stem == "pilot")
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                    print(row["error"], file=sys.stderr, flush=True)
                    with (out / "errors.log").open("a", encoding="utf8") as fp:
                        print(row["scene_id"], file=fp)
                        traceback.print_exc(file=fp)
                row["audit_and_work_seconds"] = round(time.monotonic() - ts, 3)
                print(row["status"], row.get("frames", "-"), "frames", flush=True)
                progress(stage)
    except KeyboardInterrupt:
        info["errors"].append("Interrupted. Run the same command to resume.")
        interrupted = True
    except Exception as exc:
        info["errors"].append(f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    info["elapsed_seconds"] = round(time.monotonic() - start, 3)
    report = batch_report.write(root, out, rows, info)
    progress(report["result"])
    for err in report["errors"]:
        print(err, file=sys.stderr)
    print(
        f"{report['result']} · raw {report['raw_ok']}/{len(rows)} · labels {report['labels_ok']}/{len(rows)}"
    )
    print("Review:", (out / "index.html").as_uri())
    print("Share:", out / "audit.zip")
    return 130 if interrupted else int(report["result"] != "PASS")


def stop(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop)
    try:
        sys.exit(run(parse()))
    except (ValueError, OSError, RuntimeError, KeyError, TypeError) as exc:
        sys.exit(f"Step 6D stopped: {exc}")
