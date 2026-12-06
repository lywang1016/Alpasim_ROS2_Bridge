#!/usr/bin/env python3
"""Collect one verified clip per logical scene with release fallback and resume.

All project/data paths are explicit command-line arguments. Keep the existing
START END inclusive range, GT playback planner and ordinary external driver.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "src/alpasim_dataset_tools"))
from alpasim_dataset_tools.capture_identity import (
    ExclusiveLease,
    active_path,
    atomic_json,
    canonical_uuid,
    control_dir,
    make_context,
    read_json,
    receipt_path,
    recorder_ready,
    scan_complete_clips,
    scene_uuid,
    write_scene_index,
)

REPORT_FIELDS = (
    "timestamp",
    "scene_index",
    "scene_id",
    "status",
    "selected_uuid",
    "release",
    "source_name",
    "candidate_rank",
    "attempted_candidates",
    "clip_id",
    "recording_uuid",
    "details",
)
RELEASE_ORDER = {"2601": 1, "2601_local": 1, "2604": 2, "2507": 3}
CAMERA_SPEC = "[{height:480,width:854,logical_id:camera_cross_left_120fov,frame_interval_us:100000,shutter_duration_us:30000},{height:480,width:854,logical_id:camera_front_wide_120fov,frame_interval_us:100000,shutter_duration_us:30000},{height:480,width:854,logical_id:camera_front_tele_30fov,frame_interval_us:100000,shutter_duration_us:30000},{height:480,width:854,logical_id:camera_cross_right_120fov,frame_interval_us:100000,shutter_duration_us:30000}]"


def load_candidates(path, start, end):
    required = {
        "scene_index",
        "candidate_rank",
        "scene_id",
        "uuid",
        "release",
        "source_name",
        "source_suite_id",
        "scenes_csv",
    }
    groups, index_scenes, artifact_scenes, seen = {}, {}, {}, set()
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Candidate manifest needs columns {sorted(required)}")
        for raw in reader:
            row = {key: (value or "").strip() for key, value in raw.items()}
            index = int(row["scene_index"])
            scene = row["scene_id"]
            scene_uuid(scene)
            artifact = canonical_uuid(row["uuid"])
            if artifact != row["uuid"]:
                raise ValueError("Catalog artifact UUID must be canonical")
            previous = index_scenes.setdefault(index, scene)
            if previous != scene:
                raise ValueError(f"Scene index {index} refers to two scenes")
            prior_scene = artifact_scenes.setdefault(artifact, scene)
            if prior_scene != scene:
                raise ValueError(f"Artifact {artifact} maps to multiple logical scenes")
            if not start <= index <= end:
                continue
            key = (scene, artifact)
            if key in seen:
                continue
            seen.add(key)
            entry = groups.setdefault(scene, {"index": index, "candidates": []})
            if entry["index"] != index:
                raise ValueError(f"Logical scene {scene} has inconsistent indices")
            entry["candidates"].append(row)
    selected = sorted(groups.items(), key=lambda item: (item[1]["index"], item[0]))
    for _, entry in selected:
        entry["candidates"].sort(
            key=lambda row: (
                RELEASE_ORDER.get(row["release"], 99),
                int(row["candidate_rank"]),
                row["uuid"],
            )
        )
    return selected


def resolve_catalog(row, alpasim_root, manifest):
    value = Path(row["scenes_csv"]).expanduser()
    if not value.is_absolute():
        value = manifest.parent / value
    if value.is_file():
        return value.resolve()
    moved = alpasim_root / "data/scenes" / value.name
    if moved.is_file():
        return moved.resolve()
    raise FileNotFoundError(f"Catalog missing: {value}; also tried {moved}")


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        process.wait()


def run_child(command, *, cwd, timeout=None, env=None):
    # New process group makes timeout/Ctrl+C stop uv and its child, too.
    process = subprocess.Popen(command, cwd=cwd, env=env, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        stop_process(process)
        return 124
    except BaseException:
        stop_process(process)
        raise


def wait_ready(output_root, timeout):
    deadline = time.monotonic() + timeout
    last_error = None
    while True:
        try:
            ready = recorder_ready(output_root)
            if ready.get("require_scene_identity") is not True:
                raise ValueError(
                    "Batch collection requires require_scene_identity=true"
                )
            return ready
        except (OSError, ValueError) as exc:
            last_error = exc
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Recorder is not ready for {output_root}: {last_error}")
        time.sleep(0.2)


def wait_receipt(output_root, identity, timeout):
    deadline = time.monotonic() + timeout
    path = receipt_path(output_root, identity["recording_uuid"])
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f'No finalized recording receipt for {identity["scene_id"]}. Check recorder output_root and terminal errors.'
            )
        time.sleep(0.2)
    receipt = read_json(path)
    for key in ("recording_uuid", "scene_id", "artifact_uuid"):
        if receipt.get(key) != identity[key]:
            raise ValueError(f"Recorder receipt mismatches {key}")
    if receipt.get("status") != "complete":
        raise RuntimeError(f"Recording was not accepted: {receipt}")
    clip_id = receipt.get("clip_id", "")
    if not clip_id.startswith("test_clip_") or "/" in clip_id or "\\" in clip_id:
        raise ValueError("Recorder returned an invalid clip_id")
    clip = Path(output_root) / clip_id
    saved = read_json(clip / "scene_identity.json")
    validation = read_json(clip / "validation.json")
    for key in ("recording_uuid", "scene_id", "artifact_uuid"):
        if saved.get(key) != identity[key]:
            raise ValueError(f"Completed clip mismatches {key}")
    if (
        saved.get("scene_verified") is not True
        or saved.get("state") != "complete"
        or validation.get("valid") is not True
        or validation.get("map_scene_id") != identity["scene_id"]
    ):
        raise ValueError(
            "Recorder receipt does not have a valid, matching completed clip"
        )
    return receipt


def wizard_command(args, *, scene_id, work):
    return [
        "uv",
        "run",
        "--project",
        str(args.alpasim_root / "src/wizard"),
        "alpasim_wizard",
        "deploy=local",
        "driver=manual",
        "driver_source=external_static",
        "topology=1gpu",
        f'wizard.log_dir={json.dumps(str(work / "wizard-log"))}',
        f'hydra.run.dir={json.dumps(str(work / "hydra"))}',
        "scenes.scene_ids=" + json.dumps([scene_id]),
        "scenes.scenes_csv=" + json.dumps([str(work / "candidate-scenes.csv")]),
        f'scenes.scene_cache={json.dumps(str(work / "nre-artifacts"))}',
        "wizard.external_services.driver=" + json.dumps([args.driver_address]),
        "runtime.endpoints.renderer.n_concurrent_rollouts=1",
        "runtime.endpoints.driver.n_concurrent_rollouts=1",
        "runtime.endpoints.physics.n_concurrent_rollouts=1",
        "runtime.endpoints.controller.n_concurrent_rollouts=1",
        "runtime.simulation_config.n_rollouts=1",
        f"runtime.simulation_config.n_sim_steps={args.n_sim_steps}",
        "runtime.simulation_config.control_timestep_us=100000",
        "runtime.simulation_config.pose_reporting_interval_us=100000",
        "+runtime.simulation_config.realtime_factor=1.0",
        "runtime.simulation_config.cameras=" + CAMERA_SPEC,
    ]


def append_report(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as stream:
            if next(csv.reader(stream), []) != list(REPORT_FIELDS):
                raise ValueError(
                    f"Existing report has another schema: {path}. Use a new --report path."
                )
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({"timestamp": datetime.now(timezone.utc).isoformat(), **row})


def collect(args, *, runner=run_child):
    selected = load_candidates(
        args.candidate_manifest, args.start_index, args.end_index
    )
    if not selected:
        raise ValueError("No logical scenes selected in the inclusive range")
    completed_rows = scan_complete_clips(args.output_root)
    completed = {row["scene_id"]: row for row in completed_rows}
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "DRY_RUN",
                    "output_root": str(args.output_root),
                    "scene_count": len(selected),
                    "scenes": [
                        dict(
                            scene_index=entry["index"],
                            scene_id=scene,
                            candidates=len(entry["candidates"]),
                            already_recorded=scene in completed,
                        )
                        for scene, entry in selected
                    ],
                },
                indent=2,
            )
        )
        return 0
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    counters = {"success": 0, "skipped_existing": 0, "download_failed": 0, "failed": 0}
    current_identity = None
    with ExclusiveLease(control_dir(args.output_root) / "batch.lock"):
        write_scene_index(args.output_root, completed_rows)
        wait_ready(args.output_root, args.recorder_timeout_s)
        try:
            for position, (scene, entry) in enumerate(selected, 1):
                base = {"scene_index": entry["index"], "scene_id": scene}
                if scene in completed:
                    existing = completed[scene]
                    append_report(
                        args.report,
                        {
                            **base,
                            "status": "skipped_existing",
                            "selected_uuid": existing["artifact_uuid"],
                            "release": existing["release"],
                            "source_name": existing["source_name"],
                            "clip_id": existing["clip_id"],
                            "recording_uuid": existing["recording_uuid"],
                            "details": "Already has one verified complete clip",
                        },
                    )
                    counters["skipped_existing"] += 1
                    print(
                        f'[{position}/{len(selected)}] SKIP {scene}: {existing["clip_id"]}',
                        flush=True,
                    )
                    continue
                print(
                    f'[{position}/{len(selected)}] scene_index={entry["index"]} scene_id={scene}',
                    flush=True,
                )
                attempts, errors, started = 0, [], False
                for candidate in entry["candidates"]:
                    attempts += 1
                    try:
                        catalog = resolve_catalog(
                            candidate, args.alpasim_root, args.candidate_manifest
                        )
                    except FileNotFoundError as exc:
                        errors.append(str(exc))
                        continue
                    with tempfile.TemporaryDirectory(
                        prefix=f'alpasim-capture-{entry["index"]}-', dir=args.work_root
                    ) as temporary:
                        work = Path(temporary)
                        for name in ("nre-artifacts", "wizard-log", "hydra"):
                            (work / name).mkdir()
                        prepare = [
                            "uv",
                            "run",
                            "--project",
                            str(args.alpasim_root / "src/wizard"),
                            "python",
                            str(SCRIPT_DIR / "prepare_static_occupancy_candidate.py"),
                            "--catalog",
                            str(catalog),
                            "--scene-id",
                            scene,
                            "--uuid",
                            candidate["uuid"],
                            "--scene-cache",
                            str(work / "nre-artifacts"),
                            "--candidate-catalog",
                            str(work / "candidate-scenes.csv"),
                            "--result-json",
                            str(work / "preflight.json"),
                        ]
                        print(
                            f"  Candidate release={candidate['release']} artifact_uuid={candidate['uuid']}; download timeout={args.download_timeout_s}s",
                            flush=True,
                        )
                        code = runner(
                            prepare,
                            cwd=args.alpasim_root,
                            timeout=args.download_timeout_s,
                        )
                        if code != 0:
                            errors.append(
                                f"{candidate['release']}:{candidate['uuid']}:prepare_status_{code}"
                            )
                            continue
                        ready = wait_ready(args.output_root, args.recorder_timeout_s)
                        current_identity = make_context(
                            candidate,
                            read_json(work / "preflight.json"),
                            ready["recorder_instance"],
                        )
                        atomic_json(active_path(args.output_root), current_identity)
                        command = wizard_command(args, scene_id=scene, work=work)
                        env = dict(os.environ)
                        env["ALPASIM_STATIC_OCCUPANCY_ENABLED"] = "1"
                        started = True
                        code = runner(command, cwd=args.alpasim_root, env=env)
                        details, status, receipt = "", "success", None
                        try:
                            if code != 0:
                                raise RuntimeError(
                                    f"AlpaSim exited with status {code}; no artifact fallback after simulation starts"
                                )
                            receipt = wait_receipt(
                                args.output_root,
                                current_identity,
                                args.recorder_timeout_s,
                            )
                        except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
                            status, details = "failed", str(exc)
                        append_report(
                            args.report,
                            {
                                **base,
                                "status": status,
                                "selected_uuid": candidate["uuid"],
                                "release": candidate["release"],
                                "source_name": candidate["source_name"],
                                "candidate_rank": candidate["candidate_rank"],
                                "attempted_candidates": attempts,
                                "clip_id": receipt["clip_id"] if receipt else "",
                                "recording_uuid": current_identity["recording_uuid"],
                                "details": details
                                or "Simulation and verified recording both completed",
                            },
                        )
                        counters[status] += 1
                        if receipt:
                            completed[scene] = {
                                "clip_id": receipt["clip_id"],
                                **current_identity,
                            }
                            print(
                                f"  SAVED {receipt['clip_id']} scene_id={scene} artifact_uuid={candidate['uuid']}",
                                flush=True,
                            )
                        else:
                            print(
                                f"  FAILED {scene}: {details}",
                                file=sys.stderr,
                                flush=True,
                            )
                        atomic_json(
                            active_path(args.output_root),
                            {**current_identity, "state": "closed"},
                        )
                        current_identity = None
                        break
                if not started:
                    counters["download_failed"] += 1
                    append_report(
                        args.report,
                        {
                            **base,
                            "status": "download_failed",
                            "attempted_candidates": attempts,
                            "details": "; ".join(errors),
                        },
                    )
        finally:
            if current_identity is not None:
                atomic_json(
                    active_path(args.output_root),
                    {**current_identity, "state": "closed"},
                )
    print(
        json.dumps(
            {
                "status": (
                    "PASS"
                    if not counters["failed"] and not counters["download_failed"]
                    else "PARTIAL"
                ),
                "selected_scenes": len(selected),
                **counters,
                "scene_index": str(args.output_root / "scene_index.csv"),
                "report": str(args.report),
            },
            indent=2,
        )
    )
    return 0 if not counters["failed"] and not counters["download_failed"] else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start_index", type=int, nargs="?", default=1)
    parser.add_argument("end_index", type=int, nargs="?", default=999999999)
    parser.add_argument("--alpasim-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--work-root", type=Path, default=Path("/tmp"))
    parser.add_argument("--driver-address", default="172.18.0.1:6789")
    parser.add_argument("--download-timeout-s", type=float, default=180)
    parser.add_argument("--recorder-timeout-s", type=float, default=120)
    parser.add_argument("--n-sim-steps", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    args.alpasim_root = args.alpasim_root.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.work_root = args.work_root.expanduser().resolve()
    args.candidate_manifest = (
        (
            args.candidate_manifest
            or args.alpasim_root / "data/scenes/static_occupancy_scene_candidates.csv"
        )
        .expanduser()
        .resolve()
    )
    args.report = (
        (
            args.report
            or args.output_root / "reports/static_occupancy_streaming_report_v2.csv"
        )
        .expanduser()
        .resolve()
    )
    if args.start_index < 1 or args.end_index < args.start_index:
        parser.error("Expected a positive inclusive START END range")
    if (
        args.download_timeout_s <= 0
        or args.recorder_timeout_s <= 0
        or args.n_sim_steps <= 0
    ):
        parser.error("Timeouts and n-sim-steps must be positive")
    if not (args.alpasim_root / "src/wizard").is_dir():
        parser.error(
            f'AlpaSim wizard project not found: {args.alpasim_root / "src/wizard"}'
        )
    return args


def _interrupt_batch(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    previous_sigterm = signal.signal(signal.SIGTERM, _interrupt_batch)
    try:
        return collect(parse_args(argv))
    except KeyboardInterrupt:
        print(
            "Batch interrupted; active child stopped, source context closed. No old clips deleted.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
