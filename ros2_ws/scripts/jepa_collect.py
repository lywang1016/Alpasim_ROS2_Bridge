# SPDX-License-Identifier: Apache-2.0
"""Serial NuRec traversal with fresh headless ROS bridge nodes per scene."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import edge_host as h
import ros_docker
import run_gt_dataset_streaming_static_occupancy as legacy
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store
from alpasim_dataset_tools.jepa_sync import CAMERAS, PROFILE

from auto_annotation import maps

SCRIPTS = h.SCRIPTS
BRIDGE = h.WS / "src/alpasim_bridge"
NODES = (
    ("ego_state_publisher", "alpasim_sensor_publisher", "ego_sensor"),
    ("actor_state_publisher", "actor_state_publisher", "actor_export"),
    ("map_server", "alpasim_map_server", "map_server"),
    (
        "ground_truth_trajectory_server",
        "ground_truth_trajectory_server",
        "ground_truth_trajectory_server",
    ),
    ("navigation_state_publisher", "navigation_state_publisher", "navigation_state"),
    (
        "ground_truth_future_publisher",
        "ground_truth_future_publisher",
        "ground_truth_future",
    ),
    ("executed_path_publisher", "executed_path_publisher", "executed_path"),
)
GT_COMMAND = ["/bin/bash", str(SCRIPTS / "ros_sim")]
PORTS = (15001, 15002, 15003, 15004, 15005)


def parse(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("start", type=int, nargs="?", default=1)
    p.add_argument("end", type=int, nargs="?", default=999999999)
    p.add_argument(
        "--manifest", type=Path, help="Existing multi-release scene candidate CSV"
    )
    p.add_argument(
        "--require-static",
        action="store_true",
        help="Reject assets without usable static columns",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--batch-plan", type=Path, help="Exact Step 6D scope for --bev-v2")
    p.add_argument(
        "--bev-v2",
        action="store_true",
        help="Pin V2 resources and retain original maps, independently of static mesh support",
    )
    p.add_argument(
        "--jpeg-quality", default=90, type=int, choices=range(1, 101), metavar="1..100"
    )
    p.add_argument("--min-free-gib", default=8.0, type=float)
    p.add_argument("--download-timeout", default=600, type=int)
    p.add_argument(
        "--pace",
        type=float,
        default=1.0,
        help="Simulation time / wall time. Try 0.5 if frames drop.",
    )
    p.add_argument(
        "--stop-after-failures",
        type=int,
        default=3,
        help="Consecutive bad scenes before stopping",
    )
    p.add_argument(
        "--work-root",
        type=Path,
        help="Scratch directory for one USDZ. Defaults to runs under this repo.",
    )
    a = p.parse_args(args)
    if (
        a.start < 1
        or a.end < a.start
        or a.download_timeout < 1
        or a.stop_after_failures < 1
    ):
        p.error("Need a positive inclusive range and positive timeouts/counts")
    if not 0 < a.pace <= 5 or not 0 <= a.min_free_gib < 1e6:
        p.error("Invalid pace or disk reserve")
    if a.batch_plan and not a.bev_v2:
        p.error("--batch-plan requires --bev-v2")
    a.raw = a.raw.expanduser().resolve()
    a.runs = h.inside_checkout(h.ROOT / "runs")
    a.work = a.work_root.expanduser().resolve() if a.work_root else a.runs
    return a


def manifest_for(a):
    scenes = h.ROOT / "data/scenes"
    local = ci.control_dir(a.raw) / "candidates.csv"
    if a.manifest:
        manifest = a.manifest.expanduser().resolve()
    elif local.is_file():
        return local
    else:
        manifest = scenes / "static_occupancy_scene_candidates.csv"
        if not manifest.is_file():
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_suffix(".part")
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "generate_static_occupancy_scene_candidates.py"),
                    "--scenes-dir",
                    str(scenes),
                    "--output",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(local)
            return local
    # Materialize a portable snapshot, resolving old absolute lab paths by basename.
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not rows or not {"scenes_csv", "candidate_rank", "scene_index"}.issubset(fields):
        raise ValueError(
            "Expected static_occupancy_scene_candidates.csv with ranked artifact rows"
        )
    if manifest == local:
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".part")
    with tmp.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            for k in ("scenes_csv", "suites_csv"):
                if not row.get(k):
                    continue
                path = Path(row[k])
                moved = scenes / path.name
                if not path.is_absolute():
                    path = manifest.parent / path
                if not path.is_file() or h.in_old_checkout(path):
                    path = moved
                row[k] = os.path.relpath(path, local.parent)
            writer.writerow(row)
    if local.exists():
        try:
            if legacy.load_candidates(tmp, 1, 10**9) != legacy.load_candidates(
                local, 1, 10**9
            ):
                raise ValueError(
                    f"Resume uses the saved catalog {local}. Omit --manifest."
                )
        finally:
            tmp.unlink(missing_ok=True)
    else:
        legacy.load_candidates(tmp, 1, 10**9)
        tmp.replace(local)
    return local


def wizard(a, scene, work, run):
    return [
        h.python_in(h.SIM_ENV),
        "-m",
        "alpasim_wizard",
        "deploy=local",
        "topology=1gpu",
        "driver=edge_ros_external",
        "driver_source=external_static",
        "controller=nonlinear",
        "+exp/presets=gt_replay",
        "+ros2_sensors=ros_step_6cam",
        "scenes.scene_ids=" + json.dumps([scene]),
        "scenes.scenes_csv=" + json.dumps([str(work / "candidate-scenes.csv")]),
        "scenes.scene_cache=" + json.dumps(str(work / "nre-artifacts")),
        "runtime.simulation_config.edge_v5_route_index_dir=null",
        "runtime.simulation_config.n_sim_steps=200",
        f"runtime.simulation_config.realtime_factor={a.pace}",
        "wizard.log_dir=" + json.dumps(str(run)),
        "hydra.run.dir=" + json.dumps(str(run / "hydra")),
        "eval.enabled=false",
    ]


def wait_for(predicate, processes, what, seconds=40):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for name, proc in processes:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with {proc.returncode}. See the capture logs."
                )
        if predicate():
            return
        time.sleep(0.2)
    raise TimeoutError(f"Timed out waiting for {what}. Check reports/logs.")


def open_ports():
    # Linux reports IPv4 and IPv6 listening sockets here. Do not connect to the data ports.
    ports = set()
    for name in ("tcp", "tcp6"):
        path = Path("/proc/net") / name
        if path.exists():
            for line in path.read_text().splitlines()[1:]:
                cols = line.split()
                if cols[3] == "0A":
                    ports.add(int(cols[1].split(":")[1], 16))
    return ports


def process(stack, processes, log, name, cmd, env):
    out = stack.enter_context((log / (name + ".log")).open("w", encoding="utf8"))
    p = subprocess.Popen(
        cmd,
        cwd=h.ROOT,
        env=env,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    processes.append((name, p))
    stack.callback(legacy.stop_process, p)


def source_ros_env():
    env = h.ros_environment(h.host_environment(), overlay=True)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(h.WS / "src/alpasim_dataset_tools"), str(BRIDGE), env["PYTHONPATH"]]
    )
    return env


def verify_ros(ros):
    for module, _, config in NODES:
        for path in (
            BRIDGE / "alpasim_bridge" / (module + ".py"),
            BRIDGE / "config" / (config + ".yaml"),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Missing headless bridge source: {path}")
    subprocess.run(
        [
            str(h.SYSTEM_PYTHON),
            "-s",
            "-c",
            "import importlib;"
            f"[importlib.import_module('alpasim_bridge.'+m) for m in {[x[0] for x in NODES]!r}];"
            "from alpasim_bridge import ego_state_publisher as sensor;"
            "from alpasim_dataset_tools.jepa_recorder import CAMERAS;"
            "assert all(sensor.CAMERA_FRAME_IDS.get(v)==v+'_optical' and "
            "sensor.CAMERA_TOPICS.get(v)=='/alpasim/camera/'+k+'/image' and "
            "sensor.CAMERA_CALIBRATION_TOPICS.get(v)=='/alpasim/camera/'+k+'/calibration' "
            "for k,v in CAMERAS.items()),'Six-camera bridge topic or calibration mismatch'",
        ],
        env=ros,
        check=True,
    )


@contextmanager
def host_stack(a):
    busy = set((*PORTS, 6791)) & open_ports()
    if busy:
        raise RuntimeError(f"Stop ros_sim/bridge first. Ports in use: {sorted(busy)}")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("0.0.0.0", 15000))
    ros = source_ros_env()
    verify_ros(ros)
    log = a.raw / "reports/logs"
    log.mkdir(parents=True, exist_ok=True)
    print(
        f"Starting GT, shared driver and six-camera recorder. Logs in {log}", flush=True
    )
    with ExitStack() as stack:
        procs = []
        env = h.host_environment()
        process(stack, procs, log, "planner", GT_COMMAND + ["planner", "gt"], env)
        process(stack, procs, log, "driver", GT_COMMAND + ["driver"], env)
        started = time.time()
        process(
            stack,
            procs,
            log,
            "recorder",
            [
                str(h.SYSTEM_PYTHON),
                "-s",
                "-u",
                "-m",
                "alpasim_dataset_tools.jepa_recorder",
                "--ros-args",
                "--params-file",
                str(h.WS / "src/alpasim_dataset_tools/config/data_batch_recorder.yaml"),
                "-p",
                f"output_root:={a.raw}",
                "-p",
                "require_scene_identity:=true",
                "-p",
                "clip_prefix:=test_clip_",
                "-p",
                f"jpeg_quality:={a.jpeg_quality}",
                "-p",
                "image_queue_size:=24",
                "-p",
                "use_sim_time:=false",
            ],
            ros,
        )

        def ready():
            try:
                status = ci.recorder_ready(a.raw)
                return (
                    status["heartbeat_unix"] >= started
                    and status.get("recorder_version") == PROFILE
                    and h.registry().current(h.ROOT / ".local") == "gt"
                    and 6791 in open_ports()
                )
            except (ValueError, OSError, KeyError):
                return False

        wait_for(ready, procs, "GT + driver + recorder")
        yield procs, ros


@contextmanager
def bridge(a, procs, env, sid):
    # The original sensor publisher sends calibration once per process.
    log = a.raw / "reports/logs" / sid
    log.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        running = list(procs)
        if set(PORTS) & open_ports():
            raise RuntimeError("Previous bridge still active")
        for module, node, config in NODES:
            cmd = [
                str(h.SYSTEM_PYTHON),
                "-s",
                "-u",
                "-m",
                "alpasim_bridge." + module,
                "--ros-args",
                "-r",
                f"__node:={node}",
                "--params-file",
                str(BRIDGE / f"config/{config}.yaml"),
            ]
            if config in {"navigation_state", "ground_truth_future", "executed_path"}:
                cmd += ["-p", "use_sim_time:=true"]
            process(stack, running, log, module, cmd, env)
        wait_for(lambda: set(PORTS) <= open_ports(), running, "bridge listeners")
        time.sleep(0.6)
        wait_for(lambda: True, running, "ROS nodes")
        yield running


def extract_geometry(path, stage, info):
    from alpasim_utils.static_environment import extract_static_environment

    result = extract_static_environment(path, stage)
    if result.column_count <= 0:
        raise ValueError("Empty static geometry")
    meta = ci.read_json(stage / "metadata.json")
    # The extractor falls back to the USDZ stem when metadata has no scene_id.
    if not info.get("asset_metadata_scene_id") and meta["scene_id"] == path.stem:
        meta["scene_id"] = info["scene_id"]
        meta["scene_id_source"] = "catalog"
        ci.atomic_json(stage / "metadata.json", meta)
    if (
        meta["scene_id"] != info["scene_id"]
        or meta["scene_uuid"] != info["uuid"]
        or meta["frame_id"] != "map"
    ):
        raise ValueError("Static geometry identity or frame mismatch")
    print(f"Static columns: {result.column_count}", flush=True)


def prepare(a, manifest, row, work):
    path = legacy.resolve_catalog(row, h.ROOT, manifest)
    command = [
        sys.executable,
        str(SCRIPTS / "prepare_static_occupancy_candidate.py"),
        "--catalog",
        str(path),
        "--scene-id",
        row["scene_id"],
        "--uuid",
        row["uuid"],
        "--scene-cache",
        str(work / "nre-artifacts"),
        "--candidate-catalog",
        str(work / "candidate-scenes.csv"),
        "--result-json",
        str(work / "preflight.json"),
    ]
    if "bev_revision" in row:
        command.extend(["--download-commit", maps.src.COMMITS[row["bev_revision"]]])
    code = legacy.run_child(
        command,
        cwd=h.ROOT,
        timeout=a.download_timeout,
        env=h.sim_environment(h.host_environment()),
    )
    if code:
        raise RuntimeError(f"Download/preflight status {code}")
    info = ci.read_json(work / "preflight.json")
    if (
        "bev_revision" in row
        and info.get("download_commit") != maps.src.COMMITS[row["bev_revision"]]
    ):
        raise ValueError("Preflight did not confirm the pinned HF commit")
    ready = legacy.wait_ready(a.raw, 20)
    if ready.get("recorder_version") != PROFILE:
        raise RuntimeError("Wrong recorder profile")
    ident = ci.make_context(row, info, ready["recorder_instance"])
    ident.update(
        profile=PROFILE,
        has_static=bool(info["supports_static_occupancy"]),
        require_static=a.require_static,
        min_run=74,
        min_frames=150,
        min_coverage=0.95,
        parameters=dict(
            steps=200,
            pace=a.pace,
            jpeg_quality=a.jpeg_quality,
            control_timestep_us=100000,
            shutter_duration_us=30000,
            sensor_config="ros_step_6cam",
            planner="gt",
            controller="nonlinear",
            trajectory_source="executed",
            v5_text=False,
        ),
    )
    if "bev_split" in row:
        pref = dict(
            scene_id=row["scene_id"],
            preferred_artifact_uuid=row["uuid"],
            hf_revision=row["bev_revision"],
            split=row["bev_split"],
        )
        ident["bev_split"] = maps.match(ident, pref)
    if a.require_static and not ident["has_static"]:
        raise ValueError(f"Missing mesh members: {info['missing_members']}")
    return ident


def run_scene(a, work, identity, stack):
    sid = identity["recording_uuid"]
    with bridge(a, *stack, sid) as processes:
        with tempfile.TemporaryDirectory(
            prefix="gt-ros-", dir=a.runs, ignore_cleanup_errors=True
        ) as folder:
            run = Path(folder)
            if h.registry().current(h.ROOT / ".local") != "gt":
                raise RuntimeError("GT planner is not active")
            ci.atomic_json(ci.active_path(a.raw), identity)
            try:
                env = h.sim_environment(h.host_environment())
                env["ALPASIM_STATIC_OCCUPANCY_ENABLED"] = "0"
                try:
                    code = ros_docker.run_wizard(
                        wizard(a, identity["scene_id"], work, run), h.ROOT, env, run
                    )
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    print(f"Wizard failed: {exc}", file=sys.stderr)
                    code = 1
                if code == 130:
                    raise KeyboardInterrupt
                if any(p.poll() is not None for _, p in processes):
                    code = code or 1
                ci.atomic_json(
                    ci.control_dir(a.raw) / "results" / (sid + ".json"),
                    dict(
                        exit_code=code,
                        recording_uuid=sid,
                        wall_time=time.time(),
                        wizard_run=run.name,
                    ),
                )
                if code:
                    if (run / "docker-compose.yaml").is_file():
                        print(f"Wizard failed with code {code}", file=sys.stderr)
                    # Permit an active recorder to finalize an invalid session.
                    time.sleep(0.8)
                    if not (ci.control_dir(a.raw) / "recorder_ready.json").exists():
                        raise RuntimeError(f"Wizard exit {code}, recorder gone")
                    status = ci.read_json(ci.control_dir(a.raw) / "recorder_ready.json")
                    if (
                        status["status"] == "ready"
                        and not ci.receipt_path(a.raw, sid).is_file()
                    ):
                        raise RuntimeError(f"Wizard exit {code} before recording")
                try:
                    result = legacy.wait_receipt(a.raw, identity, 240)
                except RuntimeError as exc:
                    receipt_path = ci.receipt_path(a.raw, sid)
                    if receipt_path.is_file():
                        receipt = ci.read_json(receipt_path)
                        clip = receipt.get("clip_id", "")
                        if (
                            receipt.get("recording_uuid") == sid
                            and clip.startswith("test_clip_")
                            and clip[10:].isdigit()
                        ):
                            validation = a.raw / (clip + ".tmp") / "validation.json"
                            if validation.is_file():
                                report = ci.read_json(validation)
                                raise RuntimeError(
                                    f"{clip}.tmp {receipt.get('failed_checks')} {details_for(report)}"
                                ) from exc
                    raise
                if code:
                    raise RuntimeError(f"Wizard exit {code}")
                return result
            finally:
                ci.atomic_json(ci.active_path(a.raw), {**identity, "state": "closed"})


def details_for(report):
    s = report.get("sync", {})
    if not s:
        return str(report.get("sync_error", "see validation.json"))
    repair = report.get("camera_recovery", {})
    gaps = report.get("state_gaps", {})
    return (
        f"six={s['matched']}/{s['expected_span']} coverage={s['coverage']:.1%} longest={s['longest_run']} "
        f"state_pairs={report.get('state_pairs', '?')} static={report.get('static_available')} "
        f"state_gap_max_ticks={gaps.get('longest', '?')} "
        f"asl_recovered={repair.get('recovered', 0)}/{repair.get('requested', 0)} "
        f"{repair.get('error', '')}"
    ).strip()


def collect_scene(a, manifest, entry, stack):
    attempts = []
    report = a.raw / "reports/jepa_capture.csv"
    for row in entry["candidates"]:
        scene = row["scene_id"]
        print(f"Trying {row['release']} {row['uuid']}", flush=True)
        with tempfile.TemporaryDirectory(prefix="jepa-", dir=a.work) as tmp:
            work = Path(tmp)
            (work / "nre-artifacts").mkdir()
            try:
                identity = prepare(a, manifest, row, work)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                attempts.append(f"{row['uuid']} {exc}")
                print(attempts[-1], flush=True)
                continue
            sid = identity["recording_uuid"]
            record = dict(
                scene_index=entry["index"],
                scene_id=scene,
                selected_uuid=row["uuid"],
                release=row["release"],
                source_name=row["source_name"],
                candidate_rank=row["candidate_rank"],
                attempted_candidates=len(attempts) + 1,
                recording_uuid=sid,
            )
            stage = ci.control_dir(a.raw) / "geometry" / sid
            path = (
                work / "nre-artifacts/all-usdzs" / (identity["artifact_uuid"] + ".usdz")
            )
            map_stage = None
            try:
                if "bev_split" in identity:
                    target = store.stage_path(a.raw, identity)
                    if target.exists() or target.is_symlink():
                        raise ValueError("Unexpected existing map stage")
                    map_stage = target
                    retained = maps.extract(path, target, identity, "preflight")
                    print(
                        f"V2 {identity['bev_split']} map={retained['map_status']} "
                        f"members={len(retained['files'])} bytes={retained['bytes']}",
                        flush=True,
                    )
                if identity["has_static"]:
                    try:
                        extract_geometry(
                            path, stage, ci.read_json(work / "preflight.json")
                        )
                    except (ValueError, KeyError, RuntimeError) as exc:
                        attempts.append(f"{sid} geometry: {exc}")
                        print(attempts[-1], flush=True)
                        continue
                result = run_scene(a, work, identity, stack)
                if "bev_split" in identity:
                    store.validate(
                        store.location(a.raw / result["clip_id"], "raw"),
                        identity,
                        identity["bev_split"],
                    )
            except (RuntimeError, ValueError, KeyError, OSError, TimeoutError) as exc:
                legacy.append_report(
                    report, dict(**record, status="failed", details=str(exc))
                )
                print(
                    f"FAILED {scene} {exc}. See {a.raw}/reports/logs/{sid}",
                    file=sys.stderr,
                )
                return False
            finally:
                if (
                    map_stage is not None
                    and map_stage.is_dir()
                    and not map_stage.is_symlink()
                ):
                    shutil.rmtree(map_stage)
                if stage.is_dir():
                    shutil.rmtree(stage)
            clip = result["clip_id"]
            summary = ci.read_json(a.raw / clip / "validation.json")
            details = details_for(summary)
            legacy.append_report(
                report, dict(**record, status="success", details=details, clip_id=clip)
            )
            print(f"SAVED {clip} {scene} {details}", flush=True)
            return True
    legacy.append_report(
        report,
        dict(
            scene_index=entry["index"],
            scene_id=scene,
            status="prepare_failed",
            attempted_candidates=len(attempts),
            details=" | ".join(attempts),
        ),
    )
    return False


def collect(a):
    with ci.ExclusiveLease(ci.control_dir(a.raw) / "batch.lock"):
        complete = ci.scan_complete_clips(a.raw)
        for row in complete:
            clip = a.raw / row["clip_id"]
            meta = ci.read_json(clip / "metadata.json")
            if (
                meta["dataset_format_version"] != PROFILE
                or tuple(meta["camera_names"]) != tuple(CAMERAS)
                or not (clip / "frames.jsonl").is_file()
            ):
                raise ValueError(
                    f"Other capture profile at {clip}. Use a fresh output root."
                )
        manifest = manifest_for(a)
        candidates = legacy.load_candidates(manifest, a.start, a.end)
        if not candidates:
            raise ValueError("Empty scene range")
        done = {r["scene_id"]: r for r in complete}
        if getattr(a, "bev_v2", False):
            candidates = maps.select_candidates(candidates, done)
            if getattr(a, "batch_plan", None):
                from auto_annotation.batch_plan import restrict

                candidates = restrict(candidates, a.batch_plan)
            choices = maps.selection()
            missing_maps = []
            for scene, _ in candidates:
                if scene not in done:
                    continue
                folder = a.raw / done[scene]["clip_id"]
                if not store.location(folder, "raw").exists():
                    missing_maps.append(folder.name)
                else:
                    maps.verify_existing(folder, choices[scene])
            if missing_maps:
                message = (
                    f"{len(missing_maps)} existing clips need map backfill. "
                    "Run bash auto_annotation/run maps RAW START END."
                )
                if not a.dry_run:
                    raise ValueError(message)
                print(message, flush=True)
        if a.require_static:
            for scene, _ in candidates:
                if scene in done:
                    clip = a.raw / done[scene]["clip_id"]
                    if not (store.location(clip, "mesh") / "columns.npz").is_file():
                        raise ValueError(
                            f"{clip} has no static geometry. Use a separate root for strict collection."
                        )
        pending = [(s, e) for s, e in candidates if s not in done]
        print(
            f"Catalog {manifest}\nSelected {len(candidates)}, existing {len(candidates)-len(pending)}, "
            f"pending {len(pending)}. First pending: {pending[0][0] if pending else '-'}",
            flush=True,
        )
        rows = [row for _, entry in pending for row in entry["candidates"]]
        missing = set()
        for name in sorted({row["scenes_csv"] for row in rows}):
            try:
                print(
                    "Source:",
                    legacy.resolve_catalog({"scenes_csv": name}, h.ROOT, manifest),
                    flush=True,
                )
            except FileNotFoundError:
                missing.add(name)
        missing_scenes = sum(
            all(c["scenes_csv"] in missing for c in entry["candidates"])
            for _, entry in pending
        )
        if missing_scenes:
            raise ValueError(
                f"{missing_scenes} scenes have no available catalog. Restore catalog files: {missing}"
            )
        if missing:
            print(f"Unavailable fallback catalogs: {missing}", flush=True)
        if not pending or a.dry_run:
            return 0
        for p in (a.work, a.runs):
            p.mkdir(exist_ok=True, parents=True)
        failures = consecutive = success = 0
        with host_stack(a) as stack:
            for i, (scene, entry) in enumerate(pending, 1):
                for p in (a.raw, a.work, a.runs):
                    if shutil.disk_usage(p).free < math.ceil(a.min_free_gib * 2**30):
                        raise RuntimeError(
                            f"Less than {a.min_free_gib} GiB free at {p}. Collection paused."
                        )
                wait_for(lambda: True, stack[0], "GT pipeline")
                print(f"\n[{i}/{len(pending)}] #{entry['index']} {scene}", flush=True)
                if collect_scene(a, manifest, entry, stack):
                    consecutive = 0
                    success += 1
                else:
                    failures += 1
                    consecutive += 1
                    if consecutive >= a.stop_after_failures:
                        print(
                            "Repeated failures. Check logs before resuming.",
                            file=sys.stderr,
                        )
                        break
        print(
            f"Saved {success}, failed {failures}, unattempted {len(pending)-success-failures}. See {a.raw}/reports"
        )
        return int(failures > 0)


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if sys.argv[1:] == ["--check-host"]:
            verify_ros(source_ros_env())
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import huggingface_hub,scipy,yaml,alpasim_utils.static_environment,alpasim_grpc.v0.logging_pb2",
                ],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "auto_annotation.tests.test_grid",
                    "ros2_ws.tests.test_jepa_asl",
                ],
                check=True,
            )
            print(
                "Host imports, topic mapping and synthetic grids OK. No simulator launched."
            )
            sys.exit(0)
        sys.exit(collect(parse()))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Collection stopped: {exc}")
