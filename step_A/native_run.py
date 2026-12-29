"""Single-process wizard generation, read-only overlays, and serial native execution."""

import csv
import json
import platform
from types import SimpleNamespace
from environment import device, images as check_images, output
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid
import yaml
from a_pilot import native
from a_pilot.common import digest, readj, require, savej, table, one
from experiment import COMMON, LOCK, ROOT, IMAGES, CONTAINER_MODEL, model_protocol, pin
from assets import timing, CAMERAS

CONFIGS = (
    "driver-config.yaml",
    "controller-config.yaml",
    "eval-config.yaml",
    "ego_mask_overrides.yaml",
    "generated-user-config-0.yaml",
    "trafficsim-config.yaml",
)
OFFLINE = dict(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    UV_OFFLINE="1",
    UV_NO_SYNC="1",
    PYTHONDONTWRITEBYTECODE="1",
)


def load(f):
    return yaml.safe_load(f.read_text())


def overlay(repo, dst):
    patch = ROOT / "native-hooks.patch"
    require(digest(patch) == COMMON["hooks"], "Capture patch drift")
    expected = LOCK["home_overlay_digests"]
    files = [line[6:] for line in patch.read_text().splitlines() if line.startswith("--- a/")]
    require(len(files) == 6 and set(files) == set(expected), "Overlay scope")
    dst.mkdir()
    for f in files:
        require(
            f.startswith(("src/driver/", "src/runtime/"))
            and ".." not in Path(f).parts
            and digest(repo / f) == expected[f][0],
            "Unexpected native source " + f,
        )
        (dst / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / f, dst / f)
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-d", dst, "-i", patch], check=True)
    for f in files:
        require(digest(dst / f) == expected[f][1], "Inactive or incorrect hook " + f)
        compile((dst / f).read_text(), f, "exec")
    return expected


def wizard_args(job):
    s = job / "setup"
    return [
        "uv",
        "run",
        "--offline",
        "--no-sync",
        "alpasim_wizard",
        "deploy=local",
        "topology=1gpu",
        "driver=alpamayo2_edge",
        "+exp/presets=alpamayo2_edge_public_2601",
        f'scenes.scene_suite_dirs=["{s}/suites"]',
        "scenes.suite_ids=[batch_001]",
        f'scenes.clip_catalog_csvs=["{s}/clip.csv"]',
        f"scenes.scene_cache={s}/cache",
        f"ego_hoods.banks={s}/hoods",
        f"driver.model.checkpoint_path={CONTAINER_MODEL}",
        "runtime.simulation_config.n_rollouts=1",
        "runtime.simulation_config.n_sim_steps=199",
        "runtime.simulation_config.write_asl=true",
        "eval.enabled=true",
        "eval.video.render_video=true",
        "eval.scene_score.enabled=true",
        "wizard.timeout=172800",
        f"wizard.log_dir={job}/native",
        f"wizard.prometheus.file_sd_dir={s}/file-sd",
        "hydra.job.chdir=true",
        f"hydra.run.dir={s}/hydra",
        "wizard.run_method=NONE",
        *[
            f"runtime.endpoints.{k}.n_concurrent_rollouts=1"
            for k in ("driver", "controller", "renderer", "physics", "trafficsim")
        ],
    ]


def verify_config(repo, job, row, file):
    n = job / "native"
    clip = row["scene_id"]
    scene = dict(source=dict(clip_id=clip, usdz_uuid=row["uuid"]), policy_start_us="AUTO")
    cfg = {k: load(n / k) for k in CONFIGS}
    user = cfg["generated-user-config-0.yaml"]
    require(user.pop("scenes") == [scene] == load(n / "scene-manifest.yaml")["scenes"], "Scene changed")
    data = Path(user["data_source_provider"]["usdz"].pop("data_dir")).relative_to("/mnt/nre-data")
    link = one((job / "setup/cache" / data).glob("*.usdz"), "materialized scene")
    require(link.samefile(file), "Incorrect USDZ materialization")
    spec = user["simulation_config"]
    require(
        spec["n_rollouts"] == 1 and [c["logical_id"] for c in spec["cameras"]] == CAMERAS,
        "Sensors or repetitions changed",
    )
    carlines = repo / "data/scenes/ego_textures/public_carline.yaml"
    source = load(carlines)[clip]
    masks = cfg["ego_mask_overrides.yaml"]
    bank = source["rig_config_id"]
    transformed = bank in load(repo / "data/ego-hood-transforms/public_carline.yaml")["sources"]
    expected = f"transformed_{bank}_{clip[7:]}_[a-f0-9]{{12}}" if transformed else bank
    require(
        list(masks) == [clip]
        and masks[clip]["camera_logical_ids"] == source["camera_logical_ids"]
        and re.fullmatch(expected, masks[clip]["rig_config_id"]),
        "Hood association changed",
    )
    for camera in source["camera_logical_ids"]:
        require(
            (job / "setup/hoods" / masks[clip]["rig_config_id"] / (camera + ".png")).stat().st_size > 0,
            "Missing hood texture",
        )
    cfg["ego_mask_overrides.yaml"] = digest(carlines)
    model = cfg["driver-config.yaml"]["model"]
    require(model["checkpoint_path"] == CONTAINER_MODEL, "Unpinned checkpoint")
    # Compare the effective model identity while the launch config keeps a pinned local path.
    model["checkpoint_path"] = LOCK["model_repo"]
    require(pin(cfg) == COMMON["configs"], "Effective native settings drifted: " + pin(cfg))
    return {k: digest(n / k) for k in CONFIGS}


def compose(repo, hf, job, file, gpu, seed, overlays):
    doc = load(job / "native/docker-compose.yaml")
    services = doc["services"]
    require(set(services) == set(COMMON["images"]), "Service set changed")
    devices = []
    for name, svc in services.items():
        require(
            svc["image"] == IMAGES["renderer" if name == "renderer-0" else "base"], "Image tag changed"
        )
        svc.pop("build", None)
        svc["pull_policy"] = "never"
        if "deploy" in svc:
            for spec in svc["deploy"]["resources"]["reservations"]["devices"]:
                require(
                    spec["driver"] == "nvidia" and "gpu" in spec["capabilities"],
                    "Unrecognized device request",
                )
                spec.pop("count", None)
                spec["device_ids"] = [gpu]
                devices.append(name)
        mounts = svc["volumes"]
        for idx, m in enumerate(mounts):
            if m in [f"{repo}/src:/repo/src", f"{repo}/plugins:/repo/plugins"]:
                mounts[idx] = m + ":ro"
            if m == f"{hf}:/root/.cache/huggingface":
                mounts[idx] = f"{hf}/hub:/root/.cache/huggingface/hub:ro"
            if m.endswith(":/mnt/drivers"):
                mounts[idx] = f"{job}/setup/drivers:/mnt/drivers:ro"
        if name in ("runtime-0", "renderer-0", "physics-0"):
            require(
                f"{job}/setup/cache:/mnt/nre-data" in mounts
                and f"{file.parent}:{file.parent}:ro" in mounts,
                "Missing scene mount",
            )
        if name == "runtime-0":
            require(
                f"{repo}/data/nav/v5_anonymized:/mnt/route:ro" in mounts, "Navigation mount mismatch"
            )
        if name == "driver-0":
            require(f"{hf}/hub:/root/.cache/huggingface/hub:ro" in mounts, "Model mount mismatch")
        if name in ("controller-0", "physics-0", "prometheus-0"):
            svc.setdefault("environment", []).extend([f"{k}={v}" for k, v in OFFLINE.items()])
        if name in ("driver-0", "runtime-0"):
            require(f"{repo}/src:/repo/src:ro" in mounts, "Writable source")
            mounts.extend([f"{ROOT}/a_pilot:/opt/a-pilot/a_pilot:ro", f"{job}/trace:/mnt/a-trace:rw"])
            for path in overlays:
                if Path(path).parts[1] == name.split("-")[0]:
                    mounts.append(f"{job}/overlay/{path}:/repo/{path}:ro")
            env = svc.setdefault("environment", [])
            require(
                isinstance(env, list) and not any(x.startswith("PYTHONPATH=") for x in env),
                "Service environment changed",
            )
            if name == "runtime-0":
                env.append(f"A_SESSION_SEED={seed}")
            env.extend(
                [
                    "A_TRACE_DIR=/mnt/a-trace",
                    "PYTHONPATH=/opt/a-pilot:/repo/src/driver/src:/repo/src/runtime:/repo/src/utils:/repo/src/grpc:/repo/src/eval/src",
                    *[f"{k}={v}" for k, v in OFFLINE.items()],
                ]
            )
    require(
        set(devices) == {"driver-0", "renderer-0", "physics-0", "prometheus-0"}, "GPU binding mismatch"
    )
    path = job / "setup/compose-a.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False, width=2000))
    return path


def prepare(repo, hf, job, task, asset, gpu):
    row = task["scene"]
    clip = row["scene_id"]
    file = Path(asset["path"])
    s = job / "setup"
    for key in ("setup/suites", "setup/cache", "setup/drivers", "plan", "trace"):
        (job / key).mkdir(parents=True)
    bank = load(repo / "data/scenes/ego_textures/public_carline.yaml")[clip]["rig_config_id"]
    if bank not in load(repo / "data/ego-hood-transforms/public_carline.yaml")["sources"]:
        shutil.copytree(repo / "data/nre-artifacts/ego-hoods" / bank, s / "hoods" / bank)
    times = timing(file, row)
    table(
        s / "clip.csv",
        [
            dict(
                uuid=row["uuid"],
                clip_id=clip,
                nre_version_string=row["nre_version"],
                path=str(file),
                last_modified=str(int(file.stat().st_mtime)),
                artifact_repository="local",
                hf_revision="",
            )
        ],
    )
    table(s / "suites/batch_001.csv", [dict(clip_id=clip, uuid=row["uuid"], event_t0_us="AUTO")])
    cmd = wizard_args(job)
    savej(s / "wizard-args.json", cmd)
    with (s / "wizard.log").open("xb") as log:
        subprocess.run(
            cmd,
            check=True,
            cwd=repo,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=dict(os.environ, HF_HOME=str(hf), **OFFLINE),
        )
    configs = verify_config(repo, job, row, file)
    hooks = overlay(repo, job / "overlay")
    path = compose(repo, hf, job, file, gpu, task["requested_seed"], hooks)
    protocol = task["identity"]["protocol"]
    check = dict(
        source_revision=LOCK["native_commit"],
        asset_sha256=asset["sha256"],
        requested_seed=task["requested_seed"],
        replicate_id=task["identity"]["replicate_id"],
        split=row["split"],
        alias=clip,
        expected=times["expected"],
        common=protocol,
        clip=clip,
        cache=str(file),
        images=COMMON["images"],
        project="a_" + uuid.uuid4().hex[:16],
        configs=configs,
        compose_sha256=digest(path),
        patch_sha256=COMMON["hooks"],
        capture_sha256=COMMON["capture"],
        overlays=hooks,
        device=gpu,
        model_cache=str(hf / "hub"),
    )
    savej(s / "verified.json", check)
    savej(job / "plan" / (clip + "-timing.json"), times)
    savej(
        job / "plan/frozen.json",
        dict(
            common=COMMON,
            fingerprint=protocol,
            scenes={
                clip: dict(sha=asset["sha256"], entry={"clip_id": clip}, seed=task["requested_seed"])
            },
        ),
    )
    return check


def gpu_counts(project, uuid):
    raw = output(
        "nvidia-smi",
        "--id=" + uuid,
        "--query-compute-apps=pid,used_memory",
        "--format=csv,noheader,nounits",
    )
    active = output(
        "docker",
        "ps",
        "--no-trunc",
        "--filter",
        "label=com.docker.compose.project=" + project,
        "--format",
        "{{.ID}}",
    ).split()
    own = foreign = unresolved = 0
    for pid, size in csv.reader(raw.splitlines()):
        try:
            group = Path("/proc", str(int(pid)), "cgroup").read_text()
            if any(cid in group for cid in active):
                own += 1
            elif "docker" in group and not active:
                unresolved += 1
            else:
                foreign += int(size)
        except (OSError, ValueError):
            unresolved += 1
    return own, foreign, unresolved


def execute(job, verified, guard):
    path = job / "setup/compose-a.yaml"
    project = verified["project"]
    gpu = verified["device"]
    dc = ["docker", "compose", "-p", project, "-f", str(path)]
    subprocess.run(dc + ["config", "-q"], check=True)
    require(
        digest(path) == verified["compose_sha256"] and not output(*dc, "ps", "-a", "-q"),
        "Modified or non-empty project",
    )
    check_images()
    info = device(gpu)
    guard()
    begin = time.perf_counter_ns()
    with (
        (job / "gpu.csv").open("x") as stats,
        (job / "occupancy.csv").open("x") as audit,
        (job / "launch.log").open("xb") as log,
    ):
        writer = csv.writer(audit)
        writer.writerow(["time", "stage", "own_processes", "external_mib", "unresolved"])
        observer = subprocess.Popen(
            [
                "nvidia-smi",
                "--id=" + gpu,
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-l",
                "1",
            ],
            stdout=stats,
        )
        try:
            proc = subprocess.Popen(
                dc + ["up", "--no-build", "--pull", "never", "--exit-code-from", "runtime-0"],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                while proc.poll() is None:
                    guard()
                    writer.writerow(
                        [time.strftime("%Y-%m-%d %H:%M:%S"), project, *gpu_counts(project, gpu)]
                    )
                    audit.flush()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=60)
            elapsed = (time.perf_counter_ns() - begin) / 1e9
            if proc.returncode and (job / "live/no_output.json").exists():
                guard()
                container_evidence(job, dc, verified, elapsed, info, proc.returncode)
            require(
                proc.returncode == 0 and observer.poll() is None,
                "Native execution or GPU sampler failed",
            )
            observer.terminate()
            observer.wait(timeout=10)
            guard()
            evidence(job, dc, verified, elapsed, info)
        finally:
            if observer.poll() is None:
                observer.terminate()
                observer.wait(timeout=10)
            subprocess.run(
                dc + ["down", "--timeout", "20"], check=True, stdout=log, stderr=subprocess.STDOUT
            )


def container_evidence(job, dc, verified, elapsed, gpu, exit_code):
    a = SimpleNamespace(native=job / "native", trace=job / "trace", asset=Path(verified["cache"]))
    devices = {}
    images = {}
    mounts = {}
    for name, image_id in verified["images"].items():
        cid = one(output(*dc, "ps", "-a", "-q", name).split(), "project container")
        images[name] = output("docker", "inspect", "-f", "{{.Image}}", cid)
        actual = json.loads(output("docker", "inspect", "-f", "{{json .Mounts}}", cid))
        req = (
            json.loads(output("docker", "inspect", "-f", "{{json .HostConfig.DeviceRequests}}", cid))
            or []
        )
        devices[name] = [d["DeviceIDs"] for d in req]
        expected = (
            [[gpu["uuid"]]] if name in ("driver-0", "renderer-0", "physics-0", "prometheus-0") else []
        )
        require(devices[name] == expected, "Container bound to incorrect GPU")
        mounts[name] = {m["Destination"]: [m["Source"], m["RW"]] for m in actual if m["Type"] == "bind"}
        require(images[name] == image_id, "Image changed after prepare")
    savej(
        job / "setup/containers.json",
        dict(images=images, mounts=mounts, devices=devices, compose_wall_s=elapsed, exit_code=exit_code),
    )

    for service in ("runtime-0", "driver-0"):
        m = mounts[service]
        require(
            m["/opt/a-pilot/a_pilot"] == [str(ROOT / "a_pilot"), False]
            and m["/mnt/a-trace"] == [str(a.trace), True],
            "Missing capture mounts",
        )
        for path in verified["overlays"]:
            if Path(path).parts[1] == service.split("-")[0]:
                require(
                    m["/repo/" + path] == [str(a.native.parent / "overlay" / path), False],
                    "Inactive overlay",
                )
                require(
                    digest(a.native.parent / "overlay" / path) == verified["overlays"][path][1],
                    "Instrumentation changed",
                )
    for service in ("runtime-0", "physics-0", "renderer-0"):
        require(
            mounts[service][str(a.asset.parent)] == [str(a.asset.parent), False], "Wrong asset mount"
        )
    require(
        mounts["driver-0"]["/root/.cache/huggingface/hub"] == [verified["model_cache"], False],
        "Different model cache",
    )
    return images


def evidence(job, dc, verified, elapsed, gpu):
    from google.protobuf.json_format import MessageToDict

    a = SimpleNamespace(native=job / "native", trace=job / "trace", asset=Path(verified["cache"]))
    images = container_evidence(job, dc, verified, elapsed, gpu, 0)
    files = native.layout(a.native)
    require(len(readj(files["summary"])["rollouts"]) == 1, "Unexpected rollout count")
    require(
        all(digest(a.native / name) == sha for name, sha in verified["configs"].items()),
        "Config changed",
    )
    model = readj(a.trace / "model-loaded.json")
    require(
        model_protocol(model) == model_protocol(COMMON["model"])
        and model["device"] == "cuda"
        and model["gpu"] == gpu["name"],
        "Different model or SDK",
    )
    cfg = load(a.native / "generated-user-config-0.yaml")
    driver = load(files["driver"])
    meta = next(native.messages(files["asl"])).rollout_metadata
    session = meta.session_metadata
    clip = session.scene.source.clip
    require(
        clip.clip_id == verified["clip"]
        and clip.usdz_uuid == a.asset.stem
        and session.nre_uuid == a.asset.stem
        and cfg["endpoints"]["trafficsim"]["skip"]
        and meta.version_ids.traffic_version.version_id == "<skip>",
        "Wrong scene or traffic",
    )
    first = next(
        m.driver_session_request
        for m in native.messages(files["asl"])
        if m.WhichOneof("log_entry") == "driver_session_request"
    )
    require(
        not verified["requested_seed"] or int(first.random_seed) == verified["requested_seed"],
        "Session seed mismatch",
    )
    require(
        session.n_sim_steps
        == verified["expected"] + meta.force_gt_duration // session.control_timestep_us,
        "Native time span mismatch",
    )
    ego = one((b for b in meta.actor_definitions.actor_aabb if b.actor_id == "EGO"), "ego AABB")
    sim = cfg["simulation_config"]
    savej(
        a.trace / "evidence.json",
        dict(
            asset_sha256=verified["asset_sha256"],
            model_revision=model["revision"],
            model=model,
            image_id=images["driver-0"],
            container_images=images,
            driver_config=driver,
            traffic_mode="recorded replay",
            active_source=verified["source_revision"],
            log_clip_id=clip.clip_id,
            seed_policy=dict(
                random_seed=int(first.random_seed),
                inference="session seed + zero-based count",
                reseed_per_call=driver["model"]["force_determinism"],
            ),
            control_model=load(files["controller"]),
            driver_instrumentation=verified["patch_sha256"],
            compose_wall_s=elapsed,
            setup=verified,
            asl_sha256=digest(files["asl"]),
            versions=MessageToDict(meta.version_ids, preserving_proto_field_name=True),
            gpu=gpu,
            cpu=next(
                (
                    x.split(":", 1)[1].strip()
                    for x in Path("/proc/cpuinfo").read_text().splitlines()
                    if x.startswith("model name")
                ),
                None,
            ),
            machine=platform.machine(),
            sensor_config=sim["cameras"],
            ego_aabb=MessageToDict(ego.aabb),
            rig_to_box=MessageToDict(meta.transform_ego_coords_rig_to_aabb),
            asset_version=session.nre_version,
            clock=dict(
                domain="simulation us; perf_counter_ns per process; CUDA current stream",
                start_us=session.start_timestamp_us,
                render_us=session.render_start_timestamp_us,
                dt_us=session.control_timestep_us,
                steps=session.n_sim_steps,
                forced_us=meta.force_gt_duration,
            ),
        ),
    )
