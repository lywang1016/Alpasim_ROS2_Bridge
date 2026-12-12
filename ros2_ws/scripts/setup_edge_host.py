#!/usr/bin/env python3
"""Download Edge assets and prepare this AlpaSim and ROS 2 checkout."""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from edge_host import (
    CHECKPOINT_STATE,
    DEFAULT_SCENE,
    EDGE_ENV,
    EDGE_PACKAGE,
    MODEL,
    MODEL_REV,
    ROOT,
    ROS_SETUP,
    SIM_ENV,
    SYSTEM_PYTHON,
    WS,
    cached_checkpoint,
    check_links,
    checkpoint_files,
    host_environment,
    in_old_checkout,
    inside_checkout,
    python_in,
    ros_environment,
    scene_id,
    sim_environment,
)

NAV_PATH = Path("src/runtime/edge_nav_data/v5_anonymized")
NAV_REVISION = "0fceec9ebc917a7f910811b677739ddebbabba51"
SDK_UPSTREAM = "https://github.com/NVlabs/alpamayo2-edge.git"
SDK_REVISION = "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\n"
MOUNT_PATHS = (
    "data/drivers",
    "data/nre-artifacts",
    "data/trafficsim-models",
    "data/ego-textures",
)


def run(*command, cwd, env):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def clip_id(value):
    try:
        return scene_id(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a clipgt- UUID") from exc


def open_route(path):
    with path.open("rb") as stream:
        header = stream.read(len(LFS_POINTER))
        if header == LFS_POINTER:
            raise ValueError(
                f"Found a Git LFS pointer instead of usable navigation: {path}"
            )
        stream.seek(0)
        return json.load(stream)


def prepare_nav(scene):
    bare = scene.removeprefix("clipgt-")
    filename = f"route_indices_{bare[:2]}.json"
    target = inside_checkout(ROOT / NAV_PATH)
    target.mkdir(parents=True, exist_ok=True)
    for path in target.rglob("route_indices*.json"):
        if (
            re.fullmatch(r"route_indices_[0-9a-f]{2}\.json", path.name)
            and path.name != filename
        ):
            continue
        if path.resolve().is_relative_to(ROOT) and bare in open_route(path):
            print(f"V5 navigation already available: {scene}", flush=True)
            return

    print(f"Downloading NVIDIA V5 navigation shard for {scene}", flush=True)
    url = (
        f"https://media.githubusercontent.com/media/NVlabs/alpasim/{NAV_REVISION}/"
        f"data/nav/v5_anonymized/{filename}"
    )
    with urlopen(url, timeout=45) as response:
        routes = json.load(response)
    if bare not in routes:
        raise ValueError(f"The published V5 data has no recorded route for {scene}.")
    dest = target / filename
    if dest.is_symlink():
        raise ValueError(f"Expected a real navigation file at {dest}")
    if dest.is_file():
        routes = open_route(dest) | routes
    with TemporaryDirectory(dir=target) as pending:
        path = Path(pending) / filename
        path.write_text(json.dumps(routes, separators=(",", ":")) + "\n")
        path.replace(dest)
    print(f"V5 navigation ready: {dest.relative_to(ROOT)}", flush=True)


def prepare_model(env, explicit, *, login=False):
    python = python_in(EDGE_ENV)
    if login:
        run(
            python,
            "-I",
            "-c",
            "from huggingface_hub import login; login()",
            cwd=ROOT,
            env=env,
        )
    state = inside_checkout(CHECKPOINT_STATE)
    if explicit:
        checkpoint = checkpoint_files(explicit)
    else:
        saved = Path(state.read_text().strip()) if state.is_file() else None
        checkpoint = None
        if saved and saved.is_absolute():
            try:
                checkpoint = checkpoint_files(saved)
            except (OSError, ValueError, KeyError):
                pass
        checkpoint = checkpoint or cached_checkpoint(Path(env["HF_HUB_CACHE"]))
        if checkpoint is None:
            previous = ROOT / ".local/ros-models/alpamayo2_edge/checkpoint"
            try:
                checkpoint = checkpoint_files(inside_checkout(previous))
            except (OSError, ValueError, KeyError):
                pass
    if checkpoint is None:
        print(
            f"Fetching the official Edge snapshot into {env['HF_HUB_CACHE']}",
            flush=True,
        )
        download = (
            "import sys; from huggingface_hub import snapshot_download; "
            "print(snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2]))"
        )
        saved = subprocess.check_output(
            [python, "-I", "-c", download, MODEL, MODEL_REV],
            cwd=ROOT,
            env=env,
            text=True,
        ).strip()
        checkpoint = checkpoint_files(Path(saved))
    with TemporaryDirectory(dir=state.parent) as pending:
        reference = Path(pending) / state.name
        reference.write_text(f"{checkpoint}\n")
        reference.replace(state)
    print(f"EDGE_CHECKPOINT={checkpoint}", flush=True)


def prepare_sdk(uv, env):
    slot = inside_checkout(EDGE_ENV)
    sdk = inside_checkout(ROOT / ".local/edge-sdk")
    if not (sdk / "uv.lock").is_file():
        print("Downloading the official standalone Edge SDK.", flush=True)
        with TemporaryDirectory(dir=sdk.parent) as pending:
            stage = Path(pending) / "sdk"
            stage.mkdir()
            run("git", "init", "-q", cwd=stage, env=env)
            run(
                "git",
                "fetch",
                "--depth=1",
                SDK_UPSTREAM,
                SDK_REVISION,
                cwd=stage,
                env=env,
            )
            run(
                "git",
                "checkout",
                "--quiet",
                "--detach",
                "FETCH_HEAD",
                cwd=stage,
                env=env,
            )
            if not (stage / "uv.lock").is_file():
                raise ValueError(
                    "The official SDK has no uv.lock at the requested revision."
                )
            shutil.rmtree(stage / ".git")
            stage.replace(sdk)
    check_links(sdk)
    print(
        f"Building the Edge worker environment at {slot.relative_to(ROOT)}", flush=True
    )
    run(
        uv,
        "sync",
        "--no-config",
        "--locked",
        "--no-dev",
        "--no-editable",
        "--python",
        str(SYSTEM_PYTHON),
        "--project",
        str(sdk),
        cwd=sdk,
        env=dict(env, UV_PROJECT_ENVIRONMENT=str(slot)),
    )
    probe = (
        "from pathlib import Path; import sys, alpamayo2_edge; "
        "from alpamayo2_edge.checkpoint import load_model; "
        "from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS, validate_sample; "
        "from alpamayo2_edge.helper import prepare_model_inputs, to_device; "
        "from alpamayo2_edge.inference import predict, validate_predictions; "
        "assert Path(alpamayo2_edge.__file__).resolve().is_relative_to(Path(sys.argv[1])); "
        "print('LOCAL_EDGE_SDK_OK')"
    )
    run(python_in(slot), "-I", "-c", probe, str(slot), cwd=ROOT, env=env)


def sync_alpasim(uv, env):
    print("Building the AlpaSim environment in this checkout.", flush=True)
    lock_mode = ("--locked",) if inside_checkout(ROOT / "uv.lock").is_file() else ()
    run(
        uv,
        "sync",
        *lock_mode,
        "--python",
        str(SYSTEM_PYTHON),
        "--project",
        str(ROOT),
        "--extra",
        "wizard",
        "--extra",
        "driver",
        "--extra",
        "grpc",
        "--extra",
        "runtime",
        cwd=ROOT,
        env=dict(env, UV_PROJECT_ENVIRONMENT=str(inside_checkout(SIM_ENV))),
    )


def compile_grpc(env):
    grpc = inside_checkout(ROOT / "src/grpc")
    generator = inside_checkout(grpc / "scripts/compile_protos.py")
    entry = (
        "import runpy,sys; runpy.run_path(sys.argv[1])['compile_protos'](sys.argv[2])"
    )
    run(
        python_in(SIM_ENV),
        "-I",
        "-c",
        entry,
        str(generator),
        str(grpc),
        cwd=grpc,
        env=env,
    )


def build_ros(env, scene):
    build, install, log = (
        inside_checkout(WS / name) for name in ("build", "install", "log")
    )
    for tree in (build, install, log):
        check_links(tree)
    ros = ros_environment(env)
    cmd = "from colcon_core.command import main; raise SystemExit(main())"
    python = str(SYSTEM_PYTHON)
    print(f"Building ROS 2 Jazzy with {python}", flush=True)
    run(
        python,
        "-s",
        "-c",
        cmd,
        "--log-base",
        str(log),
        "build",
        "--base-paths",
        str(WS / "src"),
        "--build-base",
        str(build),
        "--install-base",
        str(install),
        "--cmake-clean-cache",
        "--cmake-args",
        f"-DPython3_EXECUTABLE={python}",
        cwd=WS,
        env=ros,
    )
    verify = inside_checkout(WS / "scripts/verify_edge_host.py")
    run(
        python_in(SIM_ENV),
        str(verify),
        str(ROOT),
        str(WS),
        scene,
        cwd=ROOT,
        env=sim_environment(ros_environment(env, overlay=True)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=clip_id, default=DEFAULT_SCENE)
    parser.add_argument(
        "--build",
        action="store_true",
        help="Also build gRPC and ROS 2, then verify the installation",
    )
    parser.add_argument(
        "--login", action="store_true", help="Sign in to Hugging Face on this host"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Use a previously downloaded official model directory",
    )
    args = parser.parse_args()
    if (
        not (ROOT / "src/wizard/pyproject.toml").is_file()
        or not (EDGE_PACKAGE / "edge_worker.py").is_file()
    ):
        raise ValueError(
            "Run this script in an Alpasim_ROS2_Bridge checkout with the Edge planner."
        )
    if not SYSTEM_PYTHON.is_file() or (args.build and not ROS_SETUP.is_file()):
        raise ValueError(
            "This setup expects system Python 3.12 and, with --build, ROS 2 Jazzy."
        )
    inside_checkout(ROOT / ".local").mkdir(exist_ok=True)
    for path in (ROOT / "src", ROOT / "plugins", WS / "src"):
        check_links(path)
    env = host_environment()
    if args.build:
        try:
            run(
                str(SYSTEM_PYTHON),
                "-s",
                "-c",
                "from catkin_pkg.package import parse_package_string; "
                "import rclpy, colcon_core, colcon_bash, colcon_cmake, colcon_recursive_crawl, colcon_ros",
                cwd=ROOT,
                env=ros_environment(env),
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(
                "Check the system installs of ROS 2 Jazzy and python3-colcon-common-extensions."
            ) from exc
    uv = shutil.which("uv", path=env["PATH"]) or shutil.which("uv")
    if not uv or in_old_checkout(Path(uv)):
        raise ValueError("Install uv on this machine and put it on PATH.")
    for directory in MOUNT_PATHS:
        inside_checkout(ROOT / directory).mkdir(parents=True, exist_ok=True)
    sync_alpasim(uv, env)
    compile_grpc(env)
    prepare_nav(args.scene)
    if args.build:
        build_ros(env, args.scene)
    prepare_sdk(uv, env)
    prepare_model(env, args.checkpoint, login=args.login)
    if args.build:
        print("READY: bash ros2_ws/scripts/ros_sim --help", flush=True)
    else:
        print(
            "Local Edge assets are ready. Add --build to compile the ROS workspace.",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Host setup stopped: {exc}")
