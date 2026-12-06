#!/usr/bin/env python3
"""Download Edge assets and prepare this AlpaSim and ROS 2 checkout."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from uuid import UUID

SCRIPTS = Path(__file__).resolve().parent
WS = SCRIPTS.parent
REPO = WS.parent
BUNDLE_PATH = Path("ros2_ws/models/alpamayo2_edge")
NAV_PATH = Path("src/runtime/edge_nav_data/v5_anonymized")
DEFAULT_SCENE = "clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716"
NAV_REVISION = "0fceec9ebc917a7f910811b677739ddebbabba51"
SDK_UPSTREAM = "https://github.com/NVlabs/alpamayo2-edge.git"
SDK_REVISION = "02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e"
MODEL_ID = "nvidia/Alpamayo2-Edge"
MODEL_REVISION = "f8951d095de3589b3face1dec3f4394c8ecedb38"
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
PYTHON = Path("/usr/bin/python3.12")
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\n"
MOUNT_PATHS = (
    "data/drivers", "data/nre-artifacts", "data/trafficsim-models", "data/ego-textures",
)


def run(*command, cwd, env):
    subprocess.run(command, cwd=cwd, env=env, check=True)


def clip_id(value):
    try:
        result = f"clipgt-{UUID(value.removeprefix('clipgt-'))}"
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a clipgt- UUID") from exc
    return result


def local_path(relative, *, detach_link=False):
    path = REPO / relative
    if not path.parent.resolve().is_relative_to(REPO):
        raise ValueError(f"Expected a path inside this checkout: {path.parent}")
    if detach_link and path.is_symlink() and not path.resolve().is_relative_to(REPO):
        path.unlink()
        print(f"Replaced old local link: {relative}", flush=True)
    if not path.resolve().is_relative_to(REPO):
        raise ValueError(f"Expected a path inside this checkout: {path}")
    return path


def clean_env():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT",
                "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
        env.pop(key, None)
    if active := os.environ.get("VIRTUAL_ENV"):
        old_bin = str(Path(active) / "bin")
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p != old_bin)
    hf_home = local_path(".local/huggingface")
    hf_home.mkdir(parents=True, exist_ok=True)
    env.update(HF_HOME=str(hf_home), HF_HUB_CACHE=str(hf_home / "hub"),
               HF_XET_CACHE=str(hf_home / "xet"), HF_ASSETS_CACHE=str(hf_home / "assets"),
               UV_CACHE_DIR=str(local_path(".local/uv")),
               UV_PROJECT_ENVIRONMENT=str(local_path(".venv")))
    return env


def open_route(path):
    with path.open("rb") as stream:
        header = stream.read(len(LFS_POINTER))
        if header == LFS_POINTER:
            raise ValueError(f"Found a Git LFS pointer instead of usable navigation: {path}")
        stream.seek(0)
        return json.load(stream)


def prepare_nav(scene):
    bare = scene.removeprefix("clipgt-")
    filename = f"route_indices_{bare[:2]}.json"
    target = local_path(NAV_PATH)
    target.mkdir(parents=True, exist_ok=True)
    for path in target.rglob("route_indices*.json"):
        if re.fullmatch(r"route_indices_[0-9a-f]{2}\.json", path.name) and path.name != filename:
            continue
        if path.resolve().is_relative_to(REPO) and bare in open_route(path):
            print(f"V5 navigation already available: {scene}", flush=True)
            return

    print(f"Downloading NVIDIA V5 navigation shard for {scene}", flush=True)
    url = (f"https://media.githubusercontent.com/media/NVlabs/alpasim/{NAV_REVISION}/"
           f"data/nav/v5_anonymized/{filename}")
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
    print(f"V5 navigation ready: {dest.relative_to(REPO)}", flush=True)


def prepare_model(env, *, login=False):
    checkpoint = local_path(BUNDLE_PATH / "checkpoint", detach_link=True)
    checkpoint.mkdir(parents=True, exist_ok=True)
    for entry in checkpoint.iterdir():
        if entry.is_symlink():
            raise ValueError(f"Expected real model files inside the checkout: {entry}")
    wizard = ("uv", "run", "--no-sync", "--project", str(REPO / "src/wizard"))
    if login:
        run(*wizard, "hf", "auth", "login", cwd=REPO, env=env)
    print(f"Preparing official Edge checkpoint at {checkpoint.relative_to(REPO)}", flush=True)
    download = (
        "import sys; from huggingface_hub import snapshot_download; "
        "snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])"
    )
    run(*wizard, "python", "-c", download, MODEL_ID, MODEL_REVISION, str(checkpoint), cwd=REPO, env=env)
    with (checkpoint / "config.json").open() as stream:
        if json.load(stream).get("model_type") != "alpamayo2_edge":
            raise ValueError(f"Expected an Alpamayo2 Edge model at {checkpoint}")
    index = checkpoint / "model.safetensors.index.json"
    names = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not names or any(Path(name).name != name for name in names):
        raise ValueError(f"Invalid model weight index: {index}")
    for name in names | {"processor_config.json", "tokenizer_config.json"}:
        path = checkpoint / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing model file: {path}")
    if not (checkpoint / "tokenizer.json").is_file():
        raise ValueError(f"Missing tokenizer in {checkpoint}")


def prepare_sdk(env):
    # The older setup sometimes put a link to another checkout in this slot.
    local_path(BUNDLE_PATH / "runtime", detach_link=True)
    slot = local_path(BUNDLE_PATH / ".venv", detach_link=True)
    sdk = local_path(".local/edge-sdk")
    if not (sdk / "uv.lock").is_file():
        print("Downloading the official standalone Edge SDK.", flush=True)
        with TemporaryDirectory(dir=sdk.parent) as pending:
            stage = Path(pending) / "sdk"
            stage.mkdir()
            run("git", "init", "-q", cwd=stage, env=env)
            run("git", "fetch", "--depth=1", SDK_UPSTREAM, SDK_REVISION, cwd=stage, env=env)
            run("git", "checkout", "--quiet", "--detach", "FETCH_HEAD", cwd=stage, env=env)
            if not (stage / "uv.lock").is_file():
                raise ValueError("The official SDK has no uv.lock at the requested revision.")
            shutil.rmtree(stage / ".git")
            stage.replace(sdk)
    print(f"Building the Edge worker environment at {slot.relative_to(REPO)}", flush=True)
    run("uv", "sync", "--no-config", "--locked", "--no-dev", "--no-editable", "--link-mode", "copy",
        "--python", str(PYTHON), "--project", str(sdk), cwd=sdk,
        env=dict(env, UV_PROJECT_ENVIRONMENT=str(slot)))
    probe = (
        "from pathlib import Path; import sys, alpamayo2_edge; "
        "from alpamayo2_edge.checkpoint import load_model; "
        "from alpamayo2_edge.sample import CAMERA_PIXEL_BOUNDS, validate_sample; "
        "from alpamayo2_edge.helper import prepare_model_inputs, to_device; "
        "from alpamayo2_edge.inference import predict, validate_predictions; "
        "assert Path(alpamayo2_edge.__file__).resolve().is_relative_to(Path(sys.argv[1])); "
        "print('LOCAL_EDGE_SDK_OK')"
    )
    run(str(slot / "bin/python"), "-I", "-c", probe, str(slot), cwd=REPO, env=env)


def sync_alpasim(env):
    print("Building the AlpaSim environment in this checkout.", flush=True)
    lock_mode = ("--locked",) if (REPO / "uv.lock").is_file() else ()
    run("uv", "sync", *lock_mode, "--python", str(PYTHON), "--extra", "wizard",
        "--extra", "driver", "--extra", "grpc", "--extra", "runtime", cwd=REPO, env=env)


def build_ros(env, scene):
    run("uv", "run", "--no-sync", "--project", str(REPO / "src/grpc"), "compile-protos",
        cwd=REPO / "src/grpc", env=env)
    bash = """
set -eo pipefail
root=$1
setup=$2
scene=$3
source "$setup"
colcon build --base-paths src
source install/setup.bash
export PYTHONPATH="$root/src/grpc:$root/src/runtime:$root/src/utils${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync --project "$root/src/driver" python "$PWD/scripts/verify_edge_host.py" "$root" "$PWD" "$scene"
"""
    run("bash", "-c", bash, "alpasim-ros2-build", str(REPO), str(ROS_SETUP), scene, cwd=WS, env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=clip_id, default=DEFAULT_SCENE)
    parser.add_argument("--build", action="store_true", help="Also build gRPC and ROS 2, then verify the installation")
    parser.add_argument("--login", action="store_true", help="Sign in to Hugging Face using this checkout's cache")
    args = parser.parse_args()
    if not (REPO / "src/wizard/pyproject.toml").is_file() or not (REPO / BUNDLE_PATH / "edge_worker.py").is_file():
        raise ValueError("Run this script in an Alpasim_ROS2_Bridge checkout with the Edge planner.")
    if not PYTHON.is_file() or (args.build and not ROS_SETUP.is_file()):
        raise ValueError("This setup expects system Python 3.12 and, with --build, ROS 2 Jazzy.")
    for directory in MOUNT_PATHS:
        local_path(directory, detach_link=True).mkdir(parents=True, exist_ok=True)
    env = clean_env()
    sync_alpasim(env)
    prepare_model(env, login=args.login)
    prepare_nav(args.scene)
    prepare_sdk(env)
    if args.build:
        build_ros(env, args.scene)
        print("READY: launch ros2_ws/scripts/edge_ros.", flush=True)
    else:
        print("Local Edge assets are ready. Add --build to compile the ROS workspace.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Host setup stopped: {exc}")
