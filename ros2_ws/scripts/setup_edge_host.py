#!/usr/bin/env python3
"""Prepare local assets and build the Edge ROS 2 workspace in a fresh checkout."""
import argparse
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

SCRIPTS = Path(__file__).resolve().parent
WS = SCRIPTS.parent
REPO = WS.parent
BUNDLE = WS / "models/alpamayo2_edge"
NAV_PATH = Path("src/runtime/edge_nav_data/v5_anonymized")
OFFICIAL = "https://github.com/NVlabs/alpasim.git"
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
PYTHON = Path("/usr/bin/python3.12")
HF_EDGE = "models--nvidia--Alpamayo2-Edge"


def find_existing(*paths):
    return next((p for p in paths if p is not None and p.is_dir()), None)


def attach(path, source):
    if path.is_symlink():
        if path.resolve() == source.resolve():
            return
        raise ValueError(f"Existing link at {path}; review its target before changing it.")
    if path.exists():
        if path.samefile(source):
            return
        raise ValueError(f"Existing directory at {path}; use it as the source or move it to preserve it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(source.resolve(), target_is_directory=True)
    print(f"Using {path.relative_to(REPO)} from {source.resolve()}", flush=True)


def prepare_sim(src):
    for directory in ("data/drivers", "data/nre-artifacts", "data/trafficsim-models", "data/ego-textures"):
        path = REPO / directory
        old = src / directory if src else None
        if not path.exists() and old and old.is_dir():
            attach(path, old)
        else:
            path.mkdir(parents=True, exist_ok=True)


def prepare_nav(source):
    target = REPO / NAV_PATH
    if not source:
        raise ValueError("Provide --v5-nav /path/to/data/nav/v5_anonymized.")
    for p in (target, *target.parents):
        if p == REPO:
            break
        if p.is_symlink():
            raise ValueError(f"Use a real directory for container-visible navigation data: {p}")
    count, pointers = 0, 0
    for f in sorted(source.rglob("route_indices*.json")):
        with f.open("rb") as stream:
            header = stream.read(150).lstrip()
        if header.startswith(b"version https://git-lfs.github.com/"):
            pointers += 1
            continue
        if not header.startswith(b"{"):
            raise ValueError(f"Expected a V5 route JSON at {f}.")
        dest = target / f.relative_to(source)
        if dest.resolve() != target.resolve() / f.relative_to(source):
            raise ValueError(f"Use a real navigation file at {dest}.")
        if not dest.is_file() or not filecmp.cmp(f, dest, shallow=False):
            dest.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dest.parent) as temp:
                pending = Path(temp) / f.name
                shutil.copyfile(f, pending)
                pending.replace(dest)
        count += 1
    if count == 0:
        raise ValueError(f"No hydrated V5 indices in {source}. Run git lfs pull in the official checkout.")
    print(f"V5 JSON files ready: {count}. LFS pointers skipped: {pointers}.", flush=True)


def check_checkpoint(path):
    if not (path / "config.json").is_file() or not (list(path.glob("*.safetensors")) or
                                                    (path / "pytorch_model.bin").is_file()):
        raise ValueError(f"Expected an Alpamayo2 Edge checkpoint under {path}.")
    for index in path.glob("*.index.json"):
        weights = json.loads(index.read_text()).get("weight_map", {})
        missing = [name for name in set(weights.values()) if not (path / name).is_file()]
        if missing:
            raise ValueError(f"Missing checkpoint shards under {path}: {missing}")


def clean_env():
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT",
                "AMENT_PREFIX_PATH", "COLCON_PREFIX_PATH", "CMAKE_PREFIX_PATH"):
        env.pop(key, None)
    if os.environ.get("VIRTUAL_ENV"):
        old_bin = str(Path(os.environ["VIRTUAL_ENV"]) / "bin")
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p != old_bin)
    return env


def cached_checkpoint(hf_home):
    cache = hf_home / "hub" / HF_EDGE
    main = cache / "refs/main"
    if main.is_file():
        revision = main.read_text().strip()
        if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
            raise ValueError(f"Unexpected Hugging Face revision in {main}.")
        checkpoint = cache / "snapshots" / revision
        check_checkpoint(checkpoint)
        return checkpoint
    snapshots = [p for p in (cache / "snapshots").glob("*") if (p / "config.json").is_file()]
    if len(snapshots) == 1:
        check_checkpoint(snapshots[0])
        return snapshots[0]
    raise ValueError(f"No unambiguous Edge checkpoint in {cache}. Run official Edge first, or pass --edge-checkpoint.")


def has_sdk(venv, env):
    python = venv / "bin/python"
    if not python.is_file():
        return False
    script = ("from alpamayo2_edge.checkpoint import load_model;"
              "from alpamayo2_edge.helper import prepare_model_inputs,to_device;"
              "from alpamayo2_edge.inference import validate_predictions")
    return subprocess.run([str(python), "-I", "-c", script], env=env, capture_output=True).returncode == 0


def prepare_model(official, bundle, checkpoint, hf_home, env):
    selected_checkpoint = checkpoint or (
        bundle / "checkpoint" if bundle else cached_checkpoint(hf_home)
    )
    check_checkpoint(selected_checkpoint)
    attach(BUNDLE / "checkpoint", selected_checkpoint)
    print(f"Edge checkpoint: {selected_checkpoint.resolve()}", flush=True)
    if bundle is not None:
        venv = bundle / ".venv"
        if (venv / "bin/python").is_file():
            attach(BUNDLE / ".venv", venv)
            runtime = bundle / "runtime"
            if runtime.is_dir():
                attach(BUNDLE / "runtime", runtime)
            return
        raise ValueError(f"The Edge bundle has no usable Python at {venv / 'bin/python'}.")
    slot = BUNDLE / ".venv"
    if has_sdk(slot, env):
        return
    if official is None:
        raise ValueError("Provide the official AlpaSim checkout with --official, or an installed --edge-bundle.")
    official_env = official / ".venv"
    if has_sdk(official_env, env):
        attach(slot, official_env)
        return
    if slot.is_symlink():
        raise ValueError(f"The linked Edge environment at {slot} does not provide a usable Edge SDK.")
    print("Preparing a host Edge Python environment from the official driver's lockfile.", flush=True)
    subprocess.run(["uv", "sync", "--locked", "--extra", "driver",
                    "--python", str(PYTHON), "--project", str(official)],
                   env=dict(env, UV_PROJECT_ENVIRONMENT=str(slot)), check=True)
    if not has_sdk(slot, env):
        raise ValueError(f"The Edge SDK cannot be imported from {slot}.")


def hydrate_lfs(paths, env):
    if not paths:
        return
    if subprocess.run(["git", "remote", "get-url", "upstream"], cwd=REPO, env=env,
                      capture_output=True).returncode:
        subprocess.run(["git", "remote", "add", "upstream", OFFICIAL], cwd=REPO, env=env, check=True)
    subprocess.run(["git", "lfs", "pull", "--include=" + ",".join(paths), "upstream"], cwd=REPO,
                   env=env, check=True)


def build(env, scene):
    if not ROS_SETUP.is_file() or not PYTHON.is_file():
        raise ValueError("This workspace build expects ROS 2 Jazzy and /usr/bin/python3.12.")
    print("Building the AlpaSim environment and protobuf bindings in the new checkout.", flush=True)
    subprocess.run(["uv", "sync", "--locked", "--python", str(PYTHON), "--extra", "wizard",
                    "--extra", "driver", "--extra", "grpc", "--extra", "runtime"],
                   cwd=REPO, env=env, check=True)
    subprocess.run(["uv", "run", "--no-sync", "--project", str(REPO / "src/grpc"), "compile-protos"],
                   cwd=REPO / "src/grpc", env=env, check=True)
    ros = """
set -eo pipefail
setup=$1
root=$2
verify_script=$3
scene=$4
source "$setup"
colcon build --base-paths src
source install/setup.bash
export PYTHONPATH="$root/src/grpc:$root/src/runtime:$root/src/utils${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync --project "$root/src/driver" python "$verify_script" "$root" "$PWD" "$scene"
"""
    subprocess.run(["bash", "-c", ros, "alpasim-ros2-build", str(ROS_SETUP), str(REPO),
                    str(SCRIPTS / "verify_edge_host.py"), scene], cwd=WS, env=env, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--official", type=Path, help="Official AlpaSim checkout that ran Edge")
    p.add_argument("--hf-home", type=Path, help="The same Hugging Face home mounted by the official run")
    p.add_argument("--alpasim-assets", type=Path, help="Old local AlpaSim checkout with caches and copied V5 indices")
    p.add_argument("--edge-bundle", type=Path, help="Existing local Edge directory containing checkpoint, runtime and .venv")
    p.add_argument("--edge-checkpoint", type=Path, help="Path to an existing Edge model-weight snapshot")
    p.add_argument("--v5-nav", type=Path, help="Hydrated public V5 directory, e.g. data/nav/v5_anonymized in the official checkout")
    p.add_argument("--lfs-include", action="append", default=[], help="Optional upstream LFS path or glob to hydrate")
    p.add_argument("--scene", default="clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716")
    p.add_argument("--build", action="store_true", help="Rebuild the AlpaSim environment, gRPC and ROS 2, then run native checks")
    a = p.parse_args()
    paths = []
    for k in ("official", "alpasim_assets", "edge_bundle", "edge_checkpoint", "v5_nav"):
        value = getattr(a, k)
        if value is not None:
            value = value.expanduser().resolve()
            if not value.is_dir():
                raise ValueError(f"Directory missing for --{k.replace('_', '-')}: {value}")
        paths.append(value)
    official, old_sim, bundle, checkpoint, nav = paths
    official = official or find_existing(REPO.parent / "alpasim_official_edge")
    old_sim = old_sim or (official if a.official else find_existing(REPO.parent / "alpasim", official))
    if not (REPO / "src/wizard/pyproject.toml").is_file() or not (BUNDLE / "edge_worker.py").is_file():
        raise ValueError(f"Expected the migrated AlpaSim checkout at {REPO}.")
    if not (bundle or checkpoint or a.official or a.hf_home):
        bundle = find_existing(REPO.parent / "alpasim_ros2_ws/models/alpamayo2_edge")
    official_nav = official / "data/nav/v5_anonymized" if official else None
    nav = nav or (official_nav if a.official else find_existing(
        REPO / NAV_PATH, old_sim / NAV_PATH if old_sim else None, official_nav
    ))
    hf_home = (a.hf_home or Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface")))).expanduser().resolve()
    if a.build and (not ROS_SETUP.is_file() or not PYTHON.is_file()):
        raise ValueError("This workspace build expects ROS 2 Jazzy and /usr/bin/python3.12.")
    env = clean_env()
    prepare_model(official, bundle, checkpoint, hf_home, env)
    prepare_nav(nav)
    prepare_sim(old_sim)
    hydrate_lfs(a.lfs_include, env)
    if a.build:
        build(env, a.scene)
        print("READY: launch ros2_ws/scripts/edge_ros.", flush=True)
    else:
        print("Local assets are ready. Run again with --build to build and verify the checkout.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Host setup stopped: {exc}")
