"""Paths, host environments and launch commands for the unified checkout."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import mkdtemp
from uuid import UUID

SCRIPTS = Path(__file__).resolve().parent
WS = SCRIPTS.parent
ROOT = WS.parent
SYSTEM_PYTHON = Path("/usr/bin/python3.12")
ROS_SETUP = Path("/opt/ros/jazzy/setup.bash")
SIM_ENV = ROOT / ".local/alpasim-venv"
EDGE_ENV = ROOT / ".local/edge-venv"
EDGE_PACKAGE = WS / "src/alpasim_planning/alpasim_planning"
CHECKPOINT_STATE = ROOT / ".local/edge-checkpoint.txt"
MODEL = "nvidia/Alpamayo2-Edge"
MODEL_REV = "f8951d095de3589b3face1dec3f4394c8ecedb38"
DEFAULT_SCENE = "clipgt-0b54c8d4-8119-431e-9ae8-5c70f5e64716"


def inside_checkout(path):
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Expected a path within the unified checkout: {path}")
    return path


def check_links(tree):
    inside_checkout(tree)
    for directory, folders, files in os.walk(tree, followlinks=False):
        for name in folders + files:
            path = Path(directory) / name
            if path.is_symlink():
                inside_checkout(path)


def in_old_checkout(path):
    candidates = (Path(os.path.abspath(path)), path.resolve())
    return any(
        candidate.is_relative_to(parent / name) and not candidate.is_relative_to(ROOT)
        for candidate in candidates
        for parent in (Path.home().resolve(), ROOT.parent)
        for name in ("alpasim", "alpasim_official_edge", "alpasim_ros2_ws")
    )


def cache_path(key, default):
    value = os.environ.get(key)
    path = Path(value).expanduser() if value else default
    if in_old_checkout(path):
        path = default
    if in_old_checkout(path):
        raise ValueError(
            f"Choose a Hugging Face cache outside the old checkouts ({key})."
        )
    return path.resolve()


def host_environment():
    inherited = (
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "TERM",
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "XAUTHORITY",
        "XDG_RUNTIME_DIR",
        "DBUS_SESSION_BUS_ADDRESS",
        "ROS_DOMAIN_ID",
        "ROS_LOCALHOST_ONLY",
        "RMW_IMPLEMENTATION",
        "NVIDIA_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_CONFIG",
        "SSH_AUTH_SOCK",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "HF_TOKEN",
        "HF_HUB_OFFLINE",
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if key in inherited or key.startswith("LC_")
    }
    home = Path.home()
    cache = cache_path("XDG_CACHE_HOME", home / ".cache")
    hf_home = cache_path("HF_HOME", cache / "huggingface")
    hub = cache_path(
        "HF_HUB_CACHE", cache_path("HUGGINGFACE_HUB_CACHE", hf_home / "hub")
    )
    env.update(
        PATH=os.pathsep.join(
            map(
                str,
                (
                    Path("/usr/bin"),
                    Path("/bin"),
                    Path("/usr/local/bin"),
                    home / ".local/bin",
                    home / ".cargo/bin",
                    Path("/usr/local/sbin"),
                    Path("/usr/sbin"),
                ),
            )
        ),
        PYTHONNOUSERSITE="1",
        HF_HOME=str(hf_home),
        HF_HUB_CACHE=str(hub),
        UV_CACHE_DIR=str(inside_checkout(ROOT / ".local/uv")),
        COLCON_HOME=str(inside_checkout(ROOT / ".local/colcon")),
        COLCON_PYTHON_EXECUTABLE=str(SYSTEM_PYTHON),
    )
    return env


def ros_environment(env, *, overlay=False):
    scripts = [ROS_SETUP]
    if overlay:
        scripts.append(inside_checkout(WS / "install/local_setup.bash"))
    for script in scripts:
        if not script.is_file():
            raise FileNotFoundError(
                f"Missing ROS setup {script}. Install Jazzy or run setup_edge_host.py --build."
            )
    layered = subprocess.check_output(
        [
            "/bin/bash",
            "--noprofile",
            "--norc",
            "-ec",
            'for setup in "$@"; do source "$setup" >&2; done; exec /usr/bin/env -0',
            "edge-ros",
            *map(str, scripts),
        ],
        cwd=ROOT,
        env=env,
    )
    return dict(
        os.fsdecode(item).split("=", 1) for item in layered.split(b"\0") if item
    )


def python_in(environment):
    path = inside_checkout(environment) / "bin/python"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run setup_edge_host.py --build first."
        )
    return str(path)


def sim_environment(env):
    sources = (ROOT / "src/grpc", ROOT / "src/runtime", ROOT / "src/utils")
    paths = [str(inside_checkout(path)) for path in sources]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    return dict(env, PYTHONPATH=os.pathsep.join(paths))


def checkpoint_files(path):
    path = path.expanduser()
    if in_old_checkout(path):
        raise ValueError(
            "Select a Hugging Face snapshot outside the old AlpaSim checkouts."
        )
    path = path.resolve()
    config_path = path / "config.json"
    index = path / "model.safetensors.index.json"
    if in_old_checkout(config_path) or in_old_checkout(index):
        raise ValueError(f"Redirected Edge metadata at {path}")
    config = json.loads(config_path.read_text())
    if config.get("model_type") != "alpamayo2_edge":
        raise ValueError(f"Expected an official Alpamayo 2 Edge model at {path}")
    weights = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.is_file()
        else {"model.safetensors"}
    )
    if not weights or any(Path(name).name != name for name in weights):
        raise ValueError(f"Invalid Edge safetensors index {index}")
    for name in weights | {
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
    }:
        file = path / name
        if in_old_checkout(file) or not file.is_file() or file.stat().st_size == 0:
            raise ValueError(f"Missing or redirected Edge file {file}")
    return path


def cached_checkpoint(hub):
    model_dir = hub / "models--nvidia--Alpamayo2-Edge"
    snapshots = model_dir / "snapshots"
    candidates = [snapshots / MODEL_REV]
    main = model_dir / "refs/main"
    if main.is_file() and not in_old_checkout(main):
        revision = main.read_text().strip()
        if re.fullmatch(r"[0-9a-f]{40}", revision):
            candidates.append(snapshots / revision)
    if snapshots.is_dir() and not in_old_checkout(snapshots):
        candidates.extend(
            sorted(
                p for p in snapshots.iterdir() if re.fullmatch(r"[0-9a-f]{40}", p.name)
            )
        )
    for path in dict.fromkeys(candidates):
        try:
            return checkpoint_files(path)
        except (OSError, ValueError, KeyError):
            continue
    return None


def checkpoint_for_launch():
    state = inside_checkout(CHECKPOINT_STATE)
    if not state.is_file():
        raise FileNotFoundError(
            "Run setup_edge_host.py --build to select the official Edge checkpoint."
        )
    value = state.read_text().strip()
    if not value or not Path(value).is_absolute():
        raise ValueError(f"Invalid checkpoint path in {state}")
    return checkpoint_files(Path(value))


def scene_id(value):
    return f"clipgt-{UUID(value.removeprefix('clipgt-'))}"


def registry():
    driver = inside_checkout(ROOT / "src/driver/src/alpasim_driver")
    sys.path.insert(0, str(driver))
    try:
        import ros_planner_registry

        return ros_planner_registry
    finally:
        sys.path.pop(0)


def launch(argv, *, policy="edge"):
    common = argv[:1] == ["--common"]
    local = inside_checkout(ROOT / ".local")
    if common:
        argv = argv[1:]
        if not argv or argv[0] in {"--help", "help", "-h"}:
            print(
                "Usage: bash ros2_ws/scripts/ros_sim "
                "rviz | planner {edge,gt} [options] | driver | sim [steps [scene]] | "
                "report [directory] [--official ASL] | cleanup [--apply] | check | smoke"
            )
            return 0
        if argv[0] == "cleanup":
            from ros_docker import cleanup

            if argv[1:] not in ([], ["--apply"]):
                raise ValueError(
                    "Usage: bash ros2_ws/scripts/ros_sim cleanup [--apply]"
                )
            try:
                cleanup(ROOT, host_environment(), apply=bool(argv[1:]))
            except subprocess.TimeoutExpired as exc:
                raise ValueError("Docker CLI timed out. Check docker info.") from exc
            return 0
        if argv[0] == "planner":
            if len(argv) < 2 or argv[1] not in ("edge", "gt"):
                raise ValueError("Usage: ros_sim planner edge | ros_sim planner gt")
            policy, argv = argv[1], [argv[0], *argv[2:]]
        elif argv[0] == "sim":
            policy = registry().current(local)
    if policy not in {"edge", "gt"}:
        raise ValueError("Unknown planner")
    allowed = {"rviz", "planner", "driver", "sim", "report", "check"}
    if policy == "edge":
        allowed.add("smoke")
    if not argv or argv[0] not in allowed:
        tool = "ros_sim" if common else policy + "_ros"
        print(f"Usage: {tool} " + "|".join(sorted(allowed)) + " [options]")
        return 0 if argv and argv[0] in {"help", "--help", "-h"} else 2
    mode, *args = argv
    env = host_environment()
    if mode == "check":
        env = sim_environment(ros_environment(env, overlay=True))
        cmd = [
            python_in(SIM_ENV),
            str(inside_checkout(SCRIPTS / "verify_edge_host.py")),
            str(ROOT),
            str(WS),
            scene_id(args[0]) if args else DEFAULT_SCENE,
        ]
    elif mode == "report":
        env = sim_environment(env)
        cmd = [
            python_in(SIM_ENV),
            str(inside_checkout(SCRIPTS / "ros_step_report.py")),
            "auto" if common else policy,
            *args,
        ]
    elif mode == "smoke":
        cmd = [
            python_in(EDGE_ENV),
            "-I",
            "-u",
            str(inside_checkout(EDGE_PACKAGE / "edge_worker.py")),
            "--checkpoint",
            str(checkpoint_for_launch()),
            "--smoke",
            *args,
        ]
    elif mode == "rviz":
        env = ros_environment(env, overlay=True)
        cmd = [
            "ros2",
            "launch",
            "ego_vehicle_description",
            "display_sft_slow.launch.py",
            *args,
        ]
    elif mode in {"planner", "driver"}:
        env = sim_environment(ros_environment(env, overlay=True))
        if mode == "planner" and policy == "gt":
            cmd = [
                python_in(SIM_ENV),
                "-s",
                "-u",
                str(inside_checkout(EDGE_PACKAGE / "gt_step_planner.py")),
                *args,
            ]
            if "--ros-args" not in args:
                cmd.extend(("--ros-args", "-p", "use_sim_time:=true"))
        elif mode == "planner":
            cmd = [
                python_in(SIM_ENV),
                str(
                    inside_checkout(
                        EDGE_PACKAGE / "alpamayo2_edge_trajectory_planner.py"
                    )
                ),
                "--checkpoint",
                str(checkpoint_for_launch()),
                "--worker-python",
                python_in(EDGE_ENV),
                *args,
            ]
            if "--ros-args" not in args:
                cmd.extend(("--ros-args", "-p", "use_sim_time:=true"))
        else:
            if common and any(
                a.split("=")[0] in ("--planner", "--registry") for a in args
            ):
                raise ValueError("The driver reads the active planner automatically.")
            driver = inside_checkout(
                ROOT / "src/driver/src/alpasim_driver/edge_external_driver.py"
            )
            config = inside_checkout(ROOT / "src/driver/configs/edge_external.yaml")
            cmd = [
                python_in(SIM_ENV),
                str(driver),
                "--config",
                str(config),
                "--planner",
                "auto",
                "--registry",
                str(local),
                *args,
            ]
    else:
        if any("send_recording_ground_truth" in arg for arg in args[2:]):
            raise ValueError("The active planner determines GT visibility.")
        steps = int(args[0]) if args else 200
        if steps <= 0:
            raise ValueError("Simulation steps must be positive.")
        scene = scene_id(args[1]) if len(args) >= 2 else DEFAULT_SCENE
        for path in (
            ROOT / "data/nre-artifacts",
            ROOT / "src/runtime/edge_nav_data",
            ROOT / "src/grpc",
        ):
            inside_checkout(path)
        run_root = inside_checkout(ROOT / "runs")
        run_root.mkdir(exist_ok=True)
        run_dir = mkdtemp(prefix=f"{policy}-ros-", dir=run_root)
        print(f"{policy} scene={scene} steps={steps} wizard_dir={run_dir}", flush=True)
        cmd = [
            python_in(SIM_ENV),
            "-m",
            "alpasim_wizard",
            "deploy=local",
            "topology=1gpu",
            "driver=edge_ros_external",
            "driver_source=external_static",
            "controller=nonlinear",
            "+exp/presets=" + ("gt_replay" if policy == "gt" else "edge_ros_slow"),
            "+ros2_sensors=ros_step_6cam",
            f"scenes.scene_ids=[{json.dumps(scene)}]",
            f"runtime.simulation_config.n_sim_steps={steps}",
            f"wizard.log_dir={run_dir}",
            f"hydra.run.dir={run_dir}/hydra",
            "eval.enabled=false",
            *args[2:],
        ]
        from ros_docker import run_wizard

        return run_wizard(cmd, ROOT, sim_environment(env), run_dir)
    os.chdir(ROOT)
    locks = ()
    if mode == "planner" and not set(args).intersection({"--help", "-h"}):
        locks = registry().register(local, policy)
    try:
        os.execvpe(cmd[0], cmd, env)
    finally:
        for fd in locks:
            os.close(fd)


if __name__ == "__main__":
    try:
        sys.exit(launch(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"ROS launch stopped: {exc}")
