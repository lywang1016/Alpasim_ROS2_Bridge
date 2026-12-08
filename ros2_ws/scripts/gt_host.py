# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation

"""Launch ground-truth trajectory replay from the unified checkout."""

import json
import os
import subprocess
import sys
from tempfile import mkdtemp

import edge_host as host


def launch(argv):
    if not argv or argv[0] not in {"rviz", "planner", "driver", "sim"}:
        print(
            "Usage: gt_ros {rviz|planner|driver|sim [steps] [scene_id] [overrides...]}"
        )
        return 0 if argv and argv[0] in {"help", "--help", "-h"} else 2
    mode, *args = argv
    if mode == "rviz":
        return host.launch(["rviz", *args])
    env = host.host_environment()
    if mode in {"planner", "driver"}:
        env = host.sim_environment(host.ros_environment(env, overlay=True))
        if mode == "planner":
            planner = host.inside_checkout(
                host.EDGE_PACKAGE / "ground_truth_replay_planner.py"
            )
            cmd = [str(host.SYSTEM_PYTHON), "-s", "-u", str(planner), *args]
            if "--ros-args" not in args:
                cmd.extend(("--ros-args", "-p", "use_sim_time:=true"))
        else:
            config = host.inside_checkout(host.ROOT / "src/driver/configs")
            output = host.inside_checkout(host.ROOT / "runs/gt-driver")
            cmd = [
                host.python_in(host.SIM_ENV),
                "-s",
                "-u",
                "-m",
                "alpasim_driver.main",
                f"--config-path={config}",
                "--config-name=external_trajectory",
                f"output_dir={output}",
                "port=6789",
                *args,
            ]
    else:
        steps = int(args[0]) if args else 200
        if steps <= 0:
            raise ValueError("Simulation steps must be positive")
        scene = host.scene_id(args[1]) if len(args) >= 2 else host.DEFAULT_SCENE
        run_root = host.inside_checkout(host.ROOT / "runs")
        run_root.mkdir(exist_ok=True)
        run_dir = mkdtemp(prefix="gt-ros-", dir=run_root)
        print(f"GT replay scene={scene} steps={steps} wizard_dir={run_dir}", flush=True)
        cmd = [
            host.python_in(host.SIM_ENV),
            "-m",
            "alpasim_wizard",
            "deploy=local",
            "topology=1gpu",
            "driver=manual",
            "driver_source=external_static",
            "+exp/presets=gt_replay",
            "+ros2_sensors=surround_6cam",
            f"scenes.scene_ids=[{json.dumps(scene)}]",
            f"runtime.simulation_config.n_sim_steps={steps}",
            f"wizard.log_dir={run_dir}",
            f"hydra.run.dir={run_dir}/hydra",
            "eval.enabled=false",
            *args[2:],
        ]
        env = host.sim_environment(env)
    os.chdir(host.ROOT)
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    try:
        sys.exit(launch(sys.argv[1:]))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"GT replay launch stopped: {exc}")
