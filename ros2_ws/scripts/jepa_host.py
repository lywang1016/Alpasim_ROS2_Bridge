# SPDX-License-Identifier: Apache-2.0
"""Use the same isolated host environment as ros_sim."""
import os
import sys
from pathlib import Path

import edge_host as h


def launch(argv):
    if not argv or argv[0] in {"help", "-h", "--help"}:
        print("bash ros2_ws/scripts/jepa check")
        print(
            "bash ros2_ws/scripts/jepa collect RAW [START END] [--dry-run] [--require-static]"
        )
        print("bash ros2_ws/scripts/jepa audit RAW [--bev-only]")
        print(
            "bash ros2_ws/scripts/jepa bev RAW OUTPUT [--history 10 --future 64] [--bev-only]"
        )
        return
    mode, *args = argv
    if mode == "check" and not args:
        mode, args = "collect", ["--check-host"]
    if mode not in {"audit", "collect", "bev"}:
        sys.exit("Expected collect, audit or bev")
    env = h.sim_environment(h.host_environment())
    pkg = h.inside_checkout(h.WS / "src/alpasim_dataset_tools")
    env["PYTHONPATH"] = str(pkg) + os.pathsep + env["PYTHONPATH"]
    exe = h.python_in(h.SIM_ENV)
    cmd = [exe, "-s", "-u"]
    if mode == "collect":
        cmd.extend([str(Path(__file__).with_name("jepa_collect.py")), *args])
    else:
        cmd.extend(["-m", "alpasim_dataset_tools.jepa_bev", mode, *args])
    os.execve(exe, cmd, env)


if __name__ == "__main__":
    launch(sys.argv[1:])
