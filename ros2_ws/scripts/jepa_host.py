# SPDX-License-Identifier: Apache-2.0
"""Launch the simulator recorder. The offline CLI lives at auto_annotation/run."""
import os
import sys

import edge_host as h


def launch(argv):
    if not argv or argv[0] in {"help", "-h", "--help"}:
        print("bash ros2_ws/scripts/jepa check")
        print(
            "bash ros2_ws/scripts/jepa collect RAW [START END] [--bev-v2] [--dry-run] [--require-static]"
        )
        print("Offline annotation commands: bash auto_annotation/run help")
        return
    mode, *args = argv
    if mode in {"audit", "bev", "splits", "maps", "preview", "signals"}:
        print(f"Forwarding to bash auto_annotation/run {mode}", file=sys.stderr)
        os.execv("/bin/bash", ["bash", str(h.ROOT / "auto_annotation/run"), *argv])
    if mode == "check" and not args:
        args = ["--check-host"]
    elif mode != "collect":
        sys.exit(
            "Expected check or collect. See bash auto_annotation/run help for offline work."
        )
    env = h.sim_environment(h.host_environment())
    pkg = h.inside_checkout(h.WS / "src/alpasim_dataset_tools")
    env["PYTHONPATH"] = os.pathsep.join([str(h.ROOT), str(pkg), env["PYTHONPATH"]])
    exe = h.python_in(h.SIM_ENV)
    os.execve(exe, [exe, "-s", "-u", str(h.SCRIPTS / "jepa_collect.py"), *args], env)


if __name__ == "__main__":
    launch(sys.argv[1:])
