# SPDX-License-Identifier: Apache-2.0
"""Select the recording planner on the same ROS step launcher as Edge."""
import subprocess
import sys

import edge_host

if __name__ == "__main__":
    try:
        sys.exit(edge_host.launch(sys.argv[1:], policy="gt"))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"GT launch stopped: {exc}")
