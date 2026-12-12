# SPDX-License-Identifier: Apache-2.0
"""Process-lifetime planner selection for a single-machine ROS simulation."""

import fcntl
import os
from pathlib import Path

ROLES = ("edge", "gt")


def _path(directory, name):
    domain = int(os.environ.get("ROS_DOMAIN_ID") or "0")
    return Path(directory) / f"ros-step-{domain}-{name}.lock"


def register(directory, planner):
    """Keep both locks through exec into the ROS process. No PID or saved mode."""
    if planner not in ROLES:
        raise ValueError("Choose planner edge or gt")
    Path(directory).mkdir(exist_ok=True, parents=True)
    fds = []
    try:
        for name in ("planner", planner):
            fd = os.open(
                _path(directory, name), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
            )
            fds.append(fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.set_inheritable(fd, True)
    except BaseException as exc:
        for fd in fds:
            os.close(fd)
        if isinstance(exc, BlockingIOError):
            raise ValueError(
                "A planner is already active. Stop it before switching."
            ) from exc
        raise
    return tuple(fds)


def _held(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def current(directory):
    """Check live locks only. Never fall back to GT or a previous rollout."""
    roles = [name for name in ROLES if _held(_path(directory, name))]
    if len(roles) != 1 or not _held(_path(directory, "planner")):
        raise ValueError(
            "Start ros_sim planner edge or ros_sim planner gt in this checkout and ROS domain first."
        )
    return roles[0]
