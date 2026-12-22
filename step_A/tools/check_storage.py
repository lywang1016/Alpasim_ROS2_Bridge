#!/usr/bin/env python3
"""Inspect existing Linux mount paths. A write test requires --probe."""

import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
import subprocess
import tomllib
from contextlib import ExitStack


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def directory(stack, raw):
    require(bool(raw), "Fill every storage path in the machine-local TOML")
    path = Path(raw).expanduser()
    require(path.is_absolute(), "Only absolute paths are accepted")
    path = path.resolve(strict=True)
    d = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    stack.callback(os.close, d)
    fdinfo = Path(f"/proc/self/fdinfo/{d}").read_text()
    mount_id = re.search(r"^mnt_id:\s*(\d+)$", fdinfo, re.M).group(1)
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    row = next((s for s in mounts if s.split()[0] == mount_id), None)
    require(row, "Directory mount detached")
    raw_target = row.split()[4]
    target = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), raw_target))
    return path, d, mount_id, target, row.split(" - ", 1)[1].split()[0]


def probe(d):
    name = ".alpasim-probe-" + os.urandom(16).hex()
    data = os.urandom(1024 * 1024)
    handle = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=d)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        final = name + ".published"
        os.rename(name, final, src_dir_fd=d, dst_dir_fd=d)
        name = final
        with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=d), "rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").digest() == hashlib.sha256(data).digest(),
                "Probe checksum mismatch",
            )
    finally:
        os.unlink(name, dir_fd=d)


def quota(config, available):
    mode = config["quota"]
    if mode == "statvfs":
        # Only for administrator-confirmed volumes reporting the effective limit.
        return available
    require(mode == "user", "Confirm effective statvfs allowance or configure Linux user quota")
    raw = subprocess.check_output(
        ["quota", "-w", "-p", "-v"], text=True, env=dict(os.environ, LC_ALL="C"), timeout=15
    )
    records = [s.split() for s in raw.splitlines() if s.split() and s.split()[0] == config["source"]]
    require(len(records) == 1, "No unambiguous user quota for this data volume")
    used, soft, hard = map(int, records[0][1:4])
    limits = [n for n in (soft, hard) if n > 0]
    require(limits, "No verifiable quota limit")
    return min(available, 1024 * (min(limits) - used))


def inspect(config, do_probe=False, expected_id=None, read_only=False):
    require(not (read_only and do_probe), "Cannot probe a read-only check")
    with ExitStack() as stack:
        mount, fd, mid, target, fs = directory(stack, config["mount"])
        require(
            mount == target and target != Path("/") and mid != directory(stack, "/")[2],
            "Expected a dedicated mount point, no root fallback",
        )
        require(not expected_id or mid == expected_id, "Mount changed during execution")
        row = next(
            s for s in Path("/proc/self/mountinfo").read_text().splitlines() if s.split()[0] == mid
        )
        raw_source = row.split(" - ", 1)[1].split()[1]
        source = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), raw_source)
        require(
            source == config["source"]
            and fs not in {"tmpfs", "ramfs", "overlay", "devtmpfs", "squashfs"},
            "Wrong source or non-persistent filesystem",
        )
        require(os.fstat(fd).st_dev != os.stat("/").st_dev, "Root filesystem bind mount")
        paths = []
        available = []
        for key in ("usdz", "archive"):
            path, d, current, _, _ = directory(stack, config[key])
            require(
                path == Path(config[key]) and mount in path.parents and current == mid,
                f"Invalid path or volume for {key}",
            )
            require(
                all(
                    path != other and path not in other.parents and other not in path.parents
                    for other in paths
                ),
                "Separate non-nested directories required",
            )
            paths.append(path)
            require(
                os.access(path, os.R_OK | os.X_OK | (0 if read_only else os.W_OK)),
                "Check read/write permissions for " + key,
            )
            stat = os.fstatvfs(d)
            require(
                read_only
                or (not stat.f_flag & os.ST_RDONLY and (stat.f_favail > 0 or stat.f_files == 0)),
                "Read-only or no inodes",
            )
            available.append(stat.f_bavail * stat.f_frsize)
            if do_probe:
                probe(d)
                require(directory(stack, path)[2] == mid, "Detached during storage probe")
        if read_only:
            return dict(mount_id=mid, filesystem=fs, source_match=True)
        limit = quota(config, min(available))
        require(
            config["min_free_gib"] > 0 and limit >= config["min_free_gib"] * 2**30,
            "Insufficient available storage or quota",
        )
        return dict(
            mount_id=mid,
            filesystem=fs,
            source_match=True,
            quota=config["quota"],
            effective_free_gib=round(limit / 2**30, 2),
            probe=do_probe,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    try:
        with args.config.open("rb") as f:
            print(inspect(tomllib.load(f)["storage"], args.probe))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f"FAILED  {exc}")
