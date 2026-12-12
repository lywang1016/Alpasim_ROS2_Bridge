# SPDX-License-Identifier: Apache-2.0
"""Reclaim only idle Compose projects made by the local Edge / GT launcher."""
import ipaddress
import json
import re
import secrets
import subprocess
import sys
from pathlib import Path

PROJECT = re.compile(r"(?:edge|gt)-ros-[a-z0-9_]{8}")
LABEL = "com.docker.compose."
NETWORK = "microservices_network"
ID = re.compile(r"[a-f0-9]{64}")


def _docker(env, *args):
    result = subprocess.run(
        ["docker", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=35,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"Docker command failed: {args[0]}")
    return result.stdout.strip()


def _stopped(env, directory):
    # Validate all containers in the project before modifying any of them.
    output = _docker(
        env,
        "container",
        "ls",
        "-a",
        "--no-trunc",
        "--filter",
        f"label={LABEL}project={directory.name}",
        "--format",
        '{{.ID}}|{{.State}}|{{.Label "com.docker.compose.project.working_dir"}}',
    )
    ids = []
    for line in output.splitlines():
        columns = line.split("|", 2)
        if len(columns) != 3:
            raise ValueError("missing Compose working directory")
        cid, state, cwd = columns
        if not ID.fullmatch(cid) or Path(cwd) != directory:
            raise ValueError("container outside this checkout")
        if state != "exited":
            raise ValueError(
                f"container state is {state}, leaving the whole project alone"
            )
        ids.append(cid)
    return ids


def _release(env, directory, nid, apply):
    info = json.loads(_docker(env, "network", "inspect", nid))[0]
    labels = info.get("Labels") or {}
    if (
        info.get("Id") != nid
        or info.get("Driver") != "bridge"
        or info.get("Scope") != "local"
        or info.get("Name") != f"{directory.name}_{NETWORK}"
        or labels.get(LABEL + "network") != NETWORK
        or labels.get(LABEL + "project") != directory.name
    ):
        raise ValueError("unverified network")
    if info.get("Containers"):
        raise ValueError("network has attached endpoints")
    stopped = _stopped(env, directory)
    if not apply:
        print(
            f"Would remove {directory.name}: {len(stopped)} exited containers and one network"
        )
        return
    # Use immutable IDs. No forced stop, anonymous volume removal, or orphan sweep.
    if stopped:
        _docker(env, "container", "rm", *stopped)
    _docker(env, "network", "rm", nid)
    print(
        f"Released {directory.name}: {len(stopped)} exited containers and one network",
        flush=True,
    )


def cleanup(root, env, *, apply=False, current=None):
    runs = root / "runs"
    if runs.resolve() != runs:
        raise ValueError("Unexpected symlink in the runs directory")
    args = [
        "network",
        "ls",
        "--no-trunc",
        "--filter",
        "driver=bridge",
        "--filter",
        f"label={LABEL}network={NETWORK}",
        "--format",
        "{{.ID}} {{.Name}}",
    ]
    if current is not None:
        args.extend(["--filter", f"label={LABEL}project={current.name}"])
    found = _docker(env, *args)
    count = 0
    for line in found.splitlines():
        nid, _, name = line.partition(" ")
        project = name.removesuffix("_" + NETWORK)
        if not ID.fullmatch(nid) or not PROJECT.fullmatch(project):
            continue
        directory = runs / project
        if current is not None and directory != current:
            continue
        file = directory / "docker-compose.yaml"
        if file.resolve() != file or not file.is_file():
            continue
        try:
            _release(env, directory, nid, apply)
        except (
            OSError,
            ValueError,
            IndexError,
            KeyError,
            subprocess.TimeoutExpired,
        ) as exc:
            print(f"Skipped {project}: {exc}", file=sys.stderr)
        else:
            count += 1
    if current is None:
        print("Released" if apply else "Eligible", count, "local Edge/GT network(s).")
        if not count:
            print(
                "Check other projects and host routes with docker network ls and ip -4 route."
            )
        elif not apply:
            print(
                "Preview only. To proceed use bash ros2_ws/scripts/ros_sim cleanup --apply"
            )
    return count


def _free_subnet(occupied):
    """Pick an aligned RFC 1918 block. Never override an explicit VPN route."""
    free = [
        ipaddress.IPv4Network(cidr)
        for cidr in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
    ]
    for used in ipaddress.collapse_addresses(occupied):
        remaining = []
        for block in free:
            if not block.overlaps(used):
                remaining.append(block)
            elif used.subnet_of(block):
                remaining.extend(block.address_exclude(used))
        free = remaining
    # Randomize among free blocks so simultaneous launches rarely collide.
    for prefix in (24, 28):
        size = 1 << (32 - prefix)
        count = sum(net.num_addresses // size for net in free)
        if not count:
            continue
        index = secrets.randbelow(count)
        for net in free:
            slots = net.num_addresses // size
            if index < slots:
                address = int(net.network_address) + index * size
                return str(ipaddress.IPv4Network((address, prefix)))
            index -= slots
    raise ValueError(
        "No free private /28 or larger after excluding Docker and host routes. "
        "Check VPN routes, ip -4 route show table all and docker network ls."
    )


def _ip(env, *args):
    result = subprocess.run(
        ["ip", "-j", "-4", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Cannot read host IPv4 configuration")
    return json.loads(result.stdout)


def choose_subnet(env):
    """Read only. Account for other Compose projects even when cleanup finds none."""
    host = env.get("DOCKER_HOST")
    if not host or env.get("DOCKER_CONTEXT"):
        contexts = json.loads(_docker(env, "context", "inspect"))
        if len(contexts) != 1:
            raise ValueError("Cannot determine the active Docker context.")
        host = contexts[0].get("Endpoints", {}).get("docker", {}).get("Host", "")
    if not host.startswith("unix://"):
        raise ValueError(
            "ros_sim needs local Docker to check the host's own IPv4 routes."
        )

    occupied = set()

    def reserve(value):
        if value and value != "default":
            net = ipaddress.ip_network(value, strict=False)
            if net.version == 4 and net.prefixlen:
                occupied.add(net)

    ids = _docker(env, "network", "ls", "--quiet", "--no-trunc").split()
    for offset in range(0, len(ids), 64):
        end = offset + 64
        group = ids[offset:end]
        info = json.loads(_docker(env, "network", "inspect", *group))
        if len(info) != len(group):
            raise ValueError(
                "Docker networks changed during inspection. Retry ros_sim sim."
            )
        for network in info:
            for item in (network.get("IPAM") or {}).get("Config") or []:
                reserve(item.get("Subnet"))
                reserve(item.get("IPRange"))
                reserve(item.get("Gateway"))
    routes = _ip(env, "route", "show", "table", "all")
    for route in routes:
        reserve(route.get("dst"))
        reserve(route.get("gateway"))
    for link in _ip(env, "address", "show"):
        for addr in link.get("addr_info", []):
            if addr.get("family") == "inet":
                reserve(f"{addr['local']}/{addr['prefixlen']}")
    counts = f"Docker networks={len(ids)} IPv4 routes={len(routes)}"
    try:
        subnet = _free_subnet(occupied)
    except ValueError as exc:
        raise ValueError(f"{counts}. {exc}") from exc
    print(f"[ros_sim] {counts} subnet={subnet}", flush=True)
    return subnet


def run_wizard(cmd, root, env, directory):
    """Keep Wizard output and exit status. Never stop an active service."""
    # Isolate this run from a possible COMPOSE_PROJECT_NAME in a .env file.
    directory = Path(directory)
    try:
        subnet = choose_subnet(env)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Subnet check timed out. Check docker info.") from exc
    env = dict(env, COMPOSE_PROJECT_NAME=directory.name, ALPASIM_ROS_SUBNET=subnet)
    try:
        result = subprocess.run(cmd, cwd=root, env=env)
    except KeyboardInterrupt:
        return 130
    finally:
        if (directory / "docker-compose.yaml").is_file():
            try:
                cleanup(root, env, apply=True, current=directory)
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                print(f"Docker cleanup skipped: {exc}", file=sys.stderr)
    if result.returncode:
        print(
            f"Wizard failed. See the first error above. Run directory: {directory}",
            file=sys.stderr,
        )
    return result.returncode if result.returncode >= 0 else 128 - result.returncode
