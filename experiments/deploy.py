"""Rebuild read-only native overlays and the two disjoint frozen runtime trees."""

import json
import shutil
import subprocess
from pathlib import Path

import environment as env
import native_run
import yaml
from a_pilot.common import digest, readj, require, savej
from release import HERE, ROOT, SPEC, PATCH, MODE, DE07, PROGRESS_PATCH, runtime_files


def stage_sources(stage, group):
    """Assemble and verify the group's frozen sources before any native build."""
    mode = MODE[group]
    ext = stage / ("bundle" + mode)
    sources = readj(HERE / "sources.json")[mode]
    frozen = SPEC["de05_active_" + mode]
    require(sources.keys() == frozen.keys(), "incomplete deployment")
    for name, src in sources.items():
        file = ext / name
        file.parent.mkdir(parents=True, exist_ok=True)
        if src == "@empty":
            file.touch(exist_ok=False)
        else:
            shutil.copyfile(ROOT / src, file)
        require(digest(file) == frozen[name], "frozen source changed " + name)
    patches = []
    if group in "DE":
        target = runtime_files(group, version="DE06")
        for name in target.keys() - frozen.keys():
            (ext / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, ext / name)
        patches.append((PATCH, target))
    patches.append((PROGRESS_PATCH, runtime_files(group)))
    for patch, target in patches:
        subprocess.run(
            [
                "patch", "--batch", "--fuzz=0", "--no-backup-if-mismatch",
                "-s", "-p1", "-i", patch,
            ],
            cwd=ext,
            check=True,
        )
        require(
            {str(p.relative_to(ext)): digest(p) for p in ext.rglob("*") if p.is_file()}
            == target,
            f"deployed bytes differ from lock after {patch.name}",
        )
    return ext


def build(stage, repo, group):
    ext = stage_sources(stage, group)
    for src, lib in (("span.cpp", "span.so"), ("step_E/st_e02/kernel.cpp", "e02.so")):
        subprocess.run(
            ["g++", "-std=c++17", "-O3", "-fPIC", "-shared", src, "-o", lib],
            cwd=ext,
            check=True,
        )
    return ext


def probe(stage, repo, group):
    from experiment import IMAGES

    mode = MODE[group]
    ext = build(stage, repo, group)
    hashes = {str(p.relative_to(ext)): digest(p) for p in ext.rglob("*") if p.is_file()}
    env = [
        "DE03_MODE=" + mode,
        "DE04_GROUP=" + group,
        "PYTHONDONTWRITEBYTECODE=1",
        "UV_NO_SYNC=1",
        "UV_OFFLINE=1",
        "PYTHONPATH=/opt/de03:/repo/src/runtime:/repo/src/utils:/repo/src/grpc",
    ]
    env.extend(k + "=/opt/de03" for k in ("T", "W", "U", "X", "O", "K"))
    code = """import json, shapely, grid, numpy as np
from step_E.online_de03 import live
import os,sys,scipy
if os.environ["DE03_MODE"]=="D":
    from step_D.online_de03.entry import select_d
else:
    from step_C.online_c02.source import Online
lib=live.libraries()
assert len(lib)==3,lib
from step_B.cv_b01.planner import Planner
assert hasattr(shapely,'polygons') and grid.RES==.25
assert len(grid.cells(np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.],[0.,0.]])))==16
print(json.dumps(dict(paths=live.origins(),shapely=shapely.__version__,numpy=np.__version__,scipy=scipy.__version__,python=sys.version,libraries=lib)))"""
    cmd = [
        "docker",
        "run",
        "--rm",
        "--network=none",
        "--pull=never",
        "-v",
        f"{ext}:/opt/de03:ro",
        "-v",
        f"{repo}/src:/repo/src:ro",
    ]
    for s in env:
        cmd.extend(["-e", s])
    cmd.extend(
        [
            "--entrypoint",
            "uv",
            IMAGES["base"],
            "run",
            "--offline",
            "--no-sync",
            "python",
            "-c",
            code,
        ]
    )
    result = json.loads(subprocess.check_output(cmd, text=True))
    require(
        ("step_E.online_de06.selection" in result["paths"]) == (group in "DE"),
        "incorrect final selector import",
    )
    require(len(result["paths"]) >= 12, "incomplete container imports")

    evidence = dict(bundle=hashes, **result)
    savej(stage / f"container_{mode}.json", evidence)
    return evidence


def local_network(job, settings):
    """Reserve an unused private /28 for this Compose project. Preserve both manifests."""
    import ipaddress
    import json

    import yaml

    routes = json.loads(env.output("ip", "-j", "-4", "route", "show", "table", "all"))
    used = [
        ipaddress.ip_network(r["dst"], strict=False)
        for r in routes
        if r["dst"] != "default"
    ]
    ids = env.output("docker", "network", "ls", "-q").split()
    ipams = env.output(
        "docker", "network", "inspect", "-f", "{{json .IPAM.Config}}", *ids
    )
    for line in ipams.splitlines():
        for item in json.loads(line) or []:
            if item.get("Subnet"):
                used.append(ipaddress.ip_network(item["Subnet"], strict=False))
    subnet = next(
        c
        for c in ipaddress.ip_network("10.243.112.0/20").subnets(new_prefix=28)
        if not any(c.overlaps(old) for old in used if old.version == 4)
    )
    compose = job / "setup/compose-a.yaml"
    check = job / "setup/verified.json"
    cfg = native_run.load(compose)
    require(
        cfg["networks"] == {"microservices_network": {"driver": "bridge"}}
        and digest(compose) == settings["compose_sha256"]
        and readj(check) == settings,
        "Unexpected compose input",
    )
    cfg["networks"]["microservices_network"]["ipam"] = {
        "config": [{"subnet": str(subnet)}]
    }
    compose.rename(compose.with_name("pre-ipam.yaml"))
    check.rename(check.with_name("pre-ipam.json"))
    compose.write_text(yaml.safe_dump(cfg, sort_keys=False, width=2000))
    require(native_run.load(compose) == cfg, "Compose round trip")
    settings["compose_sha256"] = digest(compose)
    settings["ipam"] = str(subnet)
    savej(check, settings)


def insert(repo, job, proof, services, rel, changes):
    base = repo / rel
    target = job / "overlay" / rel
    if target.exists():
        require(proof["overlays"][rel][1] == digest(target), "existing capture hash")
        text = target.read_text()
    else:
        target.parent.mkdir(exist_ok=True, parents=True)
        text = base.read_text()
        key = "controller-0" if rel == SYSTEM else "runtime-0"
        services[key]["volumes"].append(f"{target}:/repo/{rel}:ro")
    for old, new in changes:
        require(text.count(old) == 1, ("source drift", rel, old))
        text = text.replace(old, new)
    compile(text, rel, "exec")
    target.write_text(text)
    proof["overlays"][rel] = [digest(base), digest(target)]


RUNTIME = "src/runtime/alpasim_runtime/"
SYSTEM = "src/controller/alpasim_controller/system.py"
DASHBOARD = "src/utils/alpasim_utils/telemetry/alpasim-runtime-dashboard.json"


def summary_dashboard(repo, dest):
    """Resolve the two Grafana All filters absent from the headless summary renderer."""
    source = repo / DASHBOARD
    sha = digest(source)
    require(
        sha == "9a9b3f009bbf39317ad67b32686d354c62894bf2f2983595a681c4354d53aa16",
        "dashboard drift",
    )
    document = readj(source)
    defaults = {
        r["name"]: r["allValue"]
        for r in document["templating"]["list"]
        if r["includeAll"]
    }
    active = False
    resolved = 0
    for panel in document["panels"]:
        if panel["type"] == "row":
            active = panel["title"] == "Metrics plot summary"
        elif active:
            for target in panel["targets"]:
                for name in ("worker_id", "method"):
                    token = f'{name}=~"${name}"'
                    if token in target["expr"]:
                        require(defaults[name] == ".*", "unexpected default")
                        target["expr"] = target["expr"].replace(token, f'{name}=~".*"')
                        resolved += 1
    require(resolved == 2, "summary filter drift")
    savej(dest, document)
    return dict(source=sha, mounted=digest(dest))


def overlay(job, settings, mode, clock, group, repo, stage):
    # native_run.prepare returns the shared reference dictionary. Only the
    # current job owns additional mounts and the corresponding hash pairs.
    settings["overlays"] = dict(settings["overlays"])
    path = job / "setup/compose-a.yaml"
    cfg = native_run.load(path)
    services = cfg["services"]
    dashboard = job / "setup/runtime-dashboard.json"
    settings["dashboard"] = summary_dashboard(repo, dashboard)
    services["runtime-0"]["volumes"].append(f"{dashboard}:/repo/{DASHBOARD}:ro")
    if mode == "A":
        insert(
            repo,
            job,
            settings,
            services,
            RUNTIME + "event_loop.py",
            [
                (
                    "            event_queue = self._create_initial_events()",
                    "            event_queue = self._create_initial_events()\n"
                    f"            event_queue.submit(SimulationEndEvent(timestamp_us={clock['last']}))",
                )
            ],
        )
    else:
        insert(
            repo,
            job,
            settings,
            services,
            RUNTIME + "event_loop.py",
            [
                (
                    "            event_queue = self._create_initial_events()",
                    """            from step_E.online_de03 import live as de03
            state.de03 = de03.start(self.driver, self.unbound, self.trafficsim.skip)
            event_queue = self._create_initial_events()
            event_queue.submit(SimulationEndEvent(timestamp_us=state.de03.clock.last))""",
                )
            ],
        )
        if mode == "D":
            # The completed StepEvent publishes the state at t+dt. Commit only that message.
            insert(
                repo,
                job,
                settings,
                services,
                RUNTIME + "events/step.py",
                [
                    (
                        "        await broadcaster.broadcast(poses_message)",
                        """        await broadcaster.broadcast(poses_message)
        from step_E.online_de03 import live as de03
        begin = de03.now()
        seen = []
        for actor in poses_message.actor_poses.actor_poses:
            if actor.actor_id != 'EGO':
                current = state.traffic_objs[actor.actor_id]
                seen.append(de03.box(actor, de03.dimensions(current.aabb.to_grpc()), current.label_class))
        de03.committed(state.de03, state.unbound.rollout_uuid, ts_int, seen, begin)""",
                    )
                ],
            )
        insert(
            repo,
            job,
            settings,
            services,
            RUNTIME + "services/driver_service.py",
            [
                (
                    "        trajectory = trajectory_from_grpc(response.trajectory)",
                    """        self.de03_response = (int(time_now_us), response)
        trajectory = trajectory_from_grpc(response.trajectory)""",
                )
            ],
        )
        insert(
            repo,
            job,
            settings,
            services,
            RUNTIME + "events/policy.py",
            [
                (
                    "        # --- Transform from noisy to true local frame ---",
                    """        from step_E.online_de03 import live as de03
        drive_trajectory_noisy = de03.select(
            svc.driver, state, step_start_us, route, dynamic_states_in_rig[-1], drive_trajectory_noisy)
        # --- Transform from noisy to true local frame ---""",
                )
            ],
        )
        insert(
            repo,
            job,
            settings,
            services,
            RUNTIME + "services/controller_service.py",
            [
                (
                    "        await session_info.broadcaster.broadcast(LogEntry(controller_request=request))",
                    """        from step_E.online_de03 import live as de03
        de03.sending(request)
        await session_info.broadcaster.broadcast(LogEntry(controller_request=request))""",
                ),
                (
                    "        await session_info.broadcaster.broadcast(LogEntry(controller_return=response))",
                    """        de03.returned(request, response)
        await session_info.broadcaster.broadcast(LogEntry(controller_return=response))""",
                ),
            ],
        )
    # Observational tap on the System wrapper. Controller compute, inputs and outputs are unchanged.
    insert(
        repo,
        job,
        settings,
        services,
        SYSTEM,
        [
            (
                "            ctrl_output = self._controller.compute_control(ctrl_input)",
                """            import time as de03_time
            ref = ctrl_input.reference_trajectory
            capture = dict(us=ref.timestamps_us.copy(), xyz=ref.positions.copy(), quat=ref.quaternions.copy(),
                           state=ctrl_input.state.copy(), stamp=ctrl_input.timestamp_us)
            de03_enter = de03_time.perf_counter_ns()
            ctrl_output = self._controller.compute_control(ctrl_input)
            de03_exit = de03_time.perf_counter_ns()
            with open(f"/mnt/output/mpc_{self._timestamp_us}.npz", "xb") as evidence:
                np.savez(evidence, **capture, enter=de03_enter, exit=de03_exit,
                         command=str(ctrl_output.control), status=str(ctrl_output.status))""",
            ),
            (
                "        self._log()\n",
                "        self._log()\n        self._log_file_handle.flush()\n",
            ),
        ],
    )
    if mode != "A":
        require(
            settings["overlays"] == readj(HERE / "contract/overlays.json")[mode],
            "DE05 overlay byte mismatch",
        )
        runtime = services["runtime-0"]
        (job / "live").mkdir()
        # Use explicit read-only copies. Do not mount any C01 data or historical directories.
        ext = job / "extension"
        approved = readj(stage / f"container_{mode}.json")["bundle"]
        shutil.copytree(stage / ("bundle" + mode), ext)
        require(
            {str(p.relative_to(ext)): digest(p) for p in ext.rglob("*") if p.is_file()}
            == approved,
            "container bundle drift",
        )
        runtime["volumes"] += [f"{ext}:/opt/de03:ro", f"{job}/live:/mnt/de03:rw"]
        runtime["environment"] = [
            x.replace("PYTHONPATH=", "PYTHONPATH=/opt/de03:")
            for x in runtime["environment"]
        ]
        runtime["environment"] += [
            f"{key}=/opt/de03" for key in ["T", "W", "U", "X", "O", "K"]
        ]
        runtime["environment"] += [
            "DE03_MODE=" + mode,
            "DE04_GROUP=" + group,
            "DE03_RUN=" + clock["run"],
            "DE03_REVISION=" + clock["asset_sha"],
            "DE03_ASSET=" + Path(clock["scene"]).stem,
            "DE03_CLOCK="
            + json.dumps(
                {
                    k: clock[k]
                    for k in [
                        "first",
                        "source_last",
                        "planned_last",
                        "last",
                        "nodes",
                        "intervals",
                        "tail",
                        "dt",
                    ]
                },
                separators=(",", ":"),
            ),
        ]
    services["controller-0"]["environment"].append(
        "PYTHONPATH=/repo/src/controller:/repo/src/utils:/repo/src/grpc"
    )
    cfgpath = job / "native/generated-user-config-0.yaml"
    # A broken selection must never create an automatic retry with a different random stream.
    user = native_run.load(cfgpath)
    require(int(user["max_rollout_retries"]) >= 0, "retries")
    shutil.copyfile(cfgpath, job / "setup/original-user.yaml")
    user["max_rollout_retries"] = 0
    cfgpath.write_text(yaml.safe_dump(user, sort_keys=False))
    settings["configs"][cfgpath.name] = digest(cfgpath)
    (job / "setup/verified.json").rename(job / "setup/base-verified.json")
    path.rename(job / "setup/compose-before-de03.yaml")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, width=2000))
    settings["compose_sha256"] = digest(path)
    if mode != "A":
        settings["progress_version"] = DE07["version"]
        settings["extension"] = {
            str(f.relative_to(ext)): digest(f) for f in ext.rglob("*") if f.is_file()
        }
    settings.update(
        mode=mode, group=group, score_version="native" if group == "A" else "S_v2_DE05"
    )
    if group in "DE":
        settings["final_version"] = "DE06"
    savej(job / "setup/verified.json", settings)
