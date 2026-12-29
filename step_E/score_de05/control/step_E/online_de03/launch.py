"""Home only. No mutation of the native checkout, SDK, MPC or old logs."""

import shutil
import sys
import time
from pathlib import Path

import environment as host
import native_run
from collect import local_network

from step_C.online_c02.launch import insert
from step_C.online_c02.local import (
    RUNS,
    G,
    N,
    P,
    U,
    a_job,
    config,
    json,
    layout,
    messages,
    os,
    read,
    require,
    save,
    sha,
    yaml,
)

HF = Path(os.environ["HF_HOME"])
from step_D.online_de05.protocol import MODE, ORDER
RUNTIME = "src/runtime/alpasim_runtime/"
SYSTEM = "src/controller/alpasim_controller/system.py"


def overlay(job, settings, mode, clock, group):
    path = job / "setup/compose-a.yaml"
    cfg = config(path)
    services = cfg["services"]
    insert(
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
    runtime = services["runtime-0"]
    (job / "live").mkdir()
    # Use explicit read-only copies. Do not mount any C01 data or historical directories.
    ext = job / "extension"
    approved = read(G / f"container_{mode}.json")["bundle"]
    shutil.copytree(Path(os.environ["T"]) / ("bundle" + mode), ext)
    require(
        {str(p.relative_to(ext)): sha(p) for p in ext.rglob("*") if p.is_file()}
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
        "DE03_MODE=" + mode, "DE04_GROUP=" + group,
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
    user = config(cfgpath)
    require(int(user["max_rollout_retries"]) >= 0, "retries")
    shutil.copyfile(cfgpath, job / "setup/original-user.yaml")
    user["max_rollout_retries"] = 0
    cfgpath.write_text(yaml.safe_dump(user, sort_keys=False))
    settings["configs"][cfgpath.name] = sha(cfgpath)
    path.rename(job / "setup/compose-before-de03.yaml")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, width=2000))
    settings["compose_sha256"] = sha(path)
    settings["extension"] = {
        str(f.relative_to(ext)): sha(f) for f in ext.rglob("*") if f.is_file()
    }
    settings.update(mode=mode, group=group, score_version="S_v2_DE05")
    save(job / "setup/verified.json", settings)


def run(label):
    require(label in ORDER, "not a listed DE05 run")
    i = ORDER.index(label)
    group, r = label.split("-")
    mode = MODE[group]
    require(read(G / f"container_{mode}.json")["bundle"], "container preflight")
    if i:
        prior = read(P / "reviews" / ORDER[i - 1] / "gate.json")
        require(
            prior["status"] in ("PASS", "NO_VALID_OUTPUT", "ISOLATED_FAULT")
            and prior["label"] == ORDER[i - 1],
            "predecessor not reviewed",
        )
    if r != "S5":
        require(read(G / "s5_review.json")["complete"], "S5 review missing")
    historic = a_job(r)
    clock = read(G / "history" / (r + ".json"))
    task = read(historic / "attempt.json")["task"]
    asset = read(historic / "launch.json")["asset"]
    root = P / "runs" / label
    root.mkdir(exist_ok=True)
    require(not list(root.glob("*/finished.json")), "completed label")
    job = root / f"run-{time.time_ns()}"
    job.mkdir()
    print("DE05", label, job, flush=True)

    def guard():
        require(
            shutil.disk_usage(P).free > 20 * 2**30 and not (P / "PAUSE").exists(),
            "disk or user pause",
        )

    guard()
    gpu = host.device("0")
    require(
        host.dependencies(N) == read(G / "host.json")["deps"]
        and host.images() == read(G / "host.json")["images"],
        "dependency drift",
    )
    require(
        asset["path"] == str(U / clock["scene"])
        and sha(asset["path"]) == clock["asset_sha"] == asset["sha256"],
        "scene",
    )
    require(
        task["requested_seed"]
        == read(historic / "setup/verified.json")["requested_seed"],
        "seed",
    )
    # Zero means a new draw inside DriverService. Reuse the historical realized
    # session seed, not the zero sentinel. Traffic is fixed skip-mode replay.
    previous = read(historic / "trace/evidence.json")["seed_policy"]["random_seed"]
    old_session = next(
        m.driver_session_request
        for m in messages(layout(historic / "native")["asl"])
        if m.WhichOneof("log_entry") == "driver_session_request"
    )
    require(
        previous == old_session.random_seed
        and previous > 0
        and task["requested_seed"] in (0, previous),
        "seed witness",
    )
    require(
        previous == int(read(G / "history/scenes.json")[r]["actual_seed"]),
        "actual seed drift",
    )
    save(
        job / "request.json",
        dict(
            label=label,
            seed=previous,
            original_argument=task["requested_seed"],
            asset=asset,
            clock=clock,
        ),
    )
    task = task | dict(requested_seed=previous)
    start = time.perf_counter()
    settings = native_run.prepare(N, HF, job, task, asset, gpu["uuid"])
    require(
        settings["expected"] == clock["nodes"] + clock["tail"], "materialized timing"
    )
    for name in [
        "driver-config.yaml",
        "controller-config.yaml",
        "eval-config.yaml",
        "trafficsim-config.yaml",
    ]:
        require(
            config(historic / "native" / name) == config(job / "native" / name),
            "native config " + name,
        )
    local_network(job, settings)
    overlay(job, settings, mode, clock, group)
    print("START", label, settings["project"], clock["nodes"], flush=True)
    try:
        native_run.execute(job, settings, guard)
    except Exception:
        if not (job / "live/no_output.json").is_file():
            raise
        print("NO_VALID_OUTPUT", label, flush=True)
    elapsed = time.perf_counter() - start
    sealed = {}
    for path in sorted(job.rglob("*")):
        if path.is_file() and not path.is_symlink() and ".usdz" not in path.name:
            sealed[str(path.relative_to(job))] = sha(path)
    save(job / "sealed.json", sealed)
    save(
        job / "finished.json",
        dict(
            label=label,
            wall_s=elapsed,
            seal=sha(job / "sealed.json"),
            project=settings["project"],
        ),
    )
    print("FINISHED", label, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
