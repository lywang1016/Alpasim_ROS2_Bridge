"""Derive an anonymous exhibit from each sealed native run and publish a checked group ZIP."""

import time
import traceback
from pathlib import Path
import numpy as np

import assessment
import ledger
from a_pilot.common import readj, require, digest, safe, one
from a_pilot.qc_restore import read_csv
from a_pilot.native import layout, messages
from experiment import COMMON, model_protocol
from release import HERE, SPEC, pin, head
from readback import delivered, check_source, lines
from step_E.score_de05.independent import stop_record
from exporter import REASONS, DICTIONARY, payload, write_zip
from check_package import check


def attempt_index(root, row, attempt, result):
    job = attempt / "raw"
    start = readj(attempt / "start.json")
    begun = (job / "started.json").exists()
    seconds = 0
    if (job / "setup/containers.json").exists():
        seconds = readj(job / "setup/containers.json")["compose_wall_s"]
    elif begun and (job / "gpu.csv").exists():
        seconds = len((job / "gpu.csv").read_text().splitlines())
    asset = (
        readj(job / "request.json")["asset"]
        if (job / "request.json").exists()
        else None
    )
    state = result["state"]
    return dict(
        group=row["group"],
        scene_id=row["scene_id"],
        uuid=row["uuid"],
        revision=row["revision"],
        key=row["key"],
        attempt_id=attempt.name,
        state=state,
        reason=result["reason"],
        started=begun,
        technical=state == "TECHNICAL",
        failure_type=("technical" if begun else "preflight")
        if state == "TECHNICAL"
        else (
            "none"
            if state == "CAPTURED"
            else "driving"
            if state == "NO_VALID_OUTPUT"
            else "evidence_review"
        ),
        start_ns=start["start_ns"],
        end_ns=result["end_ns"],
        retry_of=start["retry_of"],
        adopted=False,
        capture_commit=root.parent.name,
        log=str(job.relative_to(root)),
        seal_sha256=result["seal_sha256"],
        allocated_bytes=result["allocated_bytes"],
        gpu_seconds=seconds,
        gpu_basis="compose"
        if (job / "setup/containers.json").exists()
        else "1Hz samples",
        cache_bytes=asset["size"] if asset and asset["origin"] == "FETCH" else 0,
    )


def completed(job, out, row, asset, clock, steps, meta):
    issued = steps[:-1]
    ev = readj(job / "trace/evidence.json")
    require(
        ev["asl_sha256"] == digest(layout(job / "native")["asl"])
        and ev["log_clip_id"] == row["scene_id"]
        and ev["seed_policy"]["random_seed"] == row["seed"]
        and ev["model_revision"] == SPEC["model_revision"]
        and model_protocol(ev["model"]) == model_protocol(COMMON["model"])
        and ev["model"]["device"] == "cuda"
        and ev["model"]["gpu"] == meta["hardware"]["name"],
        "native trace",
    )
    m = assessment.evidence(job, out, clock, Path(asset["path"]))
    require(
        m["official"]["scene_id"] == row["scene_id"]
        and all(s["seed"] == row["seed"] + i for i, s in enumerate(steps)),
        "native identity",
    )
    cells = assessment.values(m)
    require(
        len(issued) == cells["EA"] == clock["intervals"]
        and sum(r["failed"] for r in issued) == cells["EC"],
        "control/solver count",
    )
    coverage = dict(
        maps=m["maps"],
        wrong_lane_valid_s=m["wrong_lane_valid_s"],
        observed_dynamic=m["observed_dynamic"],
        release="unverified right of way",
        destination="no accepted goal contract",
        limits="raw attributes only",
        terminal_driver_requests=1,
        exposures=m["telemetry"]["matched_exposures"],
        rng_snapshots=len(steps),
    )
    collision = m["events"]["rollout"]
    official = dict(m["official"])
    for key in ("rollout_id", "run_uuid"):
        official[key + "_digest"] = pin(official.pop(key))
    fields = dict(
        score_verified=True,
        official_u=official["score"],
        recomputed_u=official["recomputed_U"],
        early_end=False,
        collision=bool(collision["collision"]),
        fault=bool(collision["fault"]),
        offroad=bool(collision["offroad"]),
        score_end_us=steps[official["score_frames"] - 1]["t0_us"],
        end_reason="common_endpoint",
        score_reason=m["score"]["end_triggers"] or ["common_endpoint"],
        score_truncated=official["score_frames"] < len(steps),
        full_events=m["events"],
        score_window=m["score"],
        pet=m["pet"],
        stopped=m["stopped"],
        matched=m["matched"],
        first_step=m["first_step"],
        motion=m["motion"],
        official=official,
        denominator=m["denominator"],
        timing=ev["clock"],
        asset_version=ev["asset_version"],
    )
    return cells, coverage, fields


def stopped(job, stop, steps, modules):
    live = job / "live"
    require(
        steps[-1]["method"] == "NO_VALID_OUTPUT"
        and steps[-1]["winner"] == stop["parent"],
        "stopped winner",
    )
    raw = one(
        (job / "native/controller").glob("alpasim_controller_*.csv"), "command file"
    )
    search = readj(live / f"search_{stop['step']:03d}.json")
    state = stop_record(stop, lines(live / "choices.jsonl"), read_csv(raw), search)
    planned = [v for v in search["results"].values() if v] + search["pool"]
    require(not any(v["eligible"] for v in planned), "unexpected eligible plan")
    state.update(
        gap0_m=search["gap0"],
        examined=steps[-1]["plans_checked"],
        eligible=0,
        rejected={k: r["reject"] for k, r in search["results"].items() if r},
        timings=search["timings"],
        fit=search["metrics"]["S_v2"]["fit_rejection"],
        selected_reference=False,
        search_sha256=digest(live / f"search_{stop['step']:03d}.json"),
    )
    require(
        not (job / f"native/controller/mpc_{stop['t0_us']}.npz").exists(),
        "MPC called after planner rejection",
    )
    keys = list(DICTIONARY)
    cells = dict.fromkeys(keys[keys.index("X") : keys.index("EY")])
    del cells["DG"]
    cells.update(
        EA=stop["step"], EB=stop["step"] + 22, EC=sum(p["failed"] for p in steps[:-1])
    )
    coverage = dict(
        no_output=True,
        terminal_driver_requests=0,
        rng_snapshots=len(steps),
        docker_inspected=modules["docker_inspected"],
        full_safety=False,
        reason="原生规划无有效输出，保留真实尝试与截止前缀。无共同终点分数和全窗安全标志。",
    )
    fields = dict(
        score_verified=False,
        official_u=None,
        recomputed_u=None,
        early_end=True,
        collision=None,
        fault=None,
        offroad=None,
        score_end_us=None,
        end_reason="NO_VALID_OUTPUT",
        score_reason=["no native score"],
        score_truncated=None,
        official=None,
        denominator=None,
        timing=None,
        asset_version=None,
        stop=state,
    )
    return cells, coverage, fields


def derive(job, out, row, attempt, meta):
    request = readj(job / "request.json")
    clock = readj(job / "clock.json")
    asset = request["asset"]
    group = row["group"]
    setup = readj(job / "setup/verified.json")
    if row["mode"] == "FORMAL":
        require("dashboard" in setup, "missing telemetry mount")
    plot = job / "native/metrics_plot.png"
    plot_error = job / "native/prometheus/metrics_plot_error.txt"
    require(
        request["dispatch"] == row
        and request["bridge"] == meta["commit"]
        and request["software"] == meta["software"],
        "dispatch provenance",
    )
    require(
        clock["run"] == row["scene_id"]
        and asset["asset"] == row["uuid"]
        and asset["commit"] == row["asset_commit"]
        and clock["asset_sha"]
        == asset["sha256"]
        == setup["asset_sha256"]
        == digest(asset["path"]),
        "asset proof",
    )
    require(
        setup["common"] == row["protocol_id"]
        and setup["requested_seed"] == row["seed"],
        "launch config",
    )
    require(
        setup.get("final_version") == row.get("final_version"), "deployed final method"
    )
    stop = (
        readj(job / "live/no_output.json")
        if attempt["state"] == "NO_VALID_OUTPUT"
        else None
    )
    modules = check_source(
        job, group, stopped=stop is not None, development=row["mode"] == "SMOKE"
    )
    steps, rpc = delivered(job, group, clock, stop=stop)
    issued = steps[:-1]
    asl = one((job / "native").glob("rollouts/*/*/rollout.asl"), "ASL")
    model = readj(job / "trace/model-loaded.json")
    require(
        model_protocol(model) == model_protocol(COMMON["model"])
        and model["gpu"] == meta["hardware"]["name"]
        and model["device"] == "cuda"
        and all(v["seed"] == row["seed"] + i for i, v in enumerate(steps)),
        "runtime model and seed",
    )
    if stop:
        require(
            modules["scope"]["session_digest"] == pin(asl.parent.name),
            "session mismatch",
        )
        cells, coverage, fields = stopped(job, stop, steps, modules)
        stream = messages(asl)
        metadata = next(stream).rollout_metadata
        session = metadata.session_metadata
        clip = session.scene.source.clip
        first = next(
            m.driver_session_request
            for m in stream
            if m.WhichOneof("log_entry") == "driver_session_request"
        )
        require(
            clip.clip_id == row["scene_id"]
            and clip.usdz_uuid == session.nre_uuid == asset["asset"]
            and metadata.version_ids.traffic_version.version_id == "<skip>"
            and first.random_seed == row["seed"],
            "stopped ASL identity",
        )
        fields["asset_version"] = session.nre_version
    else:
        cells, coverage, fields = completed(job, out, row, asset, clock, steps, meta)
    gpu = np.atleast_2d(np.loadtxt(job / "gpu.csv", delimiter=","))
    occupancy = read_csv(job / "occupancy.csv")
    gpu_stats = dict(
        samples=len(gpu),
        peak_MiB=gpu[:, 0].max(),
        utilization_pct_mean=gpu[:, 1].mean(),
        utilization_pct_max=gpu[:, 1].max(),
        own_processes_max=max(int(s["own_processes"]) for s in occupancy),
        peak_external_MiB=max(int(s["external_mib"]) for s in occupancy),
        unresolved=max(int(s["unresolved"]) for s in occupancy),
    )
    require(
        np.isfinite(gpu).all() and gpu_stats["own_processes_max"] > 0, "GPU evidence"
    )
    end_file = job / ("stopped.json" if stop else "returned.json")
    returned = readj(end_file) if end_file.exists() else None
    if returned is None:
        require(stop and row["mode"] == "SMOKE", "missing launch receipt")
        launcher = None
        launch_basis = "unavailable on early SMOKE rejection"

    elif "launcher_wall_s" in returned:
        launcher = returned["launcher_wall_s"]
        launch_basis = "monotonic.prepare_to_execute"
    else:
        require(row["mode"] == "SMOKE", "missing launcher clock")
        # Development captures predate the monotonic bracket. Keep their clock provenance explicit.
        launcher = (returned["ns"] - (job / "request.json").stat().st_mtime_ns) / 1e9
        launch_basis = "SMOKE estimate: request file mtime to returned.ns"
    require(
        launcher is None or launcher >= attempt["gpu_seconds"] > 0, "launcher evidence"
    )
    cells.update(
        FF=max(s["peak_bytes"] for s in steps) / 2**30,
        FG=gpu_stats["peak_MiB"] / 1024,
        FZ=launcher,
        **{k: sum(d.values()) for k, d in rpc.items()},
    )
    control = dict(
        delivered=len(issued),
        failed=sum(s["failed"] for s in issued),
        held=sum(s["held"] for s in issued),
        warmup=22,
        rpc=rpc,
    )
    if group != "A":
        control.update(
            changed_parent=sum(s["winner"] != s["edge"] for s in issued),
            all_infeasible=sum(s["feasible"] == 0 for s in issued),
        )
    if group in "DE":
        control.update(
            stomp_calls=sum(s["stomp_calls"] for s in steps if not s["terminal"]),
            st_calls=sum(s["st_calls"] for s in steps if not s["terminal"]),
            accepted_non_parent=sum(s["method"] != "P" for s in issued),
        )
    return safe(
        dict(
            group=group,
            mode=row["mode"],
            scene_id=row["scene_id"],
            uuid=row["uuid"],
            revision=row["revision"],
            key=row["key"],
            replicate=1,
            asset_sha256=asset["sha256"],
            attempt_id=attempt["attempt_id"],
            valid=True,
            **fields,
            t0_us=clock["first"],
            t_plan_us=clock["planned_last"],
            T_src_us=clock["source_last"],
            t_star_us=clock["last"],
            render_us=clock["render"],
            recording_end_us=clock["recording_last"],
            source_clock=clock,
            actual_end_us=steps[-1]["t0_us"],
            first_control_us=issued[0]["t0_us"] if issued else None,
            last_control_us=issued[-1]["t0_us"] if issued else None,
            driver_rpc_ms=[s["driver_ms"] for s in steps],
            steps=steps,
            control=control,
            gpu=gpu_stats,
            configs=setup["configs"],
            overlays=setup["overlays"],
            telemetry_plot=dict(
                dashboard=setup.get("dashboard"),
                png_sha256=digest(plot) if plot.is_file() else None,
                error_file=plot_error.is_file(),
            ),
            model=model,
            launcher_basis=launch_basis,
            asl_sha256=digest(asl),
            seal_sha256=attempt["seal_sha256"],
            input_access=row["input"],
            modules=modules,
            access_verified=True,
            cost_verified=gpu_stats["peak_external_MiB"]
            == gpu_stats["unresolved"]
            == 0,
            allocated_bytes=attempt["allocated_bytes"],
            cells=cells,
            coverage=coverage,
            missing={
                k: coverage["reason"] if stop else REASONS.get(k, "本场无有效分母")
                for k, v in cells.items()
                if v is None
            },
        )
    )


def finish(root, rows, records, health, guard, *, audit_dir=None):
    guard()
    lock = readj(root / "identity.json")
    require(
        lock["plan"] == pin(rows)
        and lock["commit"] == health["bridge"]
        and lock["software"] == health["software"],
        "wrong batch",
    )
    group, mode = lock["group"], lock["mode"]
    require(
        root.parts[-3:] == (mode, lock["commit"], group)
        and mode in ("SMOKE", "FORMAL"),
        "invalid physical root",
    )
    hw = {
        k: health["gpu"][k]
        for k in ("name", "memory.total", "compute_cap", "driver_version")
    }
    hw.update(
        parameters=readj(HERE / "contract/parameters.json"),
        runtime=health["container"]["torch_cuda"],
        tools=health["tools"],
    )
    meta = lock | dict(hardware=hw)
    require(audit_dir is None or mode == "SMOKE", "external readback is smoke only")
    run_out = audit_dir if audit_dir is not None else root / "analysis" / head()
    detail = run_out / f"evaluation-{time.time_ns()}"
    detail.mkdir(parents=True)
    scenes = []
    attempts = []
    issues = []
    for i, (row, history) in enumerate(zip(rows, records, strict=True), 1):
        guard()
        print(f"RECHECK {group} {i}/{len(rows)}", row["scene_id"], flush=True)
        for attempt, result in history:
            source = attempt.parents[2]
            require(
                source == root
                or (
                    mode == "SMOKE"
                    and audit_dir is not None
                    and source.parent.parent == root.parent.parent
                    and source.name == group
                ),
                "source namespace",
            )
            attempts.append(attempt_index(source, row, attempt, result))
        last = attempts[-1]
        job = attempt / "raw"
        if last["state"] not in {"CAPTURED", "NO_VALID_OUTPUT"}:
            issue = dict(
                key=row["key"],
                scene_id=row["scene_id"],
                state=last["state"],
                attempt_id=last["attempt_id"],
            )
            if (job / "live/no_output.json").exists():
                issue.update(
                    early_end=True,
                    end_reason="NO_VALID_OUTPUT",
                    failure=readj(job / "live/no_output.json"),
                    clock=readj(job / "clock.json"),
                )
            issues.append(issue)
            continue
        try:
            data = derive(
                job,
                detail / row["key"],
                row,
                last,
                meta | dict(commit=last["capture_commit"]),
            )
            data["capture_commit"] = last["capture_commit"]
            if data["early_end"]:
                issues.append(
                    dict(
                        key=row["key"],
                        scene_id=row["scene_id"],
                        state="NO_VALID_OUTPUT",
                        attempt_id=last["attempt_id"],
                        step=data["stop"]["step"],
                        docker_inspected=data["modules"]["docker_inspected"],
                        missing=["official score", "full safety"],
                    )
                )
            if data["cells"]["AR"]:
                last["failure_type"] = "driving"
            scenes.append(data)
            last["adopted"] = True
            if not data["cost_verified"]:
                issues.append(
                    dict(
                        key=row["key"],
                        scene_id=row["scene_id"],
                        state="GPU_OCCUPANCY_REVIEW",
                        attempt_id=last["attempt_id"],
                        gpu=data["gpu"],
                    )
                )
        except Exception as exc:
            guard()
            traceback.print_exc()
            issues.append(
                dict(
                    key=row["key"],
                    scene_id=row["scene_id"],
                    state="AUDIT_FAILED",
                    attempt_id=last["attempt_id"],
                    recorded_state=last["state"],
                    error=type(exc).__name__,
                    step=traceback.extract_tb(exc.__traceback__)[-2].name,
                )
            )
    guard()
    require(attempts, "Missing attempt ledger")
    run, files = payload(root, rows, scenes, attempts, meta, issues)
    complete = run["status"] == "COMPLETE"
    target = (
        root / f"{group}_441_Return.zip"
        if mode == "FORMAL"
        else run_out / f"{group}_SMOKE.zip"
    )
    if not complete:
        target = detail / f"{group}_PARTIAL.zip"
    print(run["status"], len(scenes), "/", len(rows), "issues", len(issues), flush=True)
    sha = write_zip(target, files, guard, lambda f: check(f, mode))
    guard()
    ledger.publish(
        detail / "validation.json",
        dict(
            sha256=sha,
            status=run["status"],
            mode=mode,
            group=group,
            package=target.name,
            analysis_commit=run["analysis_commit"],
            scenes=len(scenes),
            fields=183,
            verifier=digest(HERE / "check_package.py"),
            contract=digest(HERE / "verify_release.py"),
            contract_complete_check=mode == "FORMAL" and complete,
        ),
    )
    print("STATUS", run["status"], "ZIP", target.resolve(), "SHA256", sha, flush=True)
    return 0 if complete else 2
