"""Derive an anonymous exhibit from each sealed native run and publish a checked group ZIP."""

import time
import traceback
from pathlib import Path
import numpy as np

import assessment
import ledger
from a_pilot.common import readj, require, digest, safe
from a_pilot.qc_restore import read_csv
from a_pilot.native import layout
from experiment import COMMON, model_protocol
from release import HERE, SPEC, pin, head
from readback import delivered, check_source
from exporter import REASONS, payload, write_zip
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
    modules = check_source(job, group)
    steps, rpc = delivered(job, group, clock)
    m = assessment.evidence(job, out, clock, Path(asset["path"]))
    require(
        m["official"]["scene_id"] == row["scene_id"]
        and all(s["seed"] == row["seed"] + i for i, s in enumerate(steps)),
        "native identity",
    )
    issued = steps[:-1]
    cells = assessment.values(m)
    require(
        len(issued) == cells["EA"] == clock["intervals"]
        and sum(r["failed"] for r in issued) == cells["EC"],
        "control/solver count",
    )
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
    returned = readj(job / "returned.json")
    if "launcher_wall_s" in returned:
        launcher = returned["launcher_wall_s"]
        launch_basis = "monotonic.prepare_to_execute"
    else:
        require(row["mode"] == "SMOKE", "missing launcher clock")
        # Development captures predate the monotonic bracket. Keep their clock provenance explicit.
        launcher = (returned["ns"] - (job / "request.json").stat().st_mtime_ns) / 1e9
        launch_basis = "SMOKE estimate: request file mtime to returned.ns"
    require(launcher >= attempt["gpu_seconds"] > 0, "launcher evidence")
    cells.update(
        FF=max(s["peak_bytes"] for s in steps) / 2**30,
        FG=gpu_stats["peak_MiB"] / 1024,
        FZ=launcher,
        **{k: sum(d.values()) for k, d in rpc.items()},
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
    control = dict(
        delivered=len(issued),
        failed=sum(s["failed"] for s in issued),
        held=sum(s["held"] for s in issued),
        warmup=m["execution"]["prefix_controls"],
        rpc=rpc,
    )
    if group != "A":
        control.update(
            changed_parent=sum(s["winner"] != s["edge"] for s in issued),
            all_infeasible=sum(s["feasible"] == 0 for s in issued),
        )
    if group in "DE":
        control.update(
            stomp_calls=sum(s["stomp_calls"] for s in issued),
            st_calls=sum(s["st_calls"] for s in issued),
            accepted_non_parent=sum(s["method"] != "P" for s in issued),
        )
    collision = m["events"]["rollout"]
    official = dict(m["official"])
    for key in ("rollout_id", "run_uuid"):
        official[key + "_digest"] = pin(official.pop(key))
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
            score_verified=True,
            official_u=official["score"],
            recomputed_u=official["recomputed_U"],
            early_end=False,
            collision=bool(collision["collision"]),
            fault=bool(collision["fault"]),
            offroad=bool(collision["offroad"]),
            t0_us=clock["first"],
            t_plan_us=clock["planned_last"],
            T_src_us=clock["source_last"],
            t_star_us=clock["last"],
            render_us=clock["render"],
            recording_end_us=clock["recording_last"],
            source_clock=clock,
            score_end_us=steps[official["score_frames"] - 1]["t0_us"],
            actual_end_us=steps[-1]["t0_us"],
            first_control_us=issued[0]["t0_us"],
            last_control_us=issued[-1]["t0_us"],
            end_reason="common_endpoint",
            score_reason=m["score"]["end_triggers"] or ["common_endpoint"],
            score_truncated=official["score_frames"] < len(steps),
            driver_rpc_ms=[s["driver_ms"] for s in steps],
            steps=steps,
            official=official,
            denominator=m["denominator"],
            asset_version=ev["asset_version"],
            control=control,
            gpu=gpu_stats,
            configs=setup["configs"],
            overlays=setup["overlays"],
            telemetry_plot=dict(
                dashboard=setup.get("dashboard"),
                png_sha256=digest(plot) if plot.is_file() else None,
                error_file=plot_error.is_file(),
            ),
            model=ev["model"],
            timing=ev["clock"],
            launcher_basis=launch_basis,
            asl_sha256=ev["asl_sha256"],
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
                k: REASONS.get(k, "本场无有效分母")
                for k, v in cells.items()
                if v is None
            },
            full_events=m["events"],
            score_window=m["score"],
            pet=m["pet"],
            stopped=m["stopped"],
            matched=m["matched"],
            first_step=m["first_step"],
            motion=m["motion"],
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
        if last["state"] != "CAPTURED":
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
