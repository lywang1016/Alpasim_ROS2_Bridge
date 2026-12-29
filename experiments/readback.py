"""Prove input boundaries, final selection and actual controller consumption from sealed files."""

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from alpasim_utils.geometry import Trajectory, pose_from_grpc, trajectory_from_grpc
from a_pilot.common import require, readj, one, digest
from a_pilot.native import messages, payload_hash
from a_pilot.telemetry import records, quat_error
from scipy.spatial.transform import Rotation
from step_E.score_de05.independent import metrics, quality, close, plans
from release import HERE, SPEC, generation, pin, runtime_files
from step_E.online_de06.review import check_length_progress, inspect_pool


def lines(file):
    return [json.loads(line) for line in file.read_text().splitlines()]


def check_source(job, group, *, stopped=False, development=False):
    settings = readj(job / "setup/verified.json")
    inspection = job / "setup/containers.json"
    require(settings["images"] == SPEC["home_image_reference"], "image configuration")
    m = None
    if inspection.is_file():
        observed = readj(inspection)
        require(observed["images"] == settings["images"], "image provenance")
        m = observed["mounts"]
    else:
        require(stopped and development, "missing Docker inspection")
    for file, (_, sha) in settings["overlays"].items():
        key = file.split("/")[1] + "-0"
        require(
            (
                m is None
                or m[key]["/repo/" + file] == [str(job / "overlay" / file), False]
            )
            and digest(job / "overlay" / file) == sha,
            "overlay drift",
        )
    for name, sha in settings["configs"].items():
        require(digest(job / "native" / name) == sha, "config drift")
    require(settings["group"] == group, "group mismatch")
    if "dashboard" in settings:
        from deploy import DASHBOARD

        panel = job / "setup/runtime-dashboard.json"
        require(
            (m is None or m["runtime-0"]["/repo/" + DASHBOARD] == [str(panel), False])
            and digest(panel) == settings["dashboard"]["mounted"],
            "telemetry overlay",
        )
    if group == "A":
        require(
            "/opt/de03" not in m["runtime-0"] and not (job / "live").exists(),
            "unexpected planner",
        )
        return {}
    mode = "D" if group in "BD" else "E"
    require(
        settings["overlays"] == readj(HERE / "contract/overlays.json")[mode],
        "native hook byte drift",
    )
    version = generation(settings)
    unified = "final_version" in settings
    spec = runtime_files(group, version=version)
    require(
        m is None or m["runtime-0"]["/opt/de03"] == [str(job / "extension"), False],
        "extension not mounted read-only",
    )
    seen = {
        str(p.relative_to(job / "extension")): digest(p)
        for p in (job / "extension").rglob("*")
        if p.is_file()
    }
    require(
        seen == settings["extension"]
        and set(seen) == set(spec) | {"span.so", "e02.so"}
        and all(seen[k] == v for k, v in spec.items()),
        "runtime file drift",
    )
    start = readj(job / "live/start.json")
    require(generation(start) == version, "deployed method mismatch")
    done = None if stopped else readj(job / "live/complete.json")
    require(
        start["mode"] == mode
        and start["group"] == group
        and (done is None or done["session"] == start["scope"]["session"]),
        "session",
    )
    for doc in [start] if stopped else [start, done]:
        origins = doc["origins"]
        require(
            ("step_E.online_de06.selection" in origins) == unified, "selector import"
        )
        require(
            all(
                p.startswith("/opt/de03/") and p[10:] in seen for p in origins.values()
            ),
            "foreign import",
        )
        require(
            ("step_C.online_c02.source" in origins) == (mode == "E"), "future access"
        )
        require(
            {Path(p).name for p in doc["libraries"]}
            == {"layers.so", "span.so", "e02.so"},
            "kernel ABI",
        )
    scope = dict(start["scope"])
    scope["session_digest"] = pin(scope.pop("session"))
    return dict(
        modules=(start if stopped else done)["origins"],
        docker_inspected=m is not None,
        origin_phase="startup" if stopped else "completion",
        loaded=seen,
        scope=scope,
        clock=start["clock"],
        steps=len(lines(job / "live/choices.jsonl")) if stopped else done["steps"],
    )


def selector(live, g, f, sd, edge, terminal, offset):
    i = f["step"]
    path = live / f"choice_{i:03d}.npz"
    require(f["sha256"] == digest(path), "choice digest")
    with np.load(path, allow_pickle=False) as a:
        require(
            np.array_equal(a["sdk_xyz"], sd["xyz"])
            and np.array_equal(a["sdk_rot"], sd["rot"]),
            "SDK order",
        )
        require(not a["om"].any() and not a["rm"].any(), "missing world coverage")
        close(a["hit_r"], a["signed_r"] <= 0.5, "body gap")
        close(a["hit_c"], a["obs"] <= 0.5, "obstacle")
        data = {
            k: a[k]
            for k in ("obs", "road", "box_r", "box_o", "F", "V", "progress", "comfort")
        }
        data.update(box_r=a["signed_r"], box_o=a["signed_o"])
        q = quality(data, data["F"], data["V"], data["progress"], data["comfort"])
        six = metrics(data, q) | dict(Q=q, F=data["F"])
        for name, v in six.items():
            close(a[name], v, name)
        k = max(
            range(6),
            key=lambda j: (bool(six["F"][j]), six["S"][j], q[j], j == edge, -j),
        )
        require(
            k == f["winner"]
            and edge == f["edge"]
            and a["all_infeasible"] == (not six["F"].any()),
            "selection tuple",
        )
        row = dict(
            winner=k,
            feasible=int(six["F"].sum()),
            method=f["method"],
            edge=edge,
            input_end_us=f["input_end_us"],
            frames=f["frames"],
            snapshot_ms=f["build_ns"] / 1e6,
            rank_ms=(f["ready_ns"] - f["query_ns"] - f["build_ns"]) / 1e6,
            hook_ms=(f["frozen_ns"] - f["input_ns"]) / 1e6,
        )
        require(row["rank_ms"] >= 0, "timing overlap")
        if "progress_version" in f:
            row["progress_version"] = f["progress_version"]
        search = live / f"search_{i:03d}.json"
        if terminal or g in "BC":
            if "progress_version" in f:
                check_length_progress(a, f, offset)
            require(
                not search.exists() and f["method"] == (None if terminal else "P"),
                "pure selection",
            )
        else:
            meta = readj(search)
            unified = f.get("final_version") == "DE06"
            results, method = meta["results"], meta["method"]
            with np.load(live / f"tree_{i:03d}.npz", allow_pickle=False) as raw:
                tree = {
                    k: raw[k]
                    for k in raw.files
                    if "_trace_" in k
                    or (
                        unified
                        and k.endswith(
                            (
                                "_proposed",
                                "_valid",
                                "_distance",
                                "_mask",
                                "final_x",
                                "final_r",
                            )
                        )
                    )
                }
            if unified:
                audit = meta["metrics"]["DE06"]
                results = results | {"OUT": audit["old_output"]}
                method = audit["old_method"]
                row.update(inspect_pool(a, tree, meta, f, offset))
            n = plans(
                tree,
                results,
                meta["pool"],
                k,
                six,
                meta["calls"],
                meta["st_calls"],
                meta["reasons"],
                meta["gap0"],
                method,
                meta["branch"],
                meta["metrics"]["S_v2"],
            )
            require(meta["method"] == f["method"], "final source")
            if f["method"] == "NO_VALID_OUTPUT":
                require(
                    meta["results"]["OUT"] is None
                    and "OUT_x" not in a
                    and "OUT_r" not in a,
                    "unexpected substitute",
                )
            else:
                h = hashlib.sha256()
                for arr, dtype in (
                    (a["times"], "<i8"),
                    (a["OUT_x"], "<f8"),
                    (a["OUT_r"], "<f8"),
                ):
                    h.update(np.ascontiguousarray(arr, dtype=dtype).tobytes())
                require(
                    h.hexdigest() == meta["results"]["OUT"]["plan_hash"],
                    "accepted reference hash",
                )
            timings = meta["timings"]
            row.update(
                plans_checked=n,
                stomp_calls=meta["calls"],
                st_calls=meta["st_calls"],
                gate=meta["reasons"],
                stomp_ms=timings["stomp"],
                st_ms=timings["st"],
                optimizer_ms=(f["opt_end"] - f["opt_start"]) / 1e6,
            )
        if terminal or f["method"] == "NO_VALID_OUTPUT":
            return row, None, None
        return row, a["OUT_x"], a["OUT_r"]


def delivered(job, g, clock, *, stop=None):
    asl = one((job / "native").glob("rollouts/*/*/rollout.asl"), "ASL")
    trace = job / "trace"
    first = clock["first"]
    last = clock["last"] if stop is None else stop["t0_us"]
    if stop is not None:
        require(
            g in "DE"
            and first <= last < clock["last"]
            and last == first + stop["step"] * 100000,
            "failure time",
        )
    ticks = list(range(first, last + 1, 100000))
    responses = []
    requests = {}
    estimated = {}
    for msg in messages(asl):
        k = msg.WhichOneof("log_entry")
        if k == "driver_return":
            responses.append(msg.driver_return)
        if k == "driver_ego_trajectory":
            for p in msg.driver_ego_trajectory.trajectory.poses:
                estimated[int(p.timestamp_us)] = pose_from_grpc(p.pose)
        if k == "controller_request":
            t = int(msg.controller_request.state.timestamp_us)
            require(t not in requests, "duplicate controller reference")
            requests[t] = msg.controller_request
    require(
        len(responses) == len(ticks)
        and list(requests) == list(range(first - 2200000, last, 100000)),
        "reference count",
    )
    controller = job / "native/controller"
    with one(
        controller.glob("alpasim_controller_*.csv"), "control ledger"
    ).open() as fp:
        commands = {
            int(row["timestamp_us"]): [
                float(row[k]) for k in ("u_steering_angle", "u_longitudinal_actuation")
            ]
            for row in csv.DictReader(fp)
        }
    live = job / "live"
    rpc, driver, model, inputs, service = [
        records(trace, k)
        for k in ("controller_rpc", "driver_rpc", "model", "inputs", "driver_service")
    ]
    require(
        all(sorted(v) == ticks for v in (driver, model, inputs, service))
        and set(rpc) == set(requests),
        "timing coverage",
    )
    if g != "A":
        choices = lines(live / "choices.jsonl")
        require(len(choices) == len(ticks), "selection count")
        start = readj(live / "start.json")
        version = generation(start)
        offset = np.asarray(start["offset"][:3], dtype=float)
        require(
            all(generation(c) == version for c in choices),
            "mixed selector versions",
        )
        sent = lines(live / "sent.jsonl")
        done = lines(live / "done.jsonl")
        require(
            [s["t0_us"] for s in sent] == [s["t0_us"] for s in done] == list(requests),
            "controller sequence",
        )
        if g in "BD":
            obs = lines(live / "observations.jsonl")
            require(
                [r["t_us"] for r in obs]
                == list(range(first - 2000000, last + 1, 100000)),
                "history availability",
            )
    rows = []
    for i, (t, resp) in enumerate(zip(ticks, responses, strict=True)):
        terminal = t == clock["last"]
        candidates = list(resp.debug_info.sampled_trajectories)
        edge = model[t]["index"]
        require(
            len(candidates) == 6
            and candidates[edge] == resp.trajectory
            and inputs[t]["hashes"],
            "native Edge provenance",
        )
        expected = trajectory_from_grpc(resp.trajectory).transform(
            estimated[t].inverse()
        )
        with np.load(trace / f"sdk_{t}.npz", allow_pickle=False) as sd:
            require(
                sd["image_us"].shape == (22,)
                and sd["image_us"].max() <= t
                and len(set(sd["camera_ids"])) == 6
                and sd["cpu_rng"].size
                and sd["cuda_rng"].size,
                "input or RNG",
            )
            row = dict(
                t0_us=t,
                terminal=terminal,
                edge=edge,
                winner=edge,
                input_end_us=int(sd["image_us"].max()),
                exposure_sha=hashlib.sha256(sd["image_us"].tobytes()).hexdigest(),
                input_hashes=inputs[t]["hashes"],
                seed=model[t]["seed"],
                sdk_sha=digest(trace / f"sdk_{t}.npz"),
                driver_ms=driver[t]["ms"],
                model_ms=model[t]["model_ms"],
                gpu_ms=model[t]["gpu_ms"],
                service_ms=service[t]["ms"],
                peak_bytes=model[t]["peak_bytes"],
            )
            if g != "A":
                f = choices[i]
                require(
                    (f["step"], f["t0_us"], f["terminal"], f["group"])
                    == (i, t, terminal, g)
                    and f["payloads"] == [payload_hash(p) for p in candidates]
                    and f["session"] == asl.parent.name,
                    "session join",
                )
                require(
                    (f["first"], f["last"]) == (t + 100000, t + 6400000), "lookahead"
                )
                if g in "BD":
                    require(
                        f["frames"] == 21
                        and f["input_end_us"] == t
                        and obs[i + 20]["ready"] <= f["query_ns"],
                        "causal access",
                    )
                else:
                    require(
                        f["input_end_us"] == t + 6400000 <= clock["source_last"],
                        "recorded access",
                    )
                stats, x, r = selector(live, g, f, sd, edge, terminal, offset)
                require(
                    (f["method"] == "NO_VALID_OUTPUT")
                    == (stop is not None and t == last),
                    "unexpected planning failure",
                )
                row.update(stats)
        rows.append(row)
        if t == last:
            continue
        req = requests[t]
        ref = req.planned_trajectory_in_rig
        plan = trajectory_from_grpc(ref)
        require(
            np.array_equal(plan.timestamps_us, t + np.arange(65) * 100000),
            "reference time",
        )
        if g == "A":
            pos = np.linalg.norm(expected.positions - plan.positions, axis=1).max()
            rad = quat_error(expected.quaternions, plan.quaternions)
        else:
            pos = np.linalg.norm(x - plan.positions[1:], axis=1).max()
            rad = quat_error(Rotation.from_matrix(r).as_quat(), plan.quaternions[1:])
            if start.get("final_version") == "DE06":
                require(
                    np.linalg.norm(plan.positions[0]) < 0.001
                    and Rotation.from_quat(plan.quaternions[0]).magnitude() < 0.001,
                    "current pose",
                )
            require(
                sent[i + 22]["reference_hash"] == payload_hash(ref)
                and done[i + 22]["t0_us"] == t,
                "send trace",
            )
        require(max(pos, rad) < 0.001, ("selected plan not delivered", i, pos, rad))
        prior = pose_from_grpc(requests[t - 100000].state.pose)
        current = pose_from_grpc(req.state.pose)
        tr = Trajectory.from_poses(
            np.array([t - 100000, t], np.uint64), [prior, current]
        )
        actual = plan.transform(tr.last_pose.inverse() @ tr.interpolate_pose(t))
        with np.load(controller / f"mpc_{t}.npz", allow_pickle=False) as tap:
            require(
                np.array_equal(actual.positions, tap["xyz"])
                and np.array_equal(actual.quaternions, tap["quat"])
                and np.array_equal(actual.timestamps_us, tap["us"]),
                "MPC tap differs",
            )
            status = tap["status"].item()
            failed = status.startswith("failed:")
            held = (
                failed
                and tap["command"].item() == "None"
                and commands[t] == commands[t + 100000]
            )
            require(
                failed == bool(rpc[t]["fallback"]) and (not failed or held),
                "solver evidence",
            )
            if g != "A":
                require(failed == bool(done[i + 22]["n_fail"]), "solver counts")
            row.update(
                reference_hash=payload_hash(ref),
                gap_m=float(pos),
                gap_rad=float(rad),
                exact_mpc=True,
                status=status,
                failed=failed,
                held=held,
                command=commands[t + 100000],
                prior_command=commands[t] if failed else None,
                mpc_ms=int(tap["exit"] - tap["enter"]) / 1e6,
                controller_ms=rpc[t]["ms"],
                request_to_cmd_ms=(rpc[t]["end_ns"] - driver[t]["start_ns"]) / 1e6,
            )
    events = {
        k: {
            kind: sum(bool(r[key]) for t, r in data.items() if t >= first)
            for kind, data in (("driver", driver), ("controller", rpc))
        }
        for k, key in (("FW", "timeout"), ("FX", "error"), ("FY", "fallback"))
    }
    return rows, events
