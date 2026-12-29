"""Read back a completed session without consulting online outputs for scoring inputs."""

import sys
import os
import subprocess
from pathlib import Path
from step_E.stomp_e01.layers import Map
from step_E.st_e02.planner import plan_hash
from step_D.online_de03.entry import select_d
from step_C.online_c02.navigation import polylines
from step_C.online_c02.datasets import stream as rpc_stream
from step_B.online_b02.binding import new_session
from step_B.online_b02.readback import frames, verify_frames
from step_C.online_c02.datasets import SESSIONS, costs as native_costs
from step_C.online_c02.local import a_job, config
from .entry import select_e
from .proof import seal, physics, transition, cache
from .recheck import recompute
from .reference import local_arrays


from a_pilot.native import payload_hash as digest
from alpasim_utils.geometry import trajectory_from_grpc
from scipy.spatial.transform import Rotation

from step_C.online_c02.history import compare
from step_C.online_c02.local import (
    DT_US,
    F,
    G,
    P,
    get_source,
    json,
    layout,
    load,
    manifest,
    meta_for,
    np,
    pose,
    pose_from_grpc,
    read,
    read_actors,
    require,
    rows,
    save,
    sha,
    write,
)
from step_C.online_c02.source import errors
from step_C.online_c02.validate import indexed, job_for, lines, parsed, ref_errors
from step_C.online_c02.world import RearAxle


def check(label, stop=None):
    from step_D.online_de05.protocol import MODE
    from readback import node, pure_choice
    group, run = label.split("-")
    mode = MODE[group]
    job = job_for(label) if stop is None else stop.job
    print("SEAL", label, flush=True)
    if stop is None:
        seal(job, mode)
    dest = P / "reviews" / label if stop is None else stop.dest
    dest.mkdir(parents=True, exist_ok=True)
    kit = Path(os.environ["KIT"])
    scene = read(G / "history/scenes.json")[run]
    seed = read(job / "request.json")["seed"]
    require(str(seed) == scene["actual_seed"], "scene seed")
    live = job / "live"
    trace = job / "trace"
    prior = a_job(run)
    if stop is None:
        old = read(prior / "trace/evidence.json")
        evidence = read(trace / "evidence.json")
        require(all(old[k] == evidence[k] for k in SESSIONS), "native evidence drift")

    def config_for(root):
        cfg = config(root / "native/generated-user-config-0.yaml")
        cfg.pop("max_rollout_retries")
        return cfg

    require(config_for(prior) == config_for(job), "runtime config")
    clock, objects, vm, info = get_source(run)
    env = meta_for(job, clock, objects, vm, info)
    session = env.scope.session
    header = read(live / "start.json")
    require(
        header["clock"] == manifest(clock)
        and header["scope"] == vars(env.scope)
        and header["mode"] == mode and header["group"] == group and header["score_version"]=="S_v2_DE05",
        "scope",
    )
    extent = clock if stop is None else stop.extent(clock)
    stream, size, off = frames(job, env.scope, extent)
    np.testing.assert_array_equal(header["size"], size)
    np.testing.assert_array_equal(header["offset"], off)
    edge_lines, split = polylines([v.polyline for v in vm.road_edges])
    lane, _ = polylines([v.center for v in vm.lanes])
    static = (Map(edge_lines, split, lane, vm.extent), np.asarray(size), off[:3])
    observed = []
    if mode == "D":
        observed = verify_frames(job, mode, run, env.scope, clock, stream)
        planner = new_session(env.scope, clock, "B", vm, size, off)
        for frame in stream.values():
            if frame.t_us < clock.first:
                planner.observe(frame)
    else:
        require(
            header["world_sha"] == env.signature
            and header["actors"]
            == json.loads(json.dumps(env.source.catalog, default=lambda v: v.item())),
            "recorded traffic",
        )
    prefix = []
    prefix_inputs = {}
    comparisons = []
    history_path = G / "history" / (run + ".json")
    pre = read(history_path)
    require(
        all(info[k] == v for k, v in pre.items() if k in info),
        "precommitted clock or asset",
    )
    info.update(
        world_sha=env.signature, static=sum(v["static"] for v in env.source.catalog)
    )
    require(
        info["world_sha"] == pre["world_sha"] and info["clip"] == scene["clip"],
        "traffic or scene",
    )
    tracks, exists = read_actors(job, clock, env.world.keys)
    require(np.array_equal(exists, np.arange(len(exists)) < extent.nodes), "ASL extent")
    reference = load(F / "cache" / (run + ".npz"))
    # Historical actors are a second witness for the 64 post-cutoff traffic samples.
    require(
        np.array_equal(
            reference["actors"][: extent.nodes], tracks[: extent.nodes], equal_nan=True
        ),
        "recorded replay not fixed",
    )
    pmax, rmax = errors(env.world._series, reference["actors"][1:])
    require(max(pmax, rmax) < 0.001, "source until end")
    rec, offset = parsed(job)
    seq = lines(live / "choices.jsonl")
    (log,) = trace.glob("model-*.jsonl")
    model = indexed(lines(log))
    sent = indexed(lines(live / "sent.jsonl"))
    done = indexed(lines(live / "done.jsonl"))
    ctrl_dir = job / "native/controller"
    ctrl = rows(ctrl_dir / f"alpasim_controller_{session}.csv")
    state = {int(x["timestamp_us"]): x for x in ctrl}
    times = set(range(clock.first, extent.last + 1, DT_US))
    if stop is not None:
        seq.append(stop.driver(model, session, len(seq)))
    require(
        len(seq) == extent.nodes
        and model.keys() == times == {t for t, r in rec.items() if "response" in r},
        "driver coverage",
    )
    require(
        sent.keys()
        == done.keys()
        == set(range(info["render"], extent.last, DT_US))
        == {t for t, r in rec.items() if "ctrl" in r},
        "controller coverage",
    )
    require(
        len(ctrl) == len(state) and times <= state.keys() and max(state) == extent.last,
        "state ledger",
    )
    choices = []
    score = []
    geom = []
    replay = []
    controls = []
    slots = physics(job, extent, rec)
    driver = rpc_stream(job, "driver_rpc")
    rpc = rpc_stream(job, "controller_rpc")
    require(
        driver.keys() == times
        and rpc.keys() == sent.keys()
        and all(not (z["timeout"] or z["error"]) for z in [*driver.values(), *rpc.values()])
        and all(not z["fallback"] for z in driver.values())
        and all(
            z["fallback"] == bool(done[t]["n_fail"])
            and done[t]["n_fail"] == rec[t + DT_US]["end"].solver_stats.failed_solve_count
            and (not z["fallback"] or t in times)
            for t, z in rpc.items()
        ),
        "RPC stream",
    )
    caches = cache(job, seq, rec, model)
    pilot, plans, diag, compact, costs = [], [], [], [], []
    print("REPLAY", label, flush=True)
    previous = 0
    for i, f in enumerate(seq if stop is None else seq[:-1]):
        t = clock.first + i * DT_US
        key = dict(group=group, run=run, session=session, step=i, t0_us=t)
        last = t == clock.last
        require(
            f["t0_us"] == t
            and f["session"] == session
            and f["step"] == i
            and f["terminal"] == last,
            "live order",
        )
        path = live / f"choice_{i:03d}.npz"
        require(sha(path) == f["sha256"], "choice digest")
        stored = load(path)
        s = rec[t]
        m = model[t]
        edge = m["index"]
        require(
            m["seed"] == seed + i
            and m["model_end_ns"] <= driver[t]["end_ns"] <= f["input_ns"],
            "seed or order",
        )
        response = s["response"]
        sample = response.debug_info.sampled_trajectories
        require(
            not m["fallback"]
            and len(sample) == 6
            and f["payloads"] == list(map(digest, sample))
            and sample[edge] == response.trajectory
            and f["edge"] == edge
            and digest(response.trajectory) == f["edge_hash"],
            "Edge",
        )
        require(
            max(s[k + "_order"] for k in ["sensed", "route", "end"])
            < s["request_order"]
            < s["response_order"],
            "order",
        )
        est, v = s["sensed"]
        inp = np.array(
            [
                v,
                float(state[t]["front_steering_angle"]),
                float(state[t]["acceleration"]),
            ]
        )
        require(
            abs(
                s["end"].states[-1].dynamic_state.linear_velocity.x
                - float(state[t]["vx"])
            )
            < 1e-4,
            "actuator",
        )
        est_m, est_rad = errors(pose(est)[None], stored["est"][None])
        require(
            np.array_equal(stored["control"], inp)
            and np.array_equal(s["route"], stored["route"], equal_nan=True)
            and max(est_m, est_rad) < 0.001,
            "online inputs",
        )
        rig = stored["rig"]
        np.testing.assert_array_equal(rig, f["rig"])
        if not last:
            rq = s["ctrl"]
            require(
                s["response_order"] < s["ctrl_order"]
                and rq.future_time_us == t + DT_US
                and rq.session_uuid == session,
                "ASL send order",
            )
            require(
                np.array_equal(rig, pose(pose_from_grpc(rq.state.pose)))
                and int(rq.coerce_dynamic_state) == int(i == 0),
                "current rig/handover",
            )
        body = rig.copy()
        body[:3] += Rotation.from_quat(rig[3:]).apply(offset.vec3)
        body_gap, body_ang = errors(body[None], s["body"][None])
        require(max(body_gap, body_ang) < 0.001, ("actor EGO", i, body_gap, body_ang))
        sdk = load(trace / f"sdk_{t}.npz")
        xyz = sdk["xyz"].astype(float)
        rot = sdk["rot"].astype(float)
        require(
            np.array_equal(xyz, stored["sdk_xyz"])
            and np.array_equal(rot, stored["sdk_rot"]),
            "SDK",
        )
        stamps = t + DT_US * np.arange(65)
        require(f["first"] == stamps[1] and f["last"] == stamps[-1], "query times")
        wire = []
        for k, a in enumerate(sample):
            tr = trajectory_from_grpc(a).transform(est.inverse())
            require(np.array_equal(tr.timestamps_us, stamps), "SDK timestamps")
            wire.append(
                ref_errors(
                    tr.positions,
                    tr.quaternions,
                    np.vstack([np.zeros(3), xyz[k]]),
                    Rotation.from_matrix(np.concatenate([np.eye(3)[None], rot[k]])),
                )
            )
        require(np.max(wire) < 0.001, "SDK wire precision")
        # Nonterminal rig is independently supplied by the controller request.
        # Terminal wire pose is checked above against the ASL EGO centre.
        rx = rig if last else pose(pose_from_grpc(s["ctrl"].state.pose))
        ax = RearAxle(env.scope, t, rx)
        inputs = (ax, xyz, rot, edge, *inp, s["route"])
        obs = {}
        if mode == "D":
            obs = observed[i + 20]
            require(
                obs["written"] < f["input_ns"]
                and s["body_order"] < s["request_order"]
                and (not i or previous < obs["begin"]),
                "commit vs selection",
            )
            planner.observe(stream[t])
            prefix_inputs[t] = inputs
            sel = select_d(planner, *inputs)
            obs.update(
                single=int(np.sum(stored["counts"] == 1)),
                full=int(np.sum(stored["counts"] == 21)),
                commit_before_choose_ms=(f["input_ns"] - obs["written"]) / 1e6,
            )
            np.testing.assert_array_equal(sel.forecast.observations, stored["counts"])
            np.testing.assert_array_equal(sel.forecast.velocity_xy, stored["vel"])
            require(
                f["input_end_us"] == obs["t_us"] == t and f["frames"] == 21,
                "committed time",
            )
        else:
            sel = select_e(env, *inputs)
            require(f["input_end_us"] == t + 6400000, "source time")
        pick, sc, ctx, out = sel.winner, sel.scores, sel.progress, sel.query
        for k, v in dict(
            keys=np.asarray(sel.future.keys),
            sizes=sel.future.sizes,
            ch=sel.future.channels,
            times=sel.future.times,
            poses=sel.future.poses,
        ).items():
            np.testing.assert_array_equal(stored[k], v, err_msg=k)
        require(f["parent_hash"] == digest(sample[pick]), "parent hash")
        row = dict(
            **key,
            asset_sha=info["asset_sha"],
            actual_seed=seed,
            future_end_us=int(sel.future.times[-1]),
            input_end_us=f["input_end_us"],
            terminal=int(last),
            issued=int(not last),
            edge_idx=edge,
            parent_idx=pick,
            stomp_calls=0,
            st_calls=0,
        )
        extra = node(key, sel, static, stored, f, live)
        row.update(extra)
        pilot.append(row)
        timing = dict(
            **key,
            terminal=int(last),
            edge_ms=m["model_ms"],
            driver_ms=driver[t]["ms"],
            snapshot_ms=f["build_ns"] / 1e6,
            score_ms=(f["ready_ns"] - f["query_ns"] - f["build_ns"]) / 1e6,
            hook_ms=(f["frozen_ns"] - f["input_ns"]) / 1e6,
            obs_ms=obs.get("observation_ms"),
            diagnostic_ms=(f["frozen_ns"] - driver[t]["start_ns"]) / 1e6
            if last
            else None,
            peak_bytes=m["peak_bytes"],
            rss_kib=f["rss_kib"],
        )
        costs.append(timing)
        if last:
            require(
                f["method"] is None
                and f["original_idx"] is None
                and not (live / f"search_{i:03d}.json").exists()
                and "OUT_x" not in stored
                and not (ctrl_dir / f"mpc_{t}.npz").exists(),
                "terminal action",
            )
        else:
            gate, details, items, elapsed, dec = (pure_choice if group in "BC" else recompute)(
                key, sel, static, stream[t], stored, f, live
            )
            row.update(gate)
            diag.append(details)
            plans.extend(items)
            timing.update({k + "_ms": v for k, v in elapsed.items()})
            require(
                f["original_idx"] == (pick if dec.method == "P" else None),
                "invented index",
            )
        # After sealing, check actual non-ego traffic at all supported timestamps.
        snap = env.world.snapshot(RearAxle(env.scope, t, rx))
        p, a = errors(snap.poses, reference["actors"][i + 1 : i + 65])
        n = min(64, extent.intervals - i)
        if n:
            b, h = errors(snap.poses[:n], tracks[i + 1 : i + 1 + n])
            require(max(b, h) < 0.001, "same session poses")
        best, cs, _, truth = env.choose(snap, xyz, rot, edge, *inp, s["route"])
        layer = truth["layers"]
        np.testing.assert_array_equal(layer["road"], stored["road"])
        for k in range(6):

            def target(tick):
                if not tick:
                    return None
                oid = int(layer["obs_id"][k, tick - 1])
                require(oid >= 0, "missing oracle ID")
                return env.world.keys[oid]

            bt = int(sc.first_collision_tick[k])
            ct = int(cs.first_collision_tick[k])
            threshold = np.flatnonzero(layer["obs"][k] <= 0)
            raw = int(threshold[0] + 1) if len(threshold) else 0
            comparisons.append(
                dict(
                    **key,
                    k=k,
                    edge_idx=edge,
                    b_idx=pick,
                    oracle_idx=best,
                    b_first=bt,
                    b_target=stored["keys"][stored["obs_id"][k, bt - 1]]
                    if bt
                    else None,
                    recorded_first=ct,
                    recorded_target=target(ct),
                    recorded_raw=raw,
                    raw_target=target(raw),
                    recorded_min=layer["obs"][k].min(),
                    recorded_S=cs.s[k],
                    recorded_Q=cs.q[k],
                    forecast_min=stored["obs"][k].min(),
                )
            )

        checks = compare(sc, out["layers"], stored, stored)
        for name in ("box_o", "box_r"):
            checks[name + "_max"] = float(
                np.abs(stored[name] - out["layers"][name]).max()
            )
        checks["attribution_diff"] = sum(
            np.count_nonzero(stored[k] != out["layers"][k])
            for k in (
                "obs_id",
                "road_id",
                "box_edge",
                "box_who",
                "center_cross",
                "suspect_outside",
            )
        )
        require(
            max(checks.values()) < 1e-8
            and max(p, a) < 0.001
            and pick == f["winner"]
            and ctx.available == f["progress_ok"],
            (key, checks),
        )
        require(
            previous
            < m["model_end_ns"]
            < f["input_ns"]
            <= f["query_ns"]
            < f["ready_ns"]
            < f["frozen_ns"],
            "freeze order",
        )
        replay.append(
            key
            | dict(
                status="verified",
                available_frames=64,
                original=edge,
                winner=pick,
                reference=f["winner"],
                **checks,
            )
        )
        relative = np.linalg.norm(reference["rig"][i, :3] - rig[:3])
        proj = snap.projected_boxes()
        mask = np.isfinite(snap.poses[..., 0])
        alt = Rotation.from_quat(rig[3:]).inv().apply(snap.poses[mask][:, :3] - rig[:3])
        check_error = np.linalg.norm(alt - proj["center"], axis=1).max(initial=0)
        require(check_error < 1e-8, "rig projection")
        geom.append(
            key
            | dict(
                query_frames=64,
                asl_frames=n,
                source_only=64 - n,
                missing=0,
                boxes=mask.sum(),
                max_pos_m=p,
                max_rot_rad=a,
                est_m=est_m,
                est_rad=est_rad,
                EGO_center_m=body_gap,
                EGO_angle_rad=body_ang,
                rig_A_m=relative,
                project_m=check_error,
                wire_m=max(z[0] for z in wire),
                wire_rad=max(z[1] for z in wire),
                **out["meta"],
            )
        )
        for k in range(6):
            z = {
                name: stored[name][k].item()
                for name in (
                    "S",
                    "Q",
                    "F",
                    "V",
                    "safety",
                    "progress",
                    "comfort",
                    "advance",
                    "first_c", "first_r", "ticks_c", "ticks_r",
                    "peak_c_m", "peak_r_m", "integral_c_m_sec", "integral_r_m_sec",
                    "risk_c", "risk_r",
                )
            }
            for name in ("obs", "road"):
                arr = stored[name][k]
                z[name + "_min"] = arr.min()
                z[name + "_raw"] = int(arr.min() == 0)
                z[name + "_halo"] = int(arr.min() <= 0.5)
            z["road_halo_grid"] = z["road_halo"]
            z["road_halo_geom"] = int(stored["signed_r"][k].min() <= 0.5)
            z["road_halo"] = z["road_halo_geom"]
            for name in ("box_o", "box_r"):
                z[name + "_min"] = stored[name][k].min()
                z[name + "_raw"] = int(z[name + "_min"] == 0)
            z["outside_proxy"] = int(stored["suspect_outside"][k].any())
            score.append(
                key
                | dict(
                    k=k,
                    edge=int(k == edge),
                    win=int(k == pick),
                    issued=int(k == f["original_idx"]),
                    sdk_hash=plan_hash(sel.future.times, xyz[k], rot[k]),
                    wire_hash=f["payloads"][k],
                    wire_m=wire[k][0],
                    wire_rad=wire[k][1],
                    **z,
                )
            )
        picks = score[-6:]
        choices.append(
            key
            | {
                k: f[k]
                for k in [
                    "terminal",
                    "edge",
                    "winner",
                    "original_idx",
                    "method",
                    "frames",
                    "first",
                    "last",
                    "progress_ok",
                    "p_ref",
                    "input_ns",
                    "query_ns",
                    "ready_ns",
                    "frozen_ns",
                    "rss_kib",
                    "sha256",
                    "edge_hash",
                    "parent_hash",
                ]
            }
            | dict(
                seed=m["seed"],
                driver_start_ns=driver[t]["start_ns"],
                driver_end_ns=driver[t]["end_ns"],
                driver_ms=driver[t]["ms"],
                sdk_sha256=sha(trace / f"sdk_{t}.npz"),
                model_end_ns=m["model_end_ns"],
                model_ms=m["model_ms"],
                gpu_ms=m["gpu_ms"],
                v0=inp[0],
                delta0=inp[1],
                a0=inp[2],
                x=rig[0],
                y=rig[1],
                z=rig[2],
                qx=rig[3],
                qy=rig[4],
                qz=rig[5],
                qw=rig[6],
                route_n=np.isfinite(s["route"]).all(axis=1).sum(),
                issues="|".join(f["issues"]),
                query_score_ms=(f["ready_ns"] - f["query_ns"]) / 1e6,
                observation_ms=obs.get("observation_ms"),
                observation_write_ms=obs.get("observation_write_ms"),
                evidence_ms=(f["frozen_ns"] - f["prepared"]) / 1e6,
                observed_through_us=f["input_end_us"],
                hook_ms=(f["frozen_ns"] - f["input_ns"]) / 1e6,
                all_risky=int(all(v["obs_halo"] or v["road_halo"] for v in picks)),
                **{f"S{k}": picks[k]["S"] for k in range(6)},
            )
        )
        if last:
            controls.append(key | dict(terminal=True))
            continue
        send = sent[t]
        end = done[t]
        tap = load(ctrl_dir / f"mpc_{t}.npz")
        require(
            send["session"] == end["session"] == session
            and send["future_us"] == end["future_us"] == t + DT_US
            and f["frozen_ns"]
            < send["send_ns"]
            <= int(tap["enter"])
            < int(tap["exit"])
            <= end["done_ns"],
            "MPC causality",
        )
        previous = end["done_ns"]
        ref = trajectory_from_grpc(rq.planned_trajectory_in_rig)
        require(
            send["reference_hash"] == digest(rq.planned_trajectory_in_rig)
            and np.array_equal(stamps, ref.timestamps_us)
            and np.array_equal(tap["us"], stamps),
            "sent ref clock",
        )
        tgt = ref_errors(
            tap["xyz"], tap["quat"], ref.positions, Rotation.from_quat(ref.quaternions)
        )
        match = [
            ref_errors(
                tap["xyz"][1:], tap["quat"][1:], xyz[k], Rotation.from_matrix(rot[k])
            )
            for k in range(6)
        ]
        expected = local_arrays(t, stamps[1:], dec.vectors, dec.output["plan_hash"])
        out_ref = ref_errors(
            ref.positions, ref.quaternions, expected[1], Rotation.from_quat(expected[2])
        )
        out_tap = ref_errors(
            tap["xyz"], tap["quat"], expected[1], Rotation.from_quat(expected[2])
        )
        max_pos, max_rot = np.max([tgt, out_ref, out_tap], axis=0)
        require(
            max(max_pos, max_rot) < 0.001 and int(tap["stamp"]) == t,
            (i, "MPC reference", tgt, out_ref, out_tap),
        )
        post = state[t + DT_US]
        # The controller RPC flag mirrors failed_solve_count, including a held command.
        require(
            bool(end["n_fail"]) == str(tap["status"].item()).startswith("failed:"),
            ("solver ledger", t),
        )
        if end["n_fail"]:
            require(
                end["n_fail"] == 1 and tap["command"].item() == "None"
                and all(state[t][k] == post[k] for k in
                        ("u_steering_angle", "u_longitudinal_actuation")),
                ("unverified controller hold", t),
            )
        nxt = np.array(seq[i + 1]["rig"])
        handover = transition(s, rec[t + DT_US], slots[t], offset, post, nxt, t)
        err = (
            Rotation.from_quat(rig[3:]).inv().apply(nxt[:3] - rig[:3]) - expected[1][1]
        )
        row.update(
            n_request=len(ref.timestamps_us),
            n_mpc=len(tap["us"]),
            ref_first_us=int(ref.timestamps_us[0]),
            ref_last_us=int(ref.timestamps_us[-1]),
            max_pos_m=max_pos,
            max_rot_rad=max_rot,
            next_t_us=int(post["timestamp_us"]),
        )
        require(
            send["send_ns"]
            <= rpc[t]["start_ns"]
            <= int(tap["enter"])
            < int(tap["exit"])
            <= rpc[t]["end_ns"]
            <= end["done_ns"],
            "RPC bounds",
        )
        timing.update(
            optimizer_ms=gate["optimizer_ms"],
            prepare_ms=(f["prepared"] - f["opt_end"]) / 1e6,
            evidence_ms=(f["frozen_ns"] - f["prepared"]) / 1e6,
            dispatch_ms=(send["send_ns"] - f["frozen_ns"]) / 1e6,
            mpc_ms=(int(tap["exit"]) - int(tap["enter"])) / 1e6,
            rpc_ms=rpc[t]["ms"],
            request_to_cmd_ms=(rpc[t]["end_ns"] - driver[t]["start_ns"]) / 1e6,
            cycle_ms=(driver[t + DT_US]["start_ns"] - driver[t]["start_ns"]) / 1e6,
            chain_ms=(end["done_ns"] - driver[t]["start_ns"]) / 1e6,
            input_ms=(f["query_ns"] - f["input_ns"]) / 1e6,
        )
        compact.append(
            dict(
                t=expected[0],
                req_t=ref.timestamps_us,
                mpc_t=tap["us"],
                req_x=ref.positions,
                req_q=ref.quaternions,
                mpc_x=tap["xyz"],
                mpc_q=tap["quat"],
                prestate=tap["state"],
                out_x=stored["OUT_x"],
                out_r=stored["OUT_r"],
                s=stored["OUT_s"],
                v=stored["OUT_v"],
                a=stored["OUT_a"],
                rig=rig,
                nxt=nxt,
            )
        )
        controls.append(
            key
            | dict(
                terminal=False,
                method=dec.method,
                parent=pick,
                original_idx=f["original_idx"],
                request_hash=digest(rq),
                mpc_hash=sha(ctrl_dir / f"mpc_{t}.npz"),
                mpc_command=tap["command"].item(),
                mpc_vs_out_m=out_tap[0],
                mpc_vs_out_rad=out_tap[1],
                request_vs_out_m=out_ref[0],
                request_vs_out_rad=out_ref[1],
                **handover,
                reference_hash=send["reference_hash"],
                send_ns=send["send_ns"],
                enter_ns=int(tap["enter"]),
                exit_ns=int(tap["exit"]),
                done_ns=end["done_ns"],
                status=tap["status"].item(),
                failed=end["n_fail"],
                controller_ms=(end["done_ns"] - send["send_ns"]) / 1e6,
                solve_ms=(tap["exit"] - tap["enter"]) / 1e6,
                issue_ms=(send["send_ns"] - f["input_ns"]) / 1e6,
                mpc_vs_request_m=tgt[0],
                mpc_vs_request_rad=tgt[1],
                mpc_vs_parent_m=match[pick][0],
                mpc_vs_parent_rad=match[pick][1],
                mpc_vs_edge_m=match[edge][0],
                mpc_vs_edge_rad=match[edge][1],
                steer=post["u_steering_angle"],
                act=post["u_longitudinal_actuation"],
                steer_state=post["front_steering_angle"],
                acceleration=post["acceleration"],
                next_vx=post["vx"],
                next_x=nxt[0],
                next_y=nxt[1],
                next_z=nxt[2],
                first_track_xy_m=np.linalg.norm(err[:2]),
            )
        )
    if mode == "D":
        if stop is None:
            planner.verify_complete()
        last_check = extent.intervals - int(stop is not None)
        for position in (0, last_check // 2, last_check):
            prefix.append(
                verify_prefix(
                    position,
                    stream,
                    env.scope,
                    clock,
                    vm,
                    size,
                    off,
                    static,
                    prefix_inputs,
                    pilot,
                )
            )
    if stop is not None:
        cost = stop.replay(
            planner,
            stream,
            state,
            rec,
            offset,
            static,
            model,
            driver,
            rpc,
            pilot,
            choices,
            score,
            costs,
            controls,
            observed,
            previous,
            env,
        )
    else:
        cost = native_costs(
            dict(group=group, label=label, run=run, session=session),
            job,
            choices,
            controls,
            layout(job / "native"),
            model,
            driver,
            rpc,
        )
    if (job / "recovery/support.json").exists():
        extra = job / "recovery"
        receipt = read(extra / "support.json")
        require(
            read(extra / "runtime_exit.json")["exit"] == 0
            and receipt["runtime_restarts"] == 0
            and receipt["control_retry"] is False,
            "runtime continuity",
        )
        gpu = np.concatenate(
            [
                np.loadtxt(folder / "gpu.csv", delimiter=",", ndmin=2)
                for folder in (job, extra)
            ]
        )
        with (extra / "occupancy.csv").open() as f:
            import csv

            lost = list(
                csv.DictReader(f, fieldnames=list(rows(job / "occupancy.csv")[0]))
            )
        all_audits = rows(job / "occupancy.csv") + lost
        cost.update(
            gpu_samples=len(gpu),
            gpu_used_peak_MiB=gpu[:, 0].max(),
            gpu_busy_mean_pct=gpu[:, 1].mean(),
            gpu_external_max_MiB=max(float(v["external_mib"]) for v in all_audits),
            gpu_unresolved=max(int(v["unresolved"]) for v in all_audits),
            gpu_sampling_break_s=receipt["sampler_gap_s"],
            wall_source=receipt["wall_source"],
        )
    write(dest / "resources.csv", [cost])
    with (dest / "native.npz").open("wb") as f:
        np.savez_compressed(
            f, **{k: np.stack([a[k] for a in compact]) for k in compact[0]}
        )
    fields = (kit / "protocol/pilot_header.csv").read_text().strip().split(",")
    fields.extend(k for k in pilot[0] if k not in fields)
    write(dest / "pilot.csv", pilot, fields)
    for name, rs in [
        ("observations", observed),
        ("prefix_checks", prefix),
        ("recorded", comparisons),
        ("choices", choices),
        ("controls", controls),
        ("scores", score),
        ("geometry", geom),
        ("replay_check", replay),
        ("plans", plans),
        ("optimizer", diag),
        ("costs", costs),
        ("cache", caches),
    ]:
        if rs:
            write(dest / (name + ".csv"), rs)
    if stop is not None:
        return stop.finish(
            dest,
            pilot,
            controls,
            prefix,
            observed,
            rec,
            offset,
            slots,
            env,
            geom,
            pmax,
            rmax,
            choices,
        )
    audit = subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).with_name("check_de04.py")),
            str(dest / "pilot.csv"),
            "--only",
            label,
        ],
        text=True,
    )
    switches = [a["step"] for a in choices[:-1] if a["edge"] != a["winner"]]
    proof = dict(
        label=label,
        status="PASS",
        seal=read(job / "finished.json")["seal"],
        obs_frames=len(observed),
        prefixes=len(prefix),
        max_world_pos_m=pmax,
        max_world_angle=rmax,
        session=session,
        run=run,
        world_sha=env.signature,
        clock=manifest(clock),
        job=job,
        asl_sha=sha(layout(job / "native")["asl"]),
        nodes=len(seq),
        intervals=len(controls) - 1,
        proposals=len(switches),
        first_switch=switches[0] if switches else None,
        issued=sum(a["original_idx"] != a["edge"] for a in choices[:-1]),
        max_ref_m=max(z["max_pos_m"] for z in pilot[:-1]),
        max_ref_rad=max(z["max_rot_rad"] for z in pilot[:-1]),
        max_rig_A_m=max(z["rig_A_m"] for z in geom),
        failures=sum(z["failed"] for z in controls[:-1]),
        progress_missing=sum(not x["progress_ok"] for x in choices),
        pilot=json.loads(audit),
    )
    save(dest / "gate.json", proof)
    print(json.dumps(proof, default=str), flush=True)


def verify_prefix(stop, stream, scope, clock, vm, size, off, static, inputs, pilot):
    from .r27 import R27

    env = new_session(scope, clock, "B", vm, size, off)
    now = clock.first + stop * DT_US
    for t, f in stream.items():
        if t > now:
            break
        env.observe(f)
        if t >= clock.first:
            sel = select_d(env, *inputs[t])
    row = pilot[stop]
    require(sel.winner == row["parent_idx"] and sel.t0 == now, "prefix parent")
    record = dict(
        run=row["run"],
        session=scope.session,
        step=stop,
        latest_us=now,
        winner=sel.winner,
        frames=stop + 21,
    )
    if sel.terminal:
        env.verify_complete()
    else:
        if row["group"]=="B":
            record["out_hash"]=plan_hash(sel.future.times,sel.xyz[sel.winner],sel.rot[sel.winner])
            require(record["out_hash"]==row["out_hash"],"suffix affected B")
            return record
        st = [a for a in stream[now].boxes if a.channel == 3]
        solver = R27(
            row["run"],
            stop,
            np.array([a.pose for a in st]).reshape(-1, 7),
            np.array([a.size for a in st]).reshape(-1, 3),
        )
        cmd, _ = sel.optimize(static, solver)
        require(cmd.output["plan_hash"] == row["out_hash"], "suffix affected OUT")
        record["out_hash"] = cmd.output["plan_hash"]
    return record


if __name__ == "__main__":
    check(sys.argv[1])
