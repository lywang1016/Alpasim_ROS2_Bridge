"""Read back a completed session without consulting online outputs for scoring inputs."""

import sys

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

from .binding import new_session
from .readback import compare_choice, frames, prefixes, seal, verify_frames


def check(label):
    mode, run = label.split("-")
    job = job_for(label)
    seal(job)
    live = job / "live"
    trace = job / "trace"
    clock, objects, vm, info = get_source(run)
    env = meta_for(job, clock, objects, vm, info)
    session = env.scope.session
    header = read(live / "start.json")
    require(
        header["clock"] == manifest(clock)
        and header["scope"] == vars(env.scope)
        and header["mode"] == mode,
        "scope",
    )
    stream, size, off = frames(job, env.scope, clock)
    np.testing.assert_array_equal(header["size"], size)
    np.testing.assert_array_equal(header["offset"], off)
    observed = verify_frames(job, mode, run, env.scope, clock, stream)
    planner = new_session(env.scope, clock, mode, vm, size, off)
    for frame in stream.values():
        if frame.t_us < clock.first:
            planner.observe(frame)
    prefix_inputs = {}
    comparisons = []
    history_path = G / "history" / (run + ".json")
    pre = read(history_path)
    require(all(info[k] == v for k, v in pre.items() if k in info), "precommitted clock or asset")
    info.update(world_sha=env.signature, static=sum(v["static"] for v in env.source.catalog))
    save(history_path, info)
    tracks, exists = read_actors(job, clock, env.world.keys)
    require(np.array_equal(exists, np.arange(len(exists)) < clock.nodes), "ASL extent")
    reference = load(F / "cache" / (run + ".npz"))
    # Historical actors are a second witness for the 64 post-cutoff traffic samples.
    require(
        np.array_equal(reference["actors"][: clock.nodes], tracks[: clock.nodes], equal_nan=True),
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
    times = set(range(clock.first, clock.last + 1, DT_US))
    require(
        len(seq) == clock.nodes
        and model.keys() == times == {t for t, r in rec.items() if "response" in r},
        "driver coverage",
    )
    require(
        sent.keys()
        == done.keys()
        == set(range(info["render"], clock.last, DT_US))
        == {t for t, r in rec.items() if "ctrl" in r},
        "controller coverage",
    )
    require(
        len(ctrl) == len(state) and times <= state.keys() and max(state) == clock.last,
        "state ledger",
    )
    choices = []
    score = []
    geom = []
    replay = []
    controls = []
    previous = 0
    for i, f in enumerate(seq):
        t = clock.first + i * DT_US
        key = dict(group=mode, run=run, session=session, step=i, t0_us=t)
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
            [v, float(state[t]["front_steering_angle"]), float(state[t]["acceleration"])]
        )
        require(
            abs(s["end"].states[-1].dynamic_state.linear_velocity.x - float(state[t]["vx"])) < 1e-4,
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
            np.array_equal(xyz, stored["sdk_xyz"]) and np.array_equal(rot, stored["sdk_rot"]), "SDK"
        )
        stamps = t + DT_US * np.arange(65)
        require(f["first"] == stamps[1] and f["last"] == stamps[-1], "query times")
        wire = []
        for k, a in enumerate(sample):
            tr = trajectory_from_grpc(a).transform(est.inverse())
            require(np.array_equal(tr.timestamps_us, stamps), "SDK timestamps")
            wire.append(
                ref_errors(
                    tr.positions[1:], tr.quaternions[1:], xyz[k], Rotation.from_matrix(rot[k])
                )
            )
        require(np.max(wire) < 0.001, "SDK wire precision")
        # Nonterminal rig is independently supplied by the controller request.
        # Terminal wire pose is checked above against the ASL EGO centre.
        rx = rig if last else pose(pose_from_grpc(s["ctrl"].state.pose))
        obs = observed[i + 20]
        require(
            obs["written"] < f["input_ns"]
            and s["body_order"] < s["request_order"]
            and (not i or previous < obs["begin"]),
            "actor commit vs selection",
        )
        planner.observe(stream[t])
        prefix_inputs[t] = (rx, xyz, rot, edge, *inp, s["route"])
        decision = planner.choose(RearAxle(env.scope, t, rx), xyz, rot, edge, *inp, s["route"])
        require(decision.step == i and decision.intended == f["intended"] == f["sent"], "intent")
        extra = compare_choice(decision, stored)
        result = decision.decision
        pick, sc, ctx, out = result.winner, result.scores, result.progress, result.query
        obs.update(
            single=int(np.sum(stored["counts"] == 1)),
            full=int(np.sum(stored["counts"] == 21)),
            first_prediction=int(stored["times"][0]),
            last_prediction=int(stored["times"][-1]),
            commit_before_choose_ms=(f["input_ns"] - obs["written"]) / 1e6,
            order_asl_actor=s["body_order"],
            order_asl_request=s["request_order"],
        )
        # Independent same-state recorded traffic diagnostic after the online seal.
        snap = env.world.snapshot(RearAxle(env.scope, t, rx))
        p, a = errors(snap.poses, reference["actors"][i + 1 : i + 65])
        n = min(64, clock.intervals - i)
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
                    b_target=stored["keys"][stored["obs_id"][k, bt - 1]] if bt else None,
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

        checks = compare(sc, out["layers"], stored, stored) | extra
        for name in ("box_o", "box_r"):
            checks[name + "_max"] = float(np.abs(stored[name] - out["layers"][name]).max())
        checks["attribution_diff"] = sum(
            np.count_nonzero(stored[k] != out["layers"][k])
            for k in ("obs_id", "road_id", "box_edge", "box_who", "center_cross", "suspect_outside")
        )
        require(
            max(checks.values()) < 1e-8
            and max(p, a) < 0.001
            and pick == f["winner"]
            and ctx.available == f["progress_ok"],
            (key, checks),
        )
        actual = edge if mode == "shadow" else pick
        require(
            f["sent"] == (None if last else actual)
            and f["proposal_hash"] == (None if last else digest(sample[actual])),
            "publication",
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
                    "first_c",
                    "first_r",
                )
            }
            for name in ("obs", "road"):
                arr = stored[name][k]
                z[name + "_min"] = arr.min()
                z[name + "_raw"] = int(arr.min() == 0)
                z[name + "_halo"] = int(arr.min() <= 0.5)
            for name in ("box_o", "box_r"):
                z[name + "_min"] = stored[name][k].min()
                z[name + "_raw"] = int(z[name + "_min"] == 0)
            z["outside_proxy"] = int(stored["suspect_outside"][k].any())
            score.append(
                key
                | dict(
                    k=k, edge=int(k == edge), win=int(k == pick), issued=int(k == f["sent"]), **z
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
                    "sent",
                    "intended",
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
                    "proposal_hash",
                ]
            }
            | dict(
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
                observation_ms=obs["observation_ms"],
                observation_write_ms=obs["observation_write_ms"],
                evidence_ms=(f["frozen_ns"] - f["ready_ns"]) / 1e6,
                observed_through_us=obs["t_us"],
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
            ref_errors(tap["xyz"][1:], tap["quat"][1:], xyz[k], Rotation.from_matrix(rot[k]))
            for k in range(6)
        ]
        require(max(*tgt, *match[actual]) < 0.001, (i, "physical ref", tgt, match[actual]))
        post = state[t + DT_US]
        nxt = np.array(seq[i + 1]["rig"])
        err = Rotation.from_quat(rig[3:]).inv().apply(nxt[:3] - rig[:3]) - xyz[actual, 0]
        controls.append(
            key
            | dict(
                terminal=False,
                sent=actual,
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
                mpc_vs_sdk_m=match[actual][0],
                mpc_vs_sdk_rad=match[actual][1],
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
    planner.verify_complete()
    prefix = prefixes(job, env.scope, clock, mode, run, vm, size, off, stream, prefix_inputs, seq)
    switches = [z["step"] for z in choices[:-1] if z["edge"] != z["winner"]]
    dest = P / "reviews" / label
    dest.mkdir(parents=True, exist_ok=True)
    for name, rs in [
        ("observations", observed),
        ("prefix_checks", prefix),
        ("recorded", comparisons),
        ("choices", choices),
        ("controls", controls),
        ("scores", score),
        ("geometry", geom),
        ("replay_check", replay),
    ]:
        write(dest / (name + ".csv"), rs)
    proof = dict(
        label=label,
        status="PASS",
        seal=read(job / "finished.json")["seal"],
        obs_frames=len(observed),
        prefixes=len(prefix),
        max_world_pos_m=pmax,
        max_world_angle=rmax,
        max_ref_rad=max(z["mpc_vs_sdk_rad"] for z in controls[:-1]),
        max_tap_m=max(z["mpc_vs_request_m"] for z in controls[:-1]),
        max_tap_rad=max(z["mpc_vs_request_rad"] for z in controls[:-1]),
        session=session,
        run=run,
        world_sha=env.signature,
        clock=manifest(clock),
        job=job,
        asl_sha=sha(layout(job / "native")["asl"]),
        nodes=len(seq),
        intervals=len(controls) - 1,
        post_cutoff=64,
        proposals=len(switches),
        first_switch=switches[0] if switches else None,
        issued=sum(z["sent"] != z["edge"] for z in choices[:-1]),
        max_ref_m=max(z["mpc_vs_sdk_m"] for z in controls[:-1]),
        max_rig_A_m=max(z["rig_A_m"] for z in geom),
        failures=sum(z["failed"] for z in controls[:-1]),
        progress_missing=sum(not x["progress_ok"] for x in choices),
    )
    require(proof["issued"] == (0 if mode == "shadow" else len(switches)), "issued count")
    save(dest / "gate.json", proof)
    print(json.dumps(proof, default=str), flush=True)


if __name__ == "__main__":
    check(sys.argv[1])
