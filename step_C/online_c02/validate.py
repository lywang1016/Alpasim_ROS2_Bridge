"""Read back a completed session without consulting online outputs for scoring inputs."""

import sys

from a_pilot.native import payload_hash as digest
from alpasim_utils.geometry import trajectory_from_grpc
from scipy.spatial.transform import Rotation

from .history import compare
from .local import (
    DT_US,
    F,
    G,
    P,
    get_source,
    json,
    layout,
    load,
    manifest,
    messages,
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
from .source import errors
from .world import RearAxle


def job_for(label):
    (f,) = (P / "runs" / label).glob("*/finished.json")
    require(read(f)["label"] == label, "session")
    return f.parent.resolve(strict=True)


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def indexed(records):
    by = {r["t0_us"]: r for r in records}
    require(len(by) == len(records), "duplicate t0")
    return by


def parsed(job):
    records = {}

    def add(t, field, value):
        r = records.setdefault(t, {})
        require(field not in r, ("duplicate ASL", t, field))
        r[field] = value
        r[field + "_order"] = j

    for j, e in enumerate(messages(layout(job / "native")["asl"])):
        k = e.WhichOneof("log_entry")
        m = getattr(e, k)
        if k == "rollout_metadata":
            offset = pose_from_grpc(m.transform_ego_coords_rig_to_aabb)
        if k == "actor_poses":
            (a,) = [v for v in m.actor_poses if v.actor_id == "EGO"]
            add(m.timestamp_us, "body", pose(pose_from_grpc(a.actor_pose)))
        if k == "route_request":
            add(
                m.route.timestamp_us,
                "route",
                np.array([[v.x, v.y, v.z] for v in m.route.waypoints]).reshape(-1, 3),
            )
        if k == "driver_ego_trajectory":
            for v, s in zip(m.trajectory.poses, m.dynamic_states, strict=True):
                add(v.timestamp_us, "sensed", (pose_from_grpc(v.pose), s.linear_velocity.x))
        if k == "driver_request":
            t = m.time_now_us
            add(t, "request", True)
        if k == "driver_return":
            add(t, "response", m)
        if k == "controller_request":
            add(m.state.timestamp_us, "ctrl", m)
        if k == "controller_return":
            add(m.states[-1].timestamp_us, "end", m)
    return records, offset


def ref_errors(xyz, q, target, rot):
    gap = np.linalg.norm(xyz - target, axis=-1)
    angle = (Rotation.from_quat(q).inv() * rot).magnitude()
    return float(gap.max()), float(angle.max())


def check(label):
    mode, run = label.split("-")
    job = job_for(label)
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
    require(
        header["world_sha"] == env.signature
        and header["actors"] == json.loads(json.dumps(env.source.catalog, default=lambda v: v.item())),
        "recording digest",
    )
    tracks, exists = read_actors(job, clock, env.world.keys)
    require(np.array_equal(exists, np.arange(len(exists)) < clock.nodes), "ASL extent")
    reference = load(F / "cache" / (run + ".npz"))
    # Historical actors are a second witness for the 64 post-cutoff traffic samples.
    require(
        np.array_equal(reference["actors"][: clock.nodes], tracks[: clock.nodes], equal_nan=True),
        "recorded replay not fixed",
    )
    require(env.signature == read(G / "history" / (run + ".json"))["world_sha"], "recording changed")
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
        len(ctrl) == len(state) and times <= state.keys() and max(state) == clock.last, "state ledger"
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
            f["t0_us"] == t and f["session"] == session and f["step"] == i and f["terminal"] == last,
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
        inp = np.array([v, float(state[t]["front_steering_angle"]), float(state[t]["acceleration"])])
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
                ref_errors(tr.positions[1:], tr.quaternions[1:], xyz[k], Rotation.from_matrix(rot[k]))
            )
        require(np.max(wire) < 0.001, "SDK wire precision")
        snap = env.world.snapshot(RearAxle(env.scope, t, rig))
        p, a = errors(snap.poses, reference["actors"][i + 1 : i + 65])
        n = min(64, clock.intervals - i)
        if n:
            b, h = errors(snap.poses[:n], tracks[i + 1 : i + 1 + n])
            require(max(b, h) < 0.001, "same session poses")
        pick, sc, ctx, out = env.choose(snap, xyz, rot, edge, *inp, s["route"])
        checks = compare(sc, out["layers"], stored, stored)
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
            f["sent"] == (None if last else actual) and f["proposal_hash"] == digest(sample[actual]),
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
                | dict(k=k, edge=int(k == edge), win=int(k == pick), issued=int(k == f["sent"]), **z)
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
        tgt = ref_errors(tap["xyz"], tap["quat"], ref.positions, Rotation.from_quat(ref.quaternions))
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
    switches = [z["step"] for z in choices[:-1] if z["edge"] != z["winner"]]
    dest = P / "reviews" / label
    dest.mkdir(parents=True, exist_ok=True)
    for name, rs in [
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
    save(dest / "gate.json", proof)
    print(json.dumps(proof, default=str), flush=True)


if __name__ == "__main__":
    check(sys.argv[1])
