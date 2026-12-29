"""Synchronous runtime taps. Session never receives an UnboundRollout or a driver."""

import csv
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_utils.geometry import trajectory_from_grpc, polyline_to_grpc_route
from step_C.online_c02 import clock as clocks, world, bridge
from step_C.online_c02.world import Scope, RearAxle
from step_B.cv_b01 import cv
from .binding import (
    arrays,
    box,
    dimensions,
    manifest,
    clock_for,
    new_session,
    observation,
    require,
    to_wire_pose,
)

ROOT = Path("/mnt/b02")
TRACE = Path("/mnt/a-trace")
DT_US = clocks.DT_US
now = time.perf_counter_ns


def origins():
    import grid, scoring, dynamics, progress_score, common
    from step_C.online_c02 import navigation

    require(
        cv.Scope is world.Scope
        and cv.RearAxle is RearAxle
        and cv.Snapshot is bridge.Snapshot
        and cv.Clock is clocks.Clock,
        "duplicate classes",
    )
    require(
        not hasattr(world, "RecordedWorld") and not hasattr(world, "Actor"),
        "unexpected world access",
    )
    for name in sys.modules:
        require(
            not name.startswith(
                (
                    "online_c02",
                    "step_C.online_c02.source",
                    "step_B.cv_b01.a01r_io",
                    "step_B.cv_b01.assess_local",
                )
            ),
            "unexpected module " + name,
        )
    files = {
        m.__name__: m.__file__
        for m in (
            cv,
            world,
            clocks,
            bridge,
            grid,
            common,
            scoring,
            navigation,
            progress_score,
            dynamics,
            sys.modules[__name__],
            sys.modules["step_B.cv_b01.planner"],
            sys.modules["step_B.online_b02.session"],
        )
    }
    require(
        all(Path(f).is_relative_to("/opt/b02") for f in files.values()), "module outside bundle"
    )
    return files


def digest(m):
    return hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()


def append(name, data):
    with (ROOT / (name + ".jsonl")).open("a") as f:
        f.write(json.dumps(data, allow_nan=False, default=lambda v: v.item()) + "\n")


def start(driver, u, skip):
    begin = now()
    mode = os.environ["B02_MODE"]
    require(
        mode in ("shadow", "B") and skip and u.physics_update_mode.name == "EGO_ONLY",
        "interactive traffic",
    )
    require(
        u.skip_driver_during_force_gt
        and u.planner_delay_us == 0
        and not u.send_recording_ground_truth,
        "unexpected driver input",
    )
    require(str(u.nre_uuid) == os.environ["B02_ASSET"], "asset")
    clock = clock_for(
        u.render_start_timestamp_us,
        u.first_policy_timestamp_us,
        u.end_timestamp_us,
        u.force_gt_duration_us,
        u.control_timestep_us,
        u.n_sim_steps,
    )
    require(
        clock.first == u.closed_loop_start_us
        and clock.source_last == u.end_timestamp_us
        and manifest(clock) == json.loads(os.environ["B02_CLOCK"]),
        "precommitted boundary mismatch",
    )
    scope = Scope(str(u.nre_uuid) + ".usdz", str(u.rollout_uuid), os.environ["B02_REVISION"])
    size = dimensions(u.ego_aabb.to_grpc())
    offset = to_wire_pose(u.transform_ego_coords_ds_to_aabb)
    session = new_session(scope, clock, mode, u.vector_map, size, offset)
    driver.b02_response = None
    raw = dict(
        scope=vars(scope),
        clock=manifest(clock),
        mode=mode,
        size=size,
        offset=offset.tolist(),
        origins=origins(),
        setup_ns=now() - begin,
    )
    with (ROOT / "start.json").open("x") as f:
        json.dump(raw, f, default=lambda v: v.item(), indent=2)
    return session


def committed(session, rollout_id, t_us, objects, begin):
    require(session.scope.session == str(rollout_id), "frame session")
    frame = observation(session.scope, t_us, objects)
    if not session.observe(frame):
        return
    ready = now()
    step = (t_us - session.clock.first) // DT_US
    path = ROOT / f"frame_{step:03d}.npz"
    with path.open("xb") as f:
        np.savez(f, t_us=t_us, **arrays(frame))
    append(
        "observations",
        dict(
            session=session.scope.session,
            step=step,
            t_us=t_us,
            objects=len(objects),
            empty=int(not objects),
            begin=begin,
            ready=ready,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            written=now(),
        ),
    )


def current(t, session):
    (path,) = TRACE.glob("model-*.jsonl")
    with path.open() as f:
        driver = json.loads(f.readlines()[-1])
    require(driver["t0_us"] == t and not driver["fallback"], "stale prediction")
    # Only the just-completed SDK arrays are read. No previous or future plan fields.
    with np.load(TRACE / f"sdk_{t}.npz", allow_pickle=False) as ar:
        xyz = ar["xyz"].astype(float)
        rot = ar["rot"].astype(float)
    path = Path("/mnt/log_dir/controller") / f"alpasim_controller_{session}.csv"
    with path.open() as f:
        state = list(csv.DictReader(f))[-1]
    require(int(state["timestamp_us"]) == t, "unflushed actuator state")
    return (
        xyz,
        rot,
        int(driver["index"]),
        float(state["front_steering_angle"]),
        float(state["acceleration"]),
    )


def select(driver, state, step_start_us, route, dynamic, original):
    begin = now()
    t = int(step_start_us)
    env = state.b02
    u = state.unbound
    i = env.clock.index(t)
    sig = env.scope.session
    require(sig == str(u.rollout_uuid), "session or step")
    tx, response = driver.b02_response
    require(t == tx and response.trajectory.poses, "driver response")
    sample = response.debug_info.sampled_trajectories
    xyz, rot, edge, delta, a0 = current(t, sig)
    require(len(sample) == 6 and sample[edge] == response.trajectory, "selected payload")
    real = state.ego_trajectory
    estimated = state.ego_trajectory_estimate
    require(
        int(real.timestamps_us[-1]) == int(estimated.timestamps_us[-1]) == t, "stale current rig"
    )
    rig = to_wire_pose(real.last_pose)
    est = estimated.last_pose
    mism = []
    for k, msg in enumerate(sample):
        local = trajectory_from_grpc(msg).transform(est.inverse())
        require(np.array_equal(local.timestamps_us, t + np.arange(65) * DT_US), "plan timestamps")
        gap = np.linalg.norm(local.positions[1:] - xyz[k], axis=1)
        ang = (
            Rotation.from_quat(local.quaternions[1:]).inv() * Rotation.from_matrix(rot[k])
        ).magnitude()
        mism.append([float(gap.max()), float(ang.max())])
    require(np.max(mism) < 0.001, ("inconsistent prediction", mism))
    require(route is not None, "missing route message")
    line = polyline_to_grpc_route(route, t)
    nav = np.array([[w.x, w.y, w.z] for w in line.waypoints], float).reshape(-1, 3)
    v = float(dynamic.linear_velocity.x)
    require(np.isfinite([v, delta, a0]).all(), "invalid state")
    query = now()
    choice = env.choose(RearAxle(env.scope, t, rig), xyz, rot, edge, v, delta, a0, nav)
    ready = now()
    b = choice.decision
    fc = b.forecast
    winner, s, prog, out = b.winner, b.scores, b.progress, b.query
    future = fc.snapshot
    last = not env.clock.issue_control(t)
    require(last == (choice.intended is None) and choice.step == i, "terminal intent")
    publish = choice.intended
    plan = original if last or publish == edge else trajectory_from_grpc(sample[publish])
    if last:
        env.verify_complete()
        with (ROOT / "complete.json").open("x") as f:
            json.dump(dict(session=sig, steps=i + 1, origins=origins()), f)
    target = ROOT / f"choice_{i:03d}.npz"
    with target.open("xb") as file:
        np.savez(
            file,
            keys=np.asarray(future.keys, dtype=str),
            sizes=future.sizes,
            ch=future.channels,
            poses=future.poses,
            vel=fc.velocity_xy,
            counts=fc.observations,
            times=future.times,
            rig=rig,
            est=to_wire_pose(est),
            route=nav,
            control=[v, delta, a0],
            sdk_xyz=xyz,
            sdk_rot=rot,
            advance=np.array(prog.advances_m, dtype=float),
            S=s.s,
            Q=s.q,
            q=s.quality,
            F=s.dynamics.feasible,
            V=s.dynamics.violation,
            comfort=s.dynamics.comfort,
            safety=s.safety,
            progress=s.progress_term,
            first_c=s.first_collision_tick,
            first_r=s.first_road_tick,
            **out["layers"],
        )
    hard = hashlib.sha256(target.read_bytes()).hexdigest()
    append(
        "choices",
        dict(
            session=sig,
            t0_us=t,
            step=i,
            edge=edge,
            winner=winner,
            terminal=last,
            intended=publish,
            sent=publish,
            frames=fc.frames_available,
            payloads=[digest(m) for m in sample],
            edge_hash=digest(response.trajectory),
            proposal_hash=None if last else digest(sample[publish]),
            rig=rig.tolist(),
            control=[v, delta, a0],
            first=int(future.times[0]),
            last=int(future.times[-1]),
            input_ns=begin,
            query_ns=query,
            ready_ns=ready,
            sha256=hard,
            progress_ok=prog.available,
            issues=prog.issues,
            p_ref=prog.reference_m,
            sdk_max=np.max(mism, axis=0).tolist(),
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            meta=out["meta"],
            frozen_ns=now(),
        ),
    )
    driver.b02_response = None
    return plan


def sending(request):
    append(
        "sent",
        dict(
            session=request.session_uuid,
            t0_us=int(request.state.timestamp_us),
            future_us=int(request.future_time_us),
            reference_hash=digest(request.planned_trajectory_in_rig),
            send_ns=now(),
        ),
    )


def returned(request, response):
    append(
        "done",
        dict(
            session=request.session_uuid,
            t0_us=int(request.state.timestamp_us),
            future_us=int(request.future_time_us),
            n_fail=int(response.solver_stats.failed_solve_count),
            done_ns=now(),
        ),
    )
