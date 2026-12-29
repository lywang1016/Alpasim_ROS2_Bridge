"""Synchronous runtime taps. Session never receives an UnboundRollout or a driver."""

from step_E.st_e02 import geometry, planner
from step_E.stomp_e01 import layers
from step_E.stomp_r2 import solve
from step_C.online_c02.navigation import polylines
from .entry import select_e
from .r27 import R27
from .reference import compare_local, local_arrays
import csv
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

from alpasim_utils.geometry import trajectory_from_grpc, polyline_to_grpc_route
from step_C.online_c02 import clock as clocks, world, bridge
from step_C.online_c02.world import Scope, RearAxle
from step_B.cv_b01 import cv
from step_B.online_de04.pure import selected_plan
from step_D.online_de05.protocol import MODE
from step_B.online_b02.binding import (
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

ROOT = Path("/mnt/de03")
TRACE = Path("/mnt/a-trace")
DT_US = clocks.DT_US
now = time.perf_counter_ns


def origins():
    import grid, scoring, dynamics, progress_score, common, footprint_depth
    from step_C.online_c02 import navigation

    require(
        cv.Scope is world.Scope
        and cv.RearAxle is RearAxle
        and cv.Snapshot is bridge.Snapshot
        and cv.Clock is clocks.Clock,
        "duplicate classes",
    )
    mode = os.environ["DE03_MODE"]
    require(MODE[os.environ["DE04_GROUP"]] == mode, "world mismatch")
    require(hasattr(geometry.kernel(), "solve_de05"), "wrong kernel ABI")
    if mode == "D":
        require(
            not hasattr(world, "RecordedWorld")
            and not hasattr(world, "Actor")
            and "step_C.online_c02.source" not in sys.modules,
            "unexpected replay code",
        )
    for name in sys.modules:
        require(
            not name.startswith(
                (
                    "online_c02",
                    "step_B.cv_b01.a01r_io",
                    "step_B.cv_b01.assess_local",
                    "step_E.st_e02.replay",
                    "step_C.online_c02.evaluate",
                )
            ),
            "unexpected module " + name,
        )
    files = {
        name: m.__file__
        for name, m in sys.modules.items()
        if name.startswith(("step_B.", "step_E.", "step_D.", "step_C."))
        and getattr(m, "__file__", None)
    }
    for m in (grid, common, scoring, navigation, progress_score, dynamics, footprint_depth):
        files[m.__name__] = m.__file__
    require(
        all(Path(f).is_relative_to("/opt/de03") for f in files.values()),
        "module outside bundle",
    )
    return files


def libraries():
    geometry.kernel()
    layers.library()
    return sorted(
        {
            x.split()[5]
            for x in Path("/proc/self/maps").read_text().splitlines()
            if any(p in x for p in ("layers.so", "/opt/de03/"))
        }
    )


def json_data(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(type(v))


def record(path, values):
    with path.open("x") as f:
        json.dump(values, f, default=json_data, allow_nan=False)


def measure(session, target, method):
    call = getattr(target, method)

    def measured(*args, **kw):
        before = now()
        value = call(*args, **kw)
        session.build_ns = now() - before
        return value

    setattr(target, method, measured)


def digest(m):
    return hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()


def append(name, data):
    with (ROOT / (name + ".jsonl")).open("a") as f:
        f.write(json.dumps(data, allow_nan=False, default=lambda v: v.item()) + "\n")


def start(driver, u, skip):
    begin = now()
    mode = os.environ["DE03_MODE"]
    require(
        mode in ("E", "D") and skip and u.physics_update_mode.name == "EGO_ONLY",
        "interactive traffic",
    )
    require(
        u.skip_driver_during_force_gt
        and u.planner_delay_us == 0
        and not u.send_recording_ground_truth,
        "unexpected driver input",
    )
    require(str(u.nre_uuid) == os.environ["DE03_ASSET"], "asset")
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
        and manifest(clock) == json.loads(os.environ["DE03_CLOCK"]),
        "precommitted boundary mismatch",
    )
    scope = Scope(
        str(u.nre_uuid) + ".usdz", str(u.rollout_uuid), os.environ["DE03_REVISION"]
    )
    size = dimensions(u.ego_aabb.to_grpc())
    offset = to_wire_pose(u.transform_ego_coords_ds_to_aabb)
    vm = u.vector_map
    edge, split = polylines([v.polyline for v in vm.road_edges])
    lane, _ = polylines([v.center for v in vm.lanes])
    details = {}
    if mode == "D":
        from step_D.online_de03.entry import select_d

        session = new_session(scope, clock, "B", vm, size, offset)
        session.selector = select_d
        measure(session, session._planner.history, "forecast")
    else:
        from step_C.online_c02.source import Online

        session = Online(scope, clock, u.traffic_objs, vm, size, offset)
        session.selector = select_e
        measure(session, session.world, "snapshot")
        details = dict(world_sha=session.signature, actors=session.source.catalog)
    session.spatial = (
        layers.Map(edge, split, lane, vm.extent),
        np.asarray(size),
        offset[:3],
    )
    session.run = os.environ["DE03_RUN"]
    session.group = mode
    session.due = 0
    loaded = libraries()
    driver.de03_response = None
    raw = dict(
        scope=vars(scope),
        clock=manifest(clock),
        mode=mode,
        group=os.environ["DE04_GROUP"],
        score_version="S_v2_DE05",
        size=size,
        offset=offset.tolist(),
        origins=origins(),
        libraries=loaded,
        **details,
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
    session.committed_frame = frame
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
    env = state.de03
    u = state.unbound
    i = env.clock.index(t)
    sig = env.scope.session
    require(sig == str(u.rollout_uuid) and i == env.due, "session or step")
    tx, response = driver.de03_response
    require(t == tx and response.trajectory.poses, "driver response")
    sample = response.debug_info.sampled_trajectories
    xyz, rot, edge, delta, a0 = current(t, sig)
    require(
        len(sample) == 6 and sample[edge] == response.trajectory, "selected payload"
    )
    real = state.ego_trajectory
    estimated = state.ego_trajectory_estimate
    require(
        int(real.timestamps_us[-1]) == int(estimated.timestamps_us[-1]) == t,
        "stale current rig",
    )
    rig = to_wire_pose(real.last_pose)
    est = estimated.last_pose
    mism = []
    for k, msg in enumerate(sample):
        local = trajectory_from_grpc(msg).transform(est.inverse())
        require(
            np.array_equal(local.timestamps_us, t + np.arange(65) * DT_US),
            "plan timestamps",
        )
        expected = local_arrays(
            t,
            t + DT_US * np.arange(1, 65),
            dict(x=xyz[k], r=rot[k]),
            planner.plan_hash(local.timestamps_us[1:], xyz[k], rot[k]),
        )
        mism.append(compare_local(local, expected))
    require(np.max(mism) < 0.001, ("inconsistent prediction", mism))
    require(route is not None, "missing route message")
    line = polyline_to_grpc_route(route, t)
    nav = np.array([[w.x, w.y, w.z] for w in line.waypoints], float).reshape(-1, 3)
    v = float(dynamic.linear_velocity.x)
    require(np.isfinite([v, delta, a0]).all(), "invalid state")
    query = now()
    sel = env.selector(
        env, RearAxle(env.scope, t, rig), xyz, rot, edge, v, delta, a0, nav
    )
    ready = now()
    fc = sel.forecast
    winner, s, prog, out = sel.winner, sel.scores, sel.progress, sel.query
    future = sel.future
    last = sel.terminal
    extra = {}
    if env.group == "D":
        frame = env.committed_frame
        require(frame.t_us == t, "causal input clock")
        stat = [(o.pose, o.size) for o in frame.boxes if o.channel == 3]
        extra = dict(vel=fc.velocity_xy, counts=fc.observations)
        consumed = frame.t_us
    else:
        present = env.source.sample_at_us(t)[1]
        stat = [
            (present[o.key], o.size)
            for o in env.source.actors
            if o.key in present and o.channel == 3
        ]
        consumed = int(future.times[-1])
    plan = original
    local_error = None
    method = None
    opt_start = now()
    opt_end = opt_start
    prepared = opt_start
    if last:
        if env.group == "D":
            env.verify_complete()
        record(
            ROOT / "complete.json",
            dict(session=sig, steps=i + 1, origins=origins(), libraries=libraries()),
        )
    elif os.environ["DE04_GROUP"] in ("B", "C"):
        decision = selected_plan(sel)
        method = decision.method
        plan, local_error = sel.policy_plan(decision, sample, original, est)
        extra.update({"OUT_" + k: val for k, val in decision.vectors.items()})
        prepared = now()
    else:
        solver = R27(
            env.run,
            i,
            np.array([x for x, y in stat]).reshape(-1, 7),
            np.array([y for x, y in stat]).reshape(-1, 3),
        )
        try:
            decision, search = sel.optimize(env.spatial, solver)
        except Exception:
            with (ROOT / f"fault_{i:03}.npz").open("xb") as f:
                np.savez(f, **sel.feed())
            record(
                ROOT / f"fault_{i:03}.json", dict(calls=solver.calls, r27=solver.result)
            )
            raise
        opt_end = now()
        method = decision.method
        if decision.output is not None:
            plan, local_error = sel.policy_plan(decision, sample, original, est)
        prepared = now()
        extra.update(search.arrays, static_pose=solver.poses, static_size=solver.sizes)
        with (ROOT / f"tree_{i:03}.npz").open("xb") as f:
            np.savez(f, **search.tree)
        record(
            ROOT / f"search_{i:03}.json",
            dict(
                method=method,
                branch=decision.branch,
                reasons=decision.reasons,
                gap0=decision.gap0,
                timings=decision.timings_ms,
                offsets=decision.offsets,
                near=decision.near,
                calls=solver.calls,
                st_calls=int(search.diagnostics["S_v2"]["st_called"]),
                r27=solver.result,
                fit_fix=solver.fit_fix,
                results=search.results,
                pool=search.pool,
                metrics=search.diagnostics,
                cost=search.times,
            ),
        )
    target = ROOT / f"choice_{i:03d}.npz"
    with target.open("xb") as file:
        np.savez(
            file,
            keys=np.asarray(future.keys, dtype=str),
            sizes=future.sizes,
            ch=future.channels,
            poses=future.poses,
            **extra,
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
            score_version="S_v2_DE05",
            group=os.environ["DE04_GROUP"],
            hit_c=out["layers"]["obs"] <= .5,
            hit_r_grid=out["layers"]["road"] <= .5,
            hit_r_geom=out["layers"]["signed_r"] <= .5,
            hit_r=out["layers"]["signed_r"] <= .5,
            all_infeasible=not s.dynamics.feasible.any(),
            ticks_c=s.obstacle.ticks, ticks_r=s.road.ticks,
            peak_c_m=s.obstacle.peak_m, peak_r_m=s.road.peak_m,
            integral_c_m_sec=s.obstacle.integral_m_sec,
            integral_r_m_sec=s.road.integral_m_sec,
            risk_c=s.obstacle.risk, risk_r=s.road.risk,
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
            group=os.environ["DE04_GROUP"],
            repair_only=not last and os.environ["DE04_GROUP"] in ("D", "E") and not s.dynamics.feasible.any(),
            method=method,
            original_idx=winner if method == "P" else None,
            local_error=local_error,
            frames=fc.frames_available if fc is not None else None,
            input_end_us=consumed,
            opt_start=opt_start,
            opt_end=opt_end,
            prepared=prepared,
            build_ns=env.build_ns,
            payloads=[digest(m) for m in sample],
            edge_hash=digest(response.trajectory),
            parent_hash=digest(sample[winner]),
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
    env.due += 1
    driver.de03_response = None
    if method == "NO_VALID_OUTPUT":
        record(ROOT / "no_output.json", dict(t0_us=t, step=i, parent=winner))
        raise RuntimeError("NO_VALID_OUTPUT")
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
