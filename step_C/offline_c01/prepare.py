"""Read only the indexed sessions. No historical outcome tables enter this module."""

from collections import Counter
from io import BytesIO
import sys, zipfile
import polars as pl
from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import pose_from_grpc, trajectory_from_grpc
from a_pilot import native, telemetry
from fresh import PLAN, load_batch
from dynamics import sdk_to_rig
from progress_score import from_waypoints, freeze
from common import *


def route_progress(waypoints, now, centers):
    finite = np.isfinite(waypoints).all(1)
    n = int(finite.sum())
    if not np.array_equal(finite, np.arange(len(finite)) < n):
        why = "route_gap"
    elif n < 2:
        why = "short_route"
    elif np.any(
        (np.linalg.norm(np.diff(waypoints[:n], axis=0), axis=1) < 3.49)
        | (np.linalg.norm(np.diff(waypoints[:n], axis=0), axis=1) > 4.51)
    ):
        why = "bad_spacing"
    elif waypoints[1, 0] <= waypoints[0, 0]:
        why = "direction_not_forward"
    else:
        return from_waypoints(waypoints[:n, :2], now[:2], centers[..., :2])
    return freeze([None] * 6, [why] * 6)


def polylines(lines):
    xyz = [a.points[:, :3].astype(float) for a in lines]
    check(all(np.isfinite(p).all() and len(p) >= 2 for p in xyz), "line data")
    return np.vstack(xyz), np.cumsum([0] + [len(p) for p in xyz])


def pose(p):
    w = pose_from_grpc(p)
    return np.r_[w.vec3, w.quat]


def prepare(r, binding):
    start = perf_counter()
    job, cfg, wizard, _ = binding
    rows_r = [z for z in index() if z["run"] == r]
    ts = np.array([int(z["t0_us"]) for z in rows_r], np.int64)
    n = len(ts)
    check(np.array_equal(ts, ts[0] + np.arange(n) * 100000), "integer clock")
    files = native.layout(job / "native")
    (ctrl,) = list((job / "native/controller").glob("alpasim_controller_*.csv"))
    vehicle = list(rows(ctrl))
    state = {int(z["timestamp_us"]): z for z in vehicle}
    check(len(vehicle) == len(state), "duplicate command clock")
    model = telemetry.records(job / "trace", "model")
    check(set(model) == set(ts), "trace clocks")
    routes = {}
    est = {}
    ctrl_poses = {}
    sensed = {}
    pred = {}
    drives = {}
    events = Counter()
    ends = {}
    frames = {}
    life = {}
    dynamic = {}
    counts = Counter()
    for order, m in enumerate(native.messages(files["asl"])):
        kind = m.WhichOneof("log_entry")
        a = getattr(m, kind)
        counts[kind] += 1
        if kind == "rollout_metadata":
            sess = a.session_metadata.session_uuid
            check(ctrl.stem.endswith(sess) and files["asl"].parent.name == sess, "controller session")
            b = pose(a.transform_ego_coords_rig_to_aabb)
            dims = {
                z.actor_id: [z.aabb.size_x, z.aabb.size_y, z.aabb.size_z]
                for z in a.actor_definitions.actor_aabb
            }
        if kind in (
            "driver_ego_trajectory",
            "route_request",
            "driver_request",
            "controller_request",
            "traffic_session_request",
            "driver_session_request",
        ):
            check(a.session_uuid == sess, "session ID")
        if kind == "route_request":
            route = a.route
            check(route.timestamp_us not in routes, "duplicate route")
            routes[route.timestamp_us] = (
                order,
                np.array([[u.x, u.y, u.z] for u in route.waypoints], float),
            )
        elif kind == "driver_ego_trajectory":
            for p, s in zip(a.trajectory.poses, a.dynamic_states, strict=True):
                est[p.timestamp_us] = pose_from_grpc(p.pose)
                sensed[p.timestamp_us] = (
                    order,
                    s.linear_velocity.x,
                    s.linear_acceleration.x,
                    s.angular_velocity.z,
                )
        elif kind == "driver_request":
            current = int(a.time_now_us)
            drives[current] = order
        elif kind == "driver_return":
            pred[current] = a
        elif kind == "controller_request":
            t = a.state.timestamp_us
            ctrl_poses[t] = pose(a.state.pose)
            dynamic[t] = int(a.coerce_dynamic_state)
        elif kind == "controller_return":
            # Only the already completed report that preceded a drive request can be checked.
            u = a.states[-1]
            ends[u.timestamp_us] = (order, u.dynamic_state.linear_velocity.x)
        elif kind == "actor_poses":
            check(a.timestamp_us not in frames, "actor clock")
            frames[a.timestamp_us] = {
                z.actor_id: pose(z.actor_pose) for z in a.actor_poses if z.actor_id != "EGO"
            }
        elif kind == "traffic_session_request":
            for z in a.logged_object_trajectories:
                ps = z.trajectory.poses
                if z.object_id != "EGO":
                    life[z.object_id] = (ps[0].timestamp_us, ps[-1].timestamp_us)
    check(set(ts) == drives.keys() == pred.keys() and counts["driver_return"] == n, "driver input")
    check(np.linalg.norm(b[3:6]) < 1e-6, "non-identity box calibration")
    io = perf_counter() - start
    asset = ASSETS / (PLAN[r]["uuid"] + ".usdz")
    check(sha(asset) == PLAN[r]["usdz_sha256"], "scene identity")
    obj = Artifact(str(asset))
    vm = obj.map
    with zipfile.ZipFile(asset) as z:
        entries = pl.read_parquet(BytesIO(z.read("clipgt/drivable_space.parquet")))[
            "drivable_space"
        ].to_list()
        surface = sum(len(s["location"]) for s in entries)
    check(surface == 0 and vm.road_edges, "review road source")
    edge, split = polylines([l.polyline for l in vm.road_edges])
    lane, lsplit = polylines([l.center for l in vm.lanes])
    actors = sorted(life)
    assets = obj.traffic_objects
    labels = [str(assets[k].label_class) for k in actors]
    labels_id = np.array([channel(l) for l in labels])
    static = np.array([bool(assets[k].is_static) for k in actors])
    sizes = np.array([dims[k] for k in actors])
    stamp = ts[0] + np.arange(n + 1) * 100000
    data = np.full((n + 1, len(actors), 7), np.nan)
    valid = np.zeros(n + 1, bool)
    check("EGO" not in actors and np.all(sizes > 0), "actor geometry")
    for j, t in enumerate(stamp):
        if t not in frames:
            continue
        f = frames[t]
        check(f.keys() <= life.keys(), "unexpected actor")
        valid[j] = all(k in f for k, (lo, hi) in life.items() if lo <= t <= hi)
        for c, k in enumerate(actors):
            if k in f:
                data[j, c] = f[k]
    durations = perf_counter() - start - io
    white = set(get(HAND / "Trajectory_Score_v1/a01r_hashes.json")[r])
    poses = []
    centers = []
    rigs = []
    controls = []
    adv = []
    routes_raw = []
    trace = []
    all_rot = []
    all_xyz = []
    load_s = 0
    for i, t in enumerate(ts):
        begin = perf_counter()
        sdk = job / "trace" / f"sdk_{t}.npz"
        file_hash = sha(sdk)
        check(file_hash in white, "SDK unrecognized")
        with np.load(sdk, allow_pickle=False) as h:
            xyz = h["xyz"].astype(float)
            rot = h["rot"].astype(float)
        load_s += perf_counter() - begin
        dr = pred[t]
        idx = int(model[t]["index"])
        check(
            idx == int(rows_r[i]["edge_idx"]) and idx in native.lookup_indices(dr),
            "identity and selected wire payload",
        )
        err = []
        angle = []
        for msg in dr.debug_info.sampled_trajectories:
            tr = trajectory_from_grpc(msg).transform(est[t].inverse())
            check(np.array_equal(tr.timestamps_us, t + np.arange(65) * 100000), "ASL t0 boundary")
            k = len(err)
            err.append(np.linalg.norm(xyz[k] - tr.positions[1:], axis=1).max())
            angle.append(
                (Rotation.from_quat(tr.quaternions[1:]).inv() * Rotation.from_matrix(rot[k]))
                .magnitude()
                .max()
            )
        check(len(err) == 6 and max(err) < 0.001 and max(angle) < 0.001, "SDK vs ASL")
        p = sdk_to_rig(xyz, rot)
        c = xyz + rot @ b[:3]
        order, line = routes[t]
        check(
            order < drives[t] and sensed[t][0] < drives[t] and ends[t][0] < drives[t],
            "causal timestamps",
        )
        check(abs(ends[t][1] - float(state[t]["vx"])) < 1e-4, "actual controller endpoint")
        vx = sensed[t][1]
        delta = float(state[t]["front_steering_angle"])
        a0 = float(state[t]["acceleration"])
        check(np.isfinite([delta, a0, vx]).all(), "state")
        start_route = perf_counter()
        ctx = route_progress(line, b[:3], c)
        dt = perf_counter() - start_route
        mask = np.isfinite(line).all(1)
        u = np.linalg.norm(np.diff(line[mask], axis=0), axis=1).sum()
        controls.append([vx, delta, a0])
        rigs.append(ctrl_poses[t])
        adv.append([np.nan if a is None else a for a in ctx.advances_m])
        poses.append(p)
        centers.append(c)
        routes_raw.append(line)
        all_xyz.append(xyz)
        all_rot.append(rot)
        trace.append(
            dict(
                **keys(r, i, t),
                edge_idx=idx,
                sdk_sha=file_hash,
                selected_xyz_err=err[idx],
                selected_rot_err=angle[idx],
                max_xyz_err=max(err),
                max_rot_err=max(angle),
                velocity=vx,
                controller_vx=state[t]["vx"],
                delta=delta,
                ax=a0,
                previous_end_delta_v=abs(ends[t][1] - float(state[t]["vx"])),
                handover=dynamic[t],
                route_us=t,
                route_before_drive=drives[t] - order,
                state_before_drive=drives[t] - sensed[t][0],
                previous_controller_before_drive=drives[t] - ends[t][0],
                finite_waypoints=mask.sum(),
                length_m=u,
                projection_issues=words(sorted(set(ctx.issues) - {""})),
                individual_issues=words(s or "ok" for s in ctx.issues),
                p_ref=ctx.reference_m,
                progress_valid=int(ctx.available),
                route_ms=1000 * dt,
            )
        )
    arrays = dict(
        ts=ts,
        control=controls,
        poses=poses,
        rig=rigs,
        route=routes_raw,
        advance=adv,
        centers=centers,
        xyz=all_xyz,
        rot=all_rot,
        dims=dims["EGO"],
        offset=b[:3],
        valid=valid,
        actors=data,
        sizes=sizes,
        channel=labels_id,
        static=static,
        labels=labels,
        edge=edge,
        split=split,
        lane=lane,
        lsplit=lsplit,
        extent=vm.extent,
    )
    np.savez(CACHE / (r + ".npz"), **arrays)
    write(CACHE / (r + "_clock.csv"), trace)
    print(
        r,
        n,
        "valid",
        valid.sum(),
        "routes",
        sum(z["progress_valid"] for z in trace),
        Counter(z["projection_issues"] for z in trace),
        "handovers",
        sum(z["handover"] for z in trace),
        flush=True,
    )
    put(
        CACHE / (r + "_meta.json"),
        dict(
            run=r,
            attempt=str(job.relative_to(BATCH)),
            session=sess,
            scene=asset.name,
            asl=sha(files["asl"]),
            asset_sha=PLAN[r]["usdz_sha256"],
            wizard=sha(wizard),
            driver_returns=len(pred),
            controller_config=sha(job / "native/controller-config.yaml"),
            controller=sha(ctrl),
            control_types="driver dynamic_states.vx + completed controller front_steering_angle/acceleration at t0",
            n=n,
            counts=counts,
            drivable_rows=len(entries),
            surface_vertices=surface,
            valid=int(valid.sum()),
            actor_labels=Counter(labels),
            offset=b[:3],
            lwh=dims["EGO"],
            map_extent=vm.extent,
            edge_count=len(split) - 1,
            lanes=len(lsplit) - 1,
            sdk_selected_pos_max=max(z["selected_xyz_err"] for z in trace),
            sdk_selected_rot_max=max(z["selected_rot_err"] for z in trace),
            read_asl_state_s=io,
            asset_preprocess_s=durations,
            load_sdk_s=load_s,
            prepare_s=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    stamp, jobs = load_batch(BATCH / "raw")
    check(stamp == "A01R_20261225_1025", "batch")
    for run in sys.argv[1:]:
        prepare(run, jobs[run])
