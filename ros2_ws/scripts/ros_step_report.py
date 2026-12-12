# SPDX-License-Identifier: Apache-2.0
"""Join one rollout and its matching ROS trace on session and simulation time."""
import argparse
import hashlib
import json
import math
import pickletools
import re
import struct
from pathlib import Path

import numpy as np
from alpasim_grpc.v0.logging_pb2 import LogEntry
from scipy.spatial.transform import Rotation

TICK = 100_000
SLOTS = (1, 10, 20, 30, 64)


def entries(path):
    with path.open("rb") as f:
        while header := f.read(4):
            if len(header) != 4:
                raise ValueError("Incomplete ASL header")
            n = struct.unpack(">L", header)[0]
            if n > 256 * 1024**2:
                raise ValueError("Unexpected ASL entry length")
            raw = f.read(n)
            if len(raw) != n:
                raise ValueError("Incomplete rollout. Wait for Wizard to finish.")
            yield LogEntry.FromString(raw)


def pose(p):
    if p is None:
        return None
    q = p.quat
    a = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(a).all() or np.linalg.norm(a) < 1e-8:
        return None
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(a).as_matrix()
    m[:3, 3] = [p.vec.x, p.vec.y, p.vec.z]
    return m


def relative(a, b):
    return None if a is None or b is None else np.linalg.inv(a) @ b


def planar(m):
    if m is None:
        return None
    return [
        round(float(m[0, 3]), 5),
        round(float(m[1, 3]), 5),
        round(math.degrees(math.atan2(m[1, 0], m[0, 0])), 4),
    ]


def delta(a, b):
    if a is None or b is None:
        return None
    return [
        round(math.dist(a[:2], b[:2]), 6),
        round(abs((a[2] - b[2] + 180) % 360 - 180), 5),
    ]


def trace_for(root, sid):
    if not re.fullmatch("[a-zA-Z0-9_-]{1,100}", sid):
        return {}
    path = root / "ros-plans" / f"{sid}.jsonl"
    trace = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            t = rec["t0_us"]
            if rec["session_uuid"] != sid or t in trace:
                raise ValueError(f"Session mismatch or duplicate trace row at {t}")
            trace[t] = rec
    return trace


def debug_text(blob):
    """Only inspect literal strings. Never unpickle the ASL debug stream."""
    if not blob or len(blob) > 1_000_000:
        return None
    try:
        found = False
        for op, value, _ in pickletools.genops(blob):
            if op.name == "MEMOIZE":
                continue
            if found:
                return value if isinstance(value, str) else None
            found = value == "reasoning_text"
    except (
        ValueError,
        IndexError,
        TypeError,
        UnicodeError,
        struct.error,
        OverflowError,
    ):
        pass
    return None


def read_asl(path):
    session = ""
    nav, actors, ego, est, control, state, decisions, gt = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    scene = ""
    pending = None
    inv_box = None
    info = {}
    images = {}
    sizes = {}
    motion = {}
    for e in entries(path):
        tag = e.WhichOneof("log_entry")
        if tag is None:
            continue
        x = getattr(e, tag)
        if tag == "rollout_metadata":
            meta = x.session_metadata
            sizes = {
                a.actor_id: (a.aabb.size_x, a.aabb.size_y)
                for a in x.actor_definitions.actor_aabb
                if 0 < a.aabb.size_x < math.inf and 0 < a.aabb.size_y < math.inf
            }
            session = meta.session_uuid
            scene = getattr(meta, "scene_id", "")
            box = pose(x.transform_ego_coords_rig_to_aabb)
            if box is not None:
                inv_box = np.linalg.inv(box)
            gt = {
                p.timestamp_us: pose(p.pose)
                for p in x.ego_rig_recorded_ground_truth_trajectory.poses
            }
            info.update(
                steps=meta.n_sim_steps,
                dt_us=meta.control_timestep_us,
                force_gt_us=x.force_gt_duration,
                driver=x.version_ids.egodriver_version.version_id,
            )
        elif tag == "driver_session_request":
            session = x.session_uuid or session
            info["session_seed"] = x.random_seed
        elif tag == "driver_camera_image" and not decisions:
            im = x.camera_image
            if im.image_bytes:
                images.setdefault(im.logical_id, {})[str(im.frame_end_us)] = (
                    hashlib.sha256(im.image_bytes).hexdigest()
                )
        elif tag == "driver_ego_trajectory":
            est.update((p.timestamp_us, pose(p.pose)) for p in x.trajectory.poses)
        elif tag == "actor_poses":
            t = x.timestamp_us
            actors[t] = {a.actor_id: pose(a.actor_pose) for a in x.actor_poses}
            if (box := actors[t].get("EGO")) is not None and inv_box is not None:
                ego[t] = box @ inv_box
        elif tag == "controller_request":
            t, end = x.state.timestamp_us, x.future_time_us
            ref = next(
                (
                    p.pose
                    for p in x.planned_trajectory_in_rig.poses
                    if p.timestamp_us == end
                ),
                None,
            )
            dynamics = x.state.state
            motion[t] = dict(
                vx_mps=dynamics.linear_velocity.x,
                vy_mps=dynamics.linear_velocity.y,
                yaw_rate_deg_s=math.degrees(dynamics.angular_velocity.z),
                ax_mps2=dynamics.linear_acceleration.x,
            )
            control[t, end] = (
                pose(x.state.pose),
                pose(ref),
                bool(x.coerce_dynamic_state),
            )
        elif tag == "controller_return":
            if getattr(x, "states", None):
                state.update(
                    (v.timestamp_us, pose(v.pose_local_to_rig)) for v in x.states
                )
            elif x.pose_local_to_rig.timestamp_us:
                state[x.pose_local_to_rig.timestamp_us] = pose(x.pose_local_to_rig.pose)
        elif tag == "navigation_instruction":
            d = x.debug_info
            details = None
            if x.HasField("debug_info"):
                labels = d.DESCRIPTOR.fields_by_name[
                    "status"
                ].enum_type.values_by_number
                details = dict(
                    status=(
                        labels[d.status].name if d.status in labels else str(d.status)
                    ),
                    remaining_m=(
                        d.remaining_distance_m
                        if math.isfinite(d.remaining_distance_m)
                        else None
                    ),
                    offset_m=(
                        d.route_offset_m if math.isfinite(d.route_offset_m) else None
                    ),
                )
            nav[x.timestamp_us] = (x.instruction_text, details)
        elif tag == "driver_request":
            if pending is not None or x.time_now_us in decisions:
                raise ValueError("Overlapping decisions in ASL")
            if session and x.session_uuid and session != x.session_uuid:
                raise ValueError("Mixed rollout sessions")
            session = x.session_uuid or session
            pending = x.time_now_us
        elif tag == "driver_return":
            if pending is None:
                raise ValueError("Unpaired driver response")
            decisions[pending] = x
            pending = None
    if not decisions or pending is not None:
        raise ValueError("No complete decision sequence in this ASL")
    if info.get("dt_us", TICK) != TICK:
        raise ValueError("This diagnostic expects the 100 ms preset")
    if not scene:
        scene = next(
            (
                p.name.split("@")[0]
                for p in path.parents
                if p.name.startswith("clipgt-")
            ),
            "",
        )
    info.update(scene=scene, session=session)
    lo = min(decisions)
    info["handoff_motion"] = motion.get(lo)
    info["footprints_2d"] = footprint_report(actors, sizes, lo, max(decisions) + TICK)
    info["pre_drive_camera_bytes"] = images
    return info, nav, actors, ego, est, control, state, decisions, gt


def rectangles_overlap(a, dims_a, b, dims_b):
    """Separating-axis test on upright boxes centered at the logged AABB poses."""

    def axes(m):
        angle = math.atan2(m[1, 0], m[0, 0])
        c, s = math.cos(angle), math.sin(angle)
        return np.array([[c, s], [-s, c]])

    delta_xy = b[:2, 3] - a[:2, 3]
    if math.hypot(*delta_xy) * 2 >= math.hypot(*dims_a) + math.hypot(*dims_b):
        return False
    u, v = axes(a), axes(b)
    directions = np.vstack((u, v))
    width = np.abs(directions @ u.T) @ dims_a + np.abs(directions @ v.T) @ dims_b
    return bool(np.all(2 * np.abs(directions @ delta_xy) < width - 1e-6))


def footprint_report(actors, sizes, start, end):
    """Diagnostic only. No height filter, interpolation, contact or fault labels."""
    pairs = frames = missing = 0
    hits = {}
    for t, frame in sorted(actors.items()):
        if t < start or t > end:
            continue
        car = frame.get("EGO")
        if car is None or "EGO" not in sizes:
            continue
        frames += 1
        for actor, m in frame.items():
            if actor == "EGO":
                continue
            if m is None or actor not in sizes:
                missing += 1
                continue
            pairs += 1
            if rectangles_overlap(car, sizes["EGO"], m, sizes[actor]):
                hit = hits.setdefault(
                    actor, dict(first_us=t, first_s=(t - start) / 1e6, frames=0)
                )
                hit["frames"] += 1
                hit["last_us"] = t
    return dict(
        ego_frames=frames,
        pairs=pairs,
        missing_pairs=missing,
        overlaps=hits if pairs else None,
    )


def close_actors(a, actor_map):
    if a is None:
        return []
    items = []
    for key, m in actor_map.items():
        if key == "EGO" or m is None:
            continue
        v = planar(relative(a, m))
        if math.hypot(*v[:2]) <= 40:
            items.append([key, *v])
    return sorted(items, key=lambda v: math.hypot(*v[1:3]))[:8]


def poses_at(traj, t, origin):
    poses = {p.timestamp_us: p.pose for p in traj.poses}
    return [planar(relative(origin, pose(poses.get(t + i * TICK)))) for i in SLOTS]


def report(path, root, *, native=False):
    info, nav, actors, ego, est, control, state, decisions, gt = read_asl(path)
    trace = {} if native else trace_for(root, info["session"])
    rows = []
    first_rig = ego.get(min(decisions))
    for i, (t, x) in enumerate(sorted(decisions.items()), 1):
        end = t + TICK
        poses = {p.timestamp_us: p.pose for p in x.trajectory.poses}
        a = est.get(t)
        if a is None:
            a = pose(poses.get(t))
        target = pose(poses.get(end))
        out = poses_at(x.trajectory, t, a)
        origin, ref, coerce = control.get((t, end), (None, None, None))
        local = planar(relative(origin, target))
        ctrl = planar(ref)
        actual = planar(relative(ego.get(t), ego.get(end)))
        returned = planar(relative(origin, state.get(end)))
        step = trace.get(t, {})
        candidates = step.get("candidates", [])
        if not candidates:
            for k, tr in enumerate(x.debug_info.sampled_trajectories):
                candidates.append(dict(k=k, xy_yaw=poses_at(tr, t, a)))
        trace_points = None
        if step:
            trace_points = [
                (
                    [*step["planned_xy"][j - 1], step["planned_yaw_deg"][j - 1]]
                    if j <= step["n"]
                    else None
                )
                for j in SLOTS
            ]
        reasoning = debug_text(x.debug_info.unstructured_debug_info)
        if step.get("selected") is not None and 0 <= step["selected"] < len(candidates):
            reasoning = candidates[step["selected"]].get("cot")
        rec = dict(
            reasoning_text=reasoning,
            i=i,
            t0_us=t,
            ros_seq=step.get("sequence"),
            nav=nav.get(t, (None, None))[0],
            nav_debug=nav.get(t, (None, None))[1],
            relative_to_first_rig=planar(relative(first_rig, ego.get(t))),
            model_nav=step.get("nav"),
            selected_zero_based=step.get("selected"),
            seed=step.get("seed"),
            candidates=candidates,
            driver=out,
            ros_plan=trace_points,
            driver_in_controller=local,
            reference=ctrl,
            ctrl_return=returned,
            realized=actual,
            coerce_dynamic_state=coerce,
            actual_speed_mps=round(math.hypot(*actual[:2]) * 10, 4) if actual else None,
            nearby=close_actors(ego.get(t), actors.get(t, {})),
            gt_offset=planar(relative(ego.get(t), gt.get(t))),
            ros_driver_errors=(
                [delta(r, d) for r, d in zip(trace_points, out, strict=True)]
                if step
                else []
            ),
            driver_reference_error=delta(local, ctrl),
            reference_realized_error=delta(ctrl, actual),
        )
        if step and i == 1:
            info.update(
                frame_hw=step.get("frame_hw"),
                first_capture_us=step.get("capture_us"),
                planner=step.get("planner"),
                first_nav_source=step.get("nav_source"),
                checkpoint=step.get("checkpoint"),
            )
        rows.append(rec)

    times = sorted(decisions)
    lo, hi = times[0], times[-1] + TICK
    zero = next(
        (r for r in rows if re.search(r"\bin 0m\b", r["model_nav"] or r["nav"] or "")),
        None,
    )
    info["min_reference_tick_speed_mps"] = min(
        (
            round(math.hypot(*r["reference"][:2]) * 10, 4)
            for r in rows
            if r["reference"]
        ),
        default=None,
    )
    measured = [r for r in rows if r["actual_speed_mps"] is not None]
    selected = [r["driver"][3] for r in rows if r["driver"][3]]

    def net(series):
        return planar(relative(series.get(lo), series.get(hi)))

    first = rows[0]
    before = control.get((lo - TICK, lo))
    prior = None
    if before:
        origin, ref, sync = before
        prior = dict(
            reference=planar(ref),
            ctrl_return=planar(relative(origin, state.get(lo))),
            realized=planar(relative(ego.get(lo - TICK), ego.get(lo))),
            coerce_dynamic_state=sync,
        )
    first_error = first["reference_realized_error"]
    info.update(
        last_warmup_step=prior,
        first_step=dict(
            coerce_dynamic_state=first["coerce_dynamic_state"],
            reference=first["reference"],
            ctrl_return=first["ctrl_return"],
            realized=first["realized"],
            yaw_error_deg=first_error[1] if first_error else None,
        ),
        decisions=len(rows),
        first_decision_us=lo,
        end_us=hi,
        decision_gaps=sum(b != a + TICK for a, b in zip(times, times[1:])),
        joined_ros_steps=sum(bool(r["ros_seq"]) for r in rows),
        navigation_compared=sum(
            r["nav"] is not None and r["model_nav"] is not None for r in rows
        ),
        nav_mismatches=sum(
            r["nav"] != r["model_nav"]
            for r in rows
            if r["model_nav"] is not None and r["nav"] is not None
        ),
        rows_with_six_candidates=sum(len(r["candidates"]) == 6 for r in rows),
        pose_at_in_0m=zero["relative_to_first_rig"] if zero else None,
        first_in_0m_us=zero["t0_us"] if zero else None,
        remaining_to_last_request_s=(times[-1] - zero["t0_us"]) / 1e6 if zero else None,
        measured_steps=len(measured),
        min_tick_speed_mps=min((r["actual_speed_mps"] for r in measured), default=None),
        below_0_2_mps_s=(
            round(sum(r["actual_speed_mps"] < 0.2 for r in measured) / 10, 1)
            if measured
            else None
        ),
        realized_net_xy_yaw=net(ego),
        recorded_net_xy_yaw=net(gt),
        min_planned_yaw_3s_deg=min((p[2] for p in selected), default=None),
    )
    errors = {
        "ros_to_driver": [
            v for r in rows for v in r["ros_driver_errors"] if v is not None
        ],
        "driver_to_reference": [
            r["driver_reference_error"]
            for r in rows
            if r["driver_reference_error"] is not None
        ],
        "reference_to_realized": [
            r["reference_realized_error"]
            for r in rows
            if r["reference_realized_error"] is not None
        ],
    }
    info["residuals"] = {
        name: dict(n=len(v), max_m_deg=np.max(v, axis=0).tolist() if v else None)
        for name, v in errors.items()
    }
    images = info.pop("pre_drive_camera_bytes")
    return {"summary": info, "rows": rows, "pre_drive_camera_bytes": images}


def find_asl(root, policy, path):
    if path is None:
        policies = ("edge", "gt") if policy == "auto" else (policy,)
        dirs = [
            p for role in policies for p in root.glob(f"{role}-ros-*") if p.is_dir()
        ]
        if not dirs:
            raise ValueError("No local run. Pass one rollout.asl or Wizard directory.")
        path = max(dirs, key=lambda p: p.stat().st_mtime_ns)
    if path.is_file() and path.suffix == ".asl":
        return path
    files = list(path.rglob("rollout.asl"))
    if len(files) != 1:
        raise ValueError(
            f"Expected one rollout.asl in {path}, found {len(files)}. Specify the exact file."
        )
    return files[0]


def paired(data, other):
    # An identical timestamp is necessary for input comparison. After takeover
    # both the car pose and the navigation lookup can diverge.
    a, b = data["summary"], other["summary"]
    if not a["scene"] or a["scene"] != b["scene"]:
        raise ValueError("Different or missing scene IDs. Supply a matching rollout.")
    images = other["pre_drive_camera_bytes"]
    counts = {}
    for cam, frames in data["pre_drive_camera_bytes"].items():
        common = frames.keys() & images.get(cam, {}).keys()
        counts[cam] = dict(
            common=len(common),
            byte_equal=sum(frames[t] == images[cam][t] for t in common),
        )

    def diff(key):
        return (
            (a[key] - b[key]) / 1e6
            if a[key] is not None and b[key] is not None
            else None
        )

    past = {r["t0_us"]: r for r in other["rows"]}
    matched = [(r, past[r["t0_us"]]) for r in data["rows"] if r["t0_us"] in past]
    return dict(
        first_decision_delta_s=diff("first_decision_us"),
        first_zero_delta_s=diff("first_in_0m_us"),
        same_timestamp_pairs=len(matched),
        pre_drive_encoded_camera_frames=counts,
        first_different_nav_us=next(
            (
                r["t0_us"]
                for r, v in matched
                if r["nav"] is not None
                and v["nav"] is not None
                and r["nav"] != v["nav"]
            ),
            None,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("policy", choices=("edge", "gt", "auto"))
    p.add_argument("run", nargs="?", type=Path)
    p.add_argument(
        "--official", type=Path, help="Optional single official rollout or ASL"
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    root = Path("runs")
    path = find_asl(root, args.policy, args.run)
    print("Reading", path)
    data = report(path, root)
    if args.policy == "auto":
        planner = data["summary"].get("planner")
        if planner not in ("edge", "gt"):
            planner = next(
                (
                    role
                    for role in ("edge", "gt")
                    if any(p.name.startswith(role + "-ros-") for p in path.parents)
                ),
                "ros",
            )
        args.policy = planner
    if data["summary"].get("planner") not in (None, args.policy):
        raise ValueError(
            "Planner and ASL do not match. Use the corresponding gt_ros or edge_ros report."
        )
    data["units"] = {
        "xy_yaw": "m forward, m left, deg CCW, relative to current rig",
        "errors": "absolute m, deg",
        "horizons_s": [0.1, 1, 2, 3, 6.4],
        "nearby": "[actor_id, x, y, yaw] nearest 8 centers within 40m. No priority inference.",
        "clock": "simulation us. Times are exact. Null means unavailable.",
        "ctrl_return": "propagated state relative to controller start, before runtime overrides",
        "coerce_dynamic_state": "controller reset request only. It does not imply a forced recorded pose.",
        "footprints_2d": "Sampled actor boxes in the XY plane. No height, contact or liability inference.",
    }
    if args.official:
        other = report(find_asl(root, args.policy, args.official), root, native=True)
        data["comparison"] = paired(data, other)
        data["official"] = other
        print("ROS minus official", json.dumps(data["comparison"], indent=2))
    # Keep reports outside the Wizard directory so comparison does not touch
    # run timestamps or confuse its "latest run" detection.
    if args.out is None:
        dest = root / "ros-reports"
        dest.mkdir(parents=True, exist_ok=True)
        sid = (
            re.sub("[^a-zA-Z0-9_-]", "_", data["summary"]["session"])[:100] or "unknown"
        )
        suffix = "-handoff-paired" if args.official else "-handoff"
        output = dest / f"{args.policy}-{sid}{suffix}.json"
    else:
        output = args.out
    if output.resolve() == path.resolve() or output.suffix.lower() != ".json":
        raise ValueError("Use a JSON output path")
    output.write_text(
        json.dumps(data, allow_nan=False, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(data["summary"], indent=2, ensure_ascii=False))
    if not data["summary"]["joined_ros_steps"]:
        print("No ROS plan trace for this session. Only the ASL is available.")
    print("Report:", output.resolve())


if __name__ == "__main__":
    main()
