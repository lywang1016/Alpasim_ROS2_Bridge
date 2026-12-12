# SPDX-License-Identifier: Apache-2.0
"""ROS wire format shared by the two lockstep planners. All times are simulation times."""
import json
import math
import re
from pathlib import Path

import numpy as np

PERIOD = 100_000_000
PROTOCOL = "alpasim_ros_step_v2"
STEP = "/alpasim/planning/step/"
TRAJECTORY = "/alpasim/planning/ego/trajectory"


def stamp(dst, ns):
    dst.sec, dst.nanosec = divmod(int(ns), 1_000_000_000)


def make_message(req, values, Trajectory, Point, requested=64):
    gt = req["planner"] == "gt"
    if req["planner"] not in ("edge", "gt") or req["protocol"] != PROTOCOL:
        raise ValueError("Unrecognized ROS policy")
    count = len(values["xyz"])
    if not (1 <= count <= requested <= 64) or (not gt and count != 64):
        raise ValueError("Unexpected plan length")
    msg = Trajectory()
    anchor = req["anchor_ns"]
    stamp(msg.reference_stamp, anchor)
    msg.pose_frame_id = msg.dynamics_frame_id = "base_link"
    msg.source = (
        Trajectory.SOURCE_RECORDING_GROUND_TRUTH
        if gt
        else Trajectory.SOURCE_MODEL_PLANNING
    )
    msg.producer = ("ground_truth_replay/" if gt else "alpamayo2_edge/") + req[
        "request_id"
    ]
    msg.is_model_generated, msg.force_gt_active = not gt, False
    stamp(msg.actual_duration, count * PERIOD)
    stamp(msg.requested_duration, requested * PERIOD)
    for i in range(count):
        pt = Point()
        offset = (i + 1) * PERIOD
        stamp(pt.time_from_reference, offset)
        stamp(pt.stamp, anchor + offset)
        for vec, key in [
            (pt.pose.position, "xyz"),
            (pt.linear_velocity, "vel"),
            (pt.linear_acceleration, "acc"),
        ]:
            vec.x, vec.y, vec.z = map(float, values[key][i])
        q = pt.pose.orientation
        q.x, q.y, q.z, q.w = map(float, values["quat"][i])
        pt.yaw, pt.speed = float(values["yaw"][i]), float(values["speed"][i])
        pt.yaw_rate, pt.yaw_acceleration = float(values["yaw_rate"][i]), float(
            values["yaw_acc"][i]
        )
        msg.points.append(pt)
    return msg


def record_plan(req, values, **extra):
    """Compact enough to share without images, weights or ASL recordings."""
    sid = req["session_uuid"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", sid):
        raise ValueError("Invalid simulation session id")
    directory = Path("runs/ros-plans")
    directory.mkdir(parents=True, exist_ok=True)
    row = {
        k: req[k]
        for k in ("session_uuid", "request_id", "sequence", "planner", "scene_id")
    }
    row.update(
        t0_us=req["anchor_ns"] // 1000,
        n=len(values["xyz"]),
        planned_yaw_deg=np.degrees(values["yaw"]).round(5).tolist(),
        planned_xy=np.asarray(values["xyz"])[:, :2].round(5).tolist(),
        **extra,
    )
    file = directory / f"{sid}.jsonl"
    with file.open("a", encoding="utf-8") as dst:
        dst.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")
    return file


def candidate_stats(result):
    positions = np.asarray(
        result.get("candidate_xyz", [result.get("xyz")]), dtype=float
    )
    rotations = np.asarray(
        result.get("candidate_rot", [result.get("rot")]), dtype=float
    )
    out = []
    for i, (xyz, rot) in enumerate(zip(positions, rotations, strict=True)):
        yaw = np.degrees(np.unwrap(np.arctan2(rot[:, 1, 0], rot[:, 0, 0])))
        distances = np.linalg.norm(
            np.diff(xyz[:, :2], axis=0, prepend=np.zeros((1, 2))), axis=1
        )
        out.append(
            dict(
                k=i,
                yaw_deg=[round(float(yaw[j - 1]), 3) for j in (1, 10, 20, 30, 64)],
                travel_m=[
                    round(math.fsum(distances[:j]), 3) for j in (1, 10, 20, 30, 64)
                ],
                cot=result.get("cot", [None] * len(positions))[i],
            )
        )
    return out
