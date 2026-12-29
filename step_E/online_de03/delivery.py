"""Counterfactual original reference in the same time and wire frames as OUT."""

from pathlib import Path
import os, sys
from types import SimpleNamespace
from .proof import physics
import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_utils.geometry import (
    Trajectory,
    trajectory_from_grpc,
    trajectory_to_grpc,
    pose_from_grpc,
)
from a_pilot.native import payload_hash as digest
from step_C.online_c02.validate import job_for, parsed, ref_errors
from step_C.online_c02.local import P, read, load, rows, write, require
from .reference import local_arrays


def inspect(label):
    job = job_for(label)
    src = P / "reviews" / label
    require(read(src / "gate.json")["status"] == "PASS", "gate")
    rec, off = parsed(job)
    slots = physics(job, SimpleNamespace(**read(job / "request.json")["clock"]), rec)
    return verify_requests(label, src, rec, off, slots)


def verify_requests(label, src, rec, off, slots, folder=None):
    verification = []
    previous_true = None
    data = load(src / "native.npz")
    for i, r in enumerate(v for v in rows(src / "pilot.csv") if v["issued"] == "1"):
        t = int(r["t0_us"])
        s = rec[t]
        q = s["ctrl"]
        original = s["response"].debug_info.sampled_trajectories[int(r["parent_idx"])]
        est = s["sensed"][0]
        sent_pose = pose_from_grpc(q.state.pose)
        true = sent_pose
        if i:
            corrected = trajectory_from_grpc(slots[t - 100000][2].ego_trajectory_aabb)
            actual_pose = corrected.transform(off.inverse(), is_relative=True)
            true = actual_pose.last_pose
            est = pose_from_grpc(s["end"].states[-1].pose_local_to_rig_estimated)
        before = pose_from_grpc(rec[t - 100000]["ctrl"].state.pose)
        times = np.array([t - 100000, t], np.uint64)
        pose_tr = Trajectory.from_poses(times, [previous_true if i else before, true])
        previous_true = true
        start = pose_tr.interpolate_pose(t)
        tapped = Trajectory.from_poses(times, [before, sent_pose])
        delta = tapped.last_pose.inverse() @ tapped.interpolate_pose(t)

        def wire(plan):
            drive = plan.transform(est.inverse()).transform(true)
            return trajectory_to_grpc(drive.transform(start.inverse()))

        parent = wire(trajectory_from_grpc(original))
        if r["out_method"] == "P":
            expected = parent
        else:
            a = local_arrays(
                t,
                data["t"][i, 1:],
                dict(x=data["out_x"][i], r=data["out_r"][i]),
                r["out_hash"],
            )
            expected = wire(Trajectory(*a).transform(est))
        actual = q.planned_trajectory_in_rig

        def gap(msg, x, quat):
            tr = trajectory_from_grpc(msg)
            return ref_errors(tr.positions, tr.quaternions, x, Rotation.from_quat(quat))

        pos, angle = gap(expected, data["req_x"][i], data["req_q"][i])
        p_pos, p_rad = gap(parent, data["req_x"][i], data["req_q"][i])
        p_mpc, p_angle = gap(parent, data["mpc_x"][i], data["mpc_q"][i])
        out_mpc, out_angle = gap(expected, data["mpc_x"][i], data["mpc_q"][i])
        require(
            max(
                pos, angle, p_mpc if r["out_method"] == "P" else 0.0, out_mpc, out_angle
            )
            < 0.001,
            "wire transform",
        )

        def mpc(msg):
            return trajectory_from_grpc(msg).transform(delta)

        def exact(msg):
            tr = mpc(msg)
            return int(
                np.array_equal(tr.positions, data["mpc_x"][i])
                and np.array_equal(tr.quaternions, data["mpc_q"][i])
            )

        verification.append(
            dict(
                label=label,
                step=i,
                session=r["session"],
                t0_us=t,
                exact_mpc=exact(actual),
                parent_mpc=exact(parent),
                out_mpc=exact(expected),
                parent_wire=digest(parent),
                out_wire=digest(expected),
                request_wire=digest(actual),
                request_exact=int(expected == actual),
                matches_parent=int(parent == actual),
                planned_change=int(r["out_hash"] != r["p_hash"]),
                wire_dp=pos,
                wire_dr=angle,
                p_req_m=p_pos,
                p_req_rad=p_rad,
                p_mpc_m=p_mpc,
                p_mpc_rad=p_angle,
                out_mpc_m=out_mpc,
                out_mpc_rad=out_angle,
                mpc_closer_out=int(p_mpc > out_mpc or p_angle > out_angle),
            )
        )
    if folder is None:
        folder = Path(os.environ["X"]) / "tables" / label
    write(folder / "delivery.csv", verification)
    require(
        all(
            r["request_exact"] and r["exact_mpc"] and r["out_mpc"] for r in verification
        ),
        "wire or tap mismatch",
    )
    new = [r for r in verification if r["planned_change"]]
    print(
        label,
        len(verification),
        "exact",
        sum(v["request_exact"] for v in verification),
        len(new),
        "mpc",
        sum(v["exact_mpc"] for v in verification),
        sum(v["parent_mpc"] for v in new),
        "also parent",
        sum(v["matches_parent"] for v in new),
        "closer",
        sum(v["mpc_closer_out"] for v in new),
        "worst",
        max(v["wire_dp"] for v in verification),
        max(v["wire_dr"] for v in verification),
        flush=True,
    )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        inspect(label)
