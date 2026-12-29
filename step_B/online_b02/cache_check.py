"""Offline verification of the Edge previous-plan cache with the actual six raw samples."""

import sys

import numpy as np
from alpasim_driver.models.trajectory_selection import (
    TrajectorySelectionStrategy,
    plan_in_local_frame,
    select_trajectory,
)

from scipy.spatial.transform import Rotation

from step_C.online_c02.datasets import X, stream
from step_C.online_c02.local import P, config, load, read, require, rows, write
from step_C.online_c02.validate import job_for, parsed, ref_errors


def check(label):
    gate = read(P / "reviews" / label / "gate.json")
    require(gate["status"] == "PASS", "unverified session")
    job = job_for(label)
    path = X / "tables" / label
    q = rows(path / "choices.csv")
    params = config(job / "native/driver-config.yaml")["model"]["trajectory_selection"]
    params["strategy"] = TrajectorySelectionStrategy(params["strategy"])
    require(
        params["strategy"] == TrajectorySelectionStrategy.CLOSEST_LATERAL,
        "selection strategy",
    )
    traffic, _ = parsed(job)
    trace = stream(job, "model")
    original = sent = None
    out = []
    for i, d in enumerate(q):
        t = int(d["t0_us"])
        sdk = load(job / "trace" / f"sdk_{t}.npz")
        stamps = np.arange(1, 65, dtype=np.uint64) * 100000 + t
        pose = traffic[t]["sensed"][0]
        xyz, rot = sdk["xyz"], sdk["rot"]
        require(
            trace[t]["previous_id"] == (t - 100000 if i else None), "previous clock"
        )
        pos = ang = alt_pos = alt_ang = None
        if i:

            def gap(plan):
                np.testing.assert_array_equal(sdk["previous_t"], plan.timestamps_us)
                return ref_errors(
                    sdk["previous_xyz"],
                    sdk["previous_q"],
                    plan.positions,
                    Rotation.from_quat(plan.quaternions),
                )

            pos, ang = gap(original)
            alt_pos, alt_ang = gap(sent)
            require(max(pos, ang) < 0.001, ("Edge cache mismatch", t, pos, ang))
        else:
            require(not any(k.startswith("previous_") for k in sdk), "cache not fresh")

        def select(previous):
            return select_trajectory(
                candidate_positions=xyz,
                candidate_timestamps_us=stamps,
                previous_plan_in_local=previous,
                pose_local_to_rig_t0=pose,
                **params,
            )

        edge = select(original)
        alt = select(sent)
        require(edge == int(d["edge"]), (label, i, edge, d["edge"]))
        out.append(
            {
                k: d[k]
                for k in (
                    "group",
                    "run",
                    "session",
                    "step",
                    "t0_us",
                    "terminal",
                    "edge",
                    "winner",
                    "sent",
                )
            }
            | dict(
                previous_edge=q[i - 1]["edge"] if i else None,
                previous_sent=q[i - 1]["sent"] if i else None,
                previous_id=trace[t]["previous_id"],
                cache_vs_edge_m=pos,
                cache_vs_edge_rad=ang,
                cache_vs_sent_m=alt_pos,
                cache_vs_sent_rad=alt_ang,
                replay_original=edge,
                if_previous_sent=alt,
                would_differ=int(alt != edge),
            )
        )
        original = plan_in_local_frame(xyz[edge], rot[edge], stamps, pose)
        if d["sent"] != "NA":
            k = int(d["sent"])
            sent = plan_in_local_frame(xyz[k], rot[k], stamps, pose)
    write(path / "edge_cache.csv", out)
    print(
        label,
        len(out),
        "original Edge index matches; substituting previous sent trajectory would change",
        sum(z["would_differ"] for z in out),
        "indices",
    )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        check(label)
