"""Independent checks of the sealed runtime, controller-to-physics handover and Edge cache."""

import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_driver.models.trajectory_selection import (
    TrajectorySelectionStrategy,
    plan_in_local_frame,
    select_trajectory,
)
from alpasim_utils.geometry import Trajectory, trajectory_from_grpc, pose_from_grpc
from a_pilot.native import payload_hash as digest
from step_C.online_c02.local import (
    G,
    config,
    layout,
    load,
    messages,
    read,
    require,
    sha,
    pose,
)
from step_C.online_c02.source import errors
from step_C.online_c02.validate import ref_errors


def seal(job, mode):
    checks = read(job / "sealed.json")
    require(sha(job / "sealed.json") == read(job / "finished.json")["seal"], "seal")
    for name, expected in checks.items():
        require(sha(job / name) == expected, ("sealed file changed", name))
    approved = read(G / f"container_{mode}.json")
    settings = read(job / "setup/verified.json")
    ext = job / "extension"
    manifest = {str(p.relative_to(ext)): sha(p) for p in ext.rglob("*") if p.is_file()}
    require(manifest == settings["extension"] == approved["bundle"], "runtime drift")
    mounts = read(job / "setup/containers.json")["mounts"]
    for svc, group in mounts.items():
        if svc == "runtime-0":
            require(group["/opt/de03"] == [str(ext), False], "runtime mount")
        else:
            require("/opt/de03" not in group, "scope")
        for src, _ in group.values():
            require(
                not any(
                    x in src
                    for x in (
                        "C01_20",
                        "C02_20",
                        "A01R_20",
                        "B01_20",
                        "B02_20",
                        "E02_ST_",
                        "E01_R2_",
                        "reviews/",
                    )
                ),
                ("archive", src),
            )
    for f in ["start", "complete"]:
        header = read(job / "live" / (f + ".json"))
        require(header["origins"] == approved["paths"], "loaded sources")
        so = header["libraries"]
        require(
            len(so) == 3
            and "/opt/de03/span.so" in so
            and "/opt/de03/e02.so" in so
            and any(x.endswith("/layers.so") for x in so),
            "loaded kernels",
        )
    if mode == "D":
        require(
            "step_C/online_c02/source.py" not in manifest
            and "class RecordedWorld"
            not in (ext / "step_C/online_c02/world.py").read_text(),
            "traffic isolation",
        )
    return checks


def physics(job, clock, rec):
    slots = {}
    for order, msg in enumerate(messages(layout(job / "native")["asl"])):
        kind = msg.WhichOneof("log_entry")
        if kind == "driver_session_request":
            require(
                msg.driver_session_request.random_seed
                == read(job / "request.json")["seed"],
                "seed",
            )
        if kind == "physics_request":
            p = msg.physics_request
            start = p.now_us
            if start >= clock.first:
                require(
                    start not in slots
                    and p.future_us == start + 100000
                    and not p.other_objects,
                    "physics request",
                )
                slots[start] = [p, order]
        if kind == "physics_return" and start >= clock.first:
            slots[start].extend([msg.physics_return, order])
    require(
        list(slots) == list(range(clock.first, clock.last, 100000)),
        "missing physics data",
    )
    return slots


def transition(s, after, slot, offset, post, nxt, t):
    p, j, response, k = slot
    returned = after["end"]
    (end,) = returned.states
    require(
        s["ctrl_order"] < after["end_order"] < j < k < after["body_order"],
        "execution event order",
    )
    pre = trajectory_from_grpc(p.ego_data.ego_trajectory_aabb)
    corrected = trajectory_from_grpc(response.ego_trajectory_aabb)
    require(
        end.timestamp_us == int(post["timestamp_us"]) == t + 100000
        and list(pre.timestamps_us) == list(corrected.timestamps_us) == [t + 100000],
        "physics clock",
    )
    result = pose_from_grpc(end.pose_local_to_rig)
    expected = Trajectory.from_poses(pre.timestamps_us, [result]).transform(
        offset, is_relative=True
    )
    err1 = ref_errors(
        pre.positions,
        pre.quaternions,
        expected.positions,
        Rotation.from_quat(expected.quaternions),
    )
    err2 = errors(pose(corrected.last_pose)[None], after["body"][None])
    rig = corrected.transform(offset.inverse(), is_relative=True)
    err3 = errors(pose(rig.last_pose)[None], nxt[None])
    dv = abs(end.dynamic_state.linear_velocity.x - float(post["vx"]))
    require(
        max(*err1, *err2, *err3, dv) < 0.001,
        ("state handover", t, err1, err2, err3, dv),
    )
    return dict(
        controller_reply=digest(returned),
        physics_in=digest(p),
        physics_out=digest(response),
        reply_to_ground_m=err1[0],
        reply_to_ground_rad=err1[1],
        physics_to_body_m=err2[0],
        physics_to_body_rad=err2[1],
        physics_to_next_m=err3[0],
        physics_to_next_rad=err3[1],
        speed_error=dv,
        correction_m=np.linalg.norm(pre.positions - corrected.positions),
        ground_in_order=j,
        ground_out_order=k,
        pre_x=result.vec3[0],
        pre_y=result.vec3[1],
        pre_z=result.vec3[2],
    )


def cache(job, seq, rec, model):
    params = config(job / "native/driver-config.yaml")["model"]["trajectory_selection"]
    params["strategy"] = TrajectorySelectionStrategy(params["strategy"])
    require(
        params["strategy"] == TrajectorySelectionStrategy.CLOSEST_LATERAL,
        "native strategy",
    )
    original = sent = None
    out = []
    for i, choice in enumerate(seq):
        t = choice["t0_us"]
        sdk = load(job / "trace" / f"sdk_{t}.npz")
        est = rec[t]["sensed"][0]
        xyz, rot = sdk["xyz"], sdk["rot"]
        ts = np.arange(1, 65, dtype=np.uint64) * 100000 + t
        m = model[t]
        require(
            m["previous_id"] == (t - 100000 if i else None)
            and m["inference_count"] == i,
            "cache sequence",
        )
        if i:

            def gap(tr):
                np.testing.assert_array_equal(sdk["previous_t"], tr.timestamps_us)
                return ref_errors(
                    sdk["previous_xyz"],
                    sdk["previous_q"],
                    tr.positions,
                    Rotation.from_quat(tr.quaternions),
                )

            dp, dr = gap(original)
            dpa, dra = gap(sent)
            require(max(dp, dr) < 0.001, "cache was replaced")
        else:
            require(not any(k.startswith("previous_") for k in sdk), "cold cache")
            dp = dr = dpa = dra = None

        def pick(prev):
            return select_trajectory(
                candidate_positions=xyz,
                candidate_timestamps_us=ts,
                previous_plan_in_local=prev,
                pose_local_to_rig_t0=est,
                **params,
            )

        edge, alt = pick(original), pick(sent)
        require(edge == m["index"] == choice["edge"], "native selection changed")
        out.append(
            dict(
                step=i,
                t0_us=t,
                session=choice["session"],
                original=edge,
                alternative=alt,
                previous_id=m["previous_id"],
                cache_vs_edge_m=dp,
                cache_vs_edge_rad=dr,
                cache_vs_out_m=dpa,
                cache_vs_out_rad=dra,
                alternative_diff=int(edge != alt),
            )
        )
        original = plan_in_local_frame(xyz[edge], rot[edge], ts, est)
        if i + 1 < len(seq):
            v = load(job / "live" / f"choice_{i:03d}.npz")
            sent = plan_in_local_frame(v["OUT_x"], v["OUT_r"], ts, est)
    return out
