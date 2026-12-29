"""Reconstruct a technical unknown from the failed session without filling any mask."""

import sys
from pathlib import Path

import numpy as np
from alpasim_utils.artifact import Artifact
from scipy.spatial.transform import Rotation

from step_B.cv_b01.cv import Box, Frame
from step_C.online_c02.local import (
    F,
    P,
    G,
    U,
    load,
    messages,
    pose_from_grpc,
    read,
    require,
    rows,
    save,
    sha,
    write,
)
from step_C.online_c02.validate import lines
from step_C.online_c02.world import Scope, RearAxle

from step_B.online_b02.binding import Clock, new_session, pose


def inspect(job):
    header = read(job / "live/start.json")
    scope = Scope(**header["scope"])
    label = read(job / "request.json")["label"]
    run = label.split("-")[1]
    sizes = header["size"]
    off = header["offset"]
    v = header["clock"]
    clock = Clock(v["first"], v["planned_last"], v["source_last"])
    failed = lines(job / "live/observations.jsonl")[-1]
    i, t = failed["step"], failed["t_us"]
    require(
        i == len(lines(job / "live/choices.jsonl")) and clock.index(t) == i, "timing"
    )
    dest = G / "technical" / job.name
    dest.mkdir(parents=True, exist_ok=True)
    (asl,) = job.glob("native/rollouts/*/*/rollout.asl")
    manifest = {
        str(p.relative_to(job)): sha(p)
        for p in sorted(job.rglob("*"))
        if p.is_file() and not p.is_symlink()
    }
    source = P / "reviews" / label / job.name / "stop_seal.json"
    require(
        header["mode"] == "D"
        and read(source) == manifest
        and "ProtocolError: unknown geometry"
        in (job / "launch.log").read_text(errors="replace"),
        "mask evidence",
    )
    save(dest / "files.json", manifest)
    trace = next(job.glob("trace/model-*.jsonl"))
    m = lines(trace)[-1]
    require(m["t0_us"] == t and not m["fallback"], "SDK")
    sdk = load(job / "trace" / f"sdk_{t}.npz")
    ctrl = rows(next(job.glob("native/controller/alpasim_controller_*.csv")))[-1]
    require(int(ctrl["timestamp_us"]) == t, "controller stamp")
    pos = np.array([ctrl[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")], float)
    rig = None
    sends = []
    for e in messages(asl):
        name = e.WhichOneof("log_entry")
        if name == "actor_poses" and e.actor_poses.timestamp_us == t:
            (actor,) = [a for a in e.actor_poses.actor_poses if a.actor_id == "EGO"]
            p = pose(pose_from_grpc(actor.actor_pose))
            p[:3] -= Rotation.from_quat(p[3:]).apply(off[:3])
            rig = p
        if (
            name == "controller_request"
            and e.controller_request.state.timestamp_us >= clock.first
        ):
            sends.append(int(e.controller_request.state.timestamp_us))
    require(
        rig is not None and sends == list(range(clock.first, t, 100000)),
        "no control at unresolved decision",
    )
    require(not (job / "native/controller" / f"mpc_{t}.npz").exists(), "unexpected tap")
    art = Artifact(str(U / scope.scene), _smooth_trajectories=True)
    engine = new_session(scope, clock, "B", art.map, sizes, off)._planner
    for h in range(-20, i + 1):
        z = load(job / "live" / f"frame_{h:03d}.npz")
        items = tuple(
            Box(k, p, s, c)
            for k, p, s, c in zip(
                z["keys"], z["poses"], z["sizes"], z["channels"], strict=True
            )
        )
        engine.observe(Frame(scope, int(z["t_us"]), items))
    b = engine.backend
    baseline = load(F / "cache" / (run + ".npz"))
    np.testing.assert_array_equal(
        b.mp[3], np.vstack([baseline["lane"], baseline["edge"]])
    )
    q = engine.history.forecast(RearAxle(scope, t, rig))
    decision = b.query(q.snapshot, scope=scope, t_us=t, xyz=sdk["xyz"], rot=sdk["rot"])
    obs = decision["layers"]["om"]
    rm = decision["layers"]["rm"]
    require(
        not obs.any() and np.any(rm == 6) and not decision["known"],
        "technical mask not reproduced",
    )
    detail = []
    for k in range(6):
        for j in range(64):
            center = decision["centers"][k, j]
            detail.append(
                dict(
                    label=label,
                    session=scope.session,
                    step=i,
                    t0_us=t,
                    k=k,
                    edge=int(k == m["index"]),
                    tick=j + 1,
                    x=center[0],
                    y=center[1],
                    z=center[2],
                    anchor_m=decision["layers"]["anchor"][k, j],
                    om=obs[k, j],
                    rm=rm[k, j],
                )
            )
    write(dest / "unscored.csv", detail)
    summary = dict(
        status="technical_exit",
        label=label,
        job=job,
        session=scope.session,
        step=i,
        t0_us=t,
        seed=read(job / "request.json")["seed"],
        edge=m["index"],
        published=len(sends),
        last_control_us=sends[-1],
        counts=np.sum(rm != 0, axis=1),
        earliest=[int(x[0]) + 1 if len(x) else None for x in map(np.flatnonzero, rm)],
        peak_anchor_m=decision["layers"]["anchor"].max(axis=1),
        asl_rig=rig,
        completed_controller_pose=pos,
        asl_sha=sha(asl),
        frame_sha=failed["sha256"],
        sdk_sha=sha(job / "trace" / f"sdk_{t}.npz"),
        unknown_road=int((rm != 0).sum()),
        unknown_obstacle=int((obs != 0).sum()),
        map_samples=len(b.mp[3]),
        planned=clock.nodes,
        planned_intervals=clock.intervals,
        driver_calls=len(lines(trace)),
    )
    save(dest / "failure.json", summary)
    evidence = [
        x
        for x in (job / "launch.log").read_text().splitlines()
        if "unknown geometry at" in x or "Rollout FAILED" in x or "Rollouts failed" in x
    ]
    (dest / "error.log").write_text("\n".join(evidence) + "\n")
    print(
        label,
        i,
        t,
        summary["counts"],
        summary["earliest"],
        summary["peak_anchor_m"],
        "Edge",
        m["index"],
        "emitted",
        len(sends),
        "diff",
        pos[:3] - rig[:3],
    )


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
