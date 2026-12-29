"""Only after seal. Reconstruct independent B sessions from the completed local ASL."""

import numpy as np
from alpasim_utils.geometry import pose_from_grpc

from step_C.online_c02.local import DT_US, G, layout, load, messages, read, require, sha
from step_C.online_c02.validate import lines
from step_C.online_c02.world import RearAxle

from .binding import arrays, box, dimensions, new_session, observation, pose


def seal(job):
    expected = read(job / "sealed.json")
    require(sha(job / "sealed.json") == read(job / "finished.json")["seal"], "broken seal")
    for k, h in expected.items():
        require(sha(job / k) == h, k)
    approved = read(G / "container.json")
    ext = job / "extension"
    require(
        {str(p.relative_to(ext)): sha(p) for p in ext.rglob("*") if p.is_file()}
        == approved["bundle"]
        == read(job / "setup/verified.json")["extension"],
        "active code",
    )
    mounts = read(job / "setup/containers.json")["mounts"]
    require(mounts["runtime-0"]["/opt/b02"] == [str(ext), False], "bundle mount")
    require(
        all("/opt/b02" not in m for k, m in mounts.items() if k != "runtime-0"), "extension scope"
    )
    for group in mounts.values():
        for src, _ in group.values():
            require(
                not any(
                    x in src for x in ("C01_2026", "C02_2026", "A01R_2026", "B01_2026", "review/")
                ),
                "archive mount",
            )
    require(
        read(job / "live/start.json")["origins"]
        == approved["paths"]
        == read(job / "live/complete.json")["origins"],
        "module origin",
    )


def frames(job, scope, clock):
    log = iter(messages(layout(job / "native")["asl"]))
    meta = next(log).rollout_metadata
    require(meta.session_metadata.session_uuid == scope.session, "session UUID")
    specs = {
        a.actor_id: (dimensions(a.aabb), a.actor_label) for a in meta.actor_definitions.actor_aabb
    }
    result = {}
    for msg in log:
        if msg.WhichOneof("log_entry") != "actor_poses":
            continue
        row = msg.actor_poses
        t = int(row.timestamp_us)
        if t < clock.first - 20 * DT_US:
            continue
        require(t not in result and t <= clock.last, "extra or duplicate frame")
        objects = [box(a, *specs[a.actor_id]) for a in row.actor_poses if a.actor_id != "EGO"]
        result[t] = observation(scope, t, objects)
    require(
        list(result) == list(range(clock.first - 20 * DT_US, clock.last + 1, DT_US)), "frame gaps"
    )
    offset = pose(pose_from_grpc(meta.transform_ego_coords_rig_to_aabb))
    return result, specs["EGO"][0], offset


def verify_frames(job, mode, run, scope, clock, stream):
    evidence = lines(job / "live/observations.jsonl")
    rows = []
    previous = 0
    for frame, rec in zip(stream.values(), evidence, strict=True):
        step = (frame.t_us - clock.first) // DT_US
        path = job / "live" / f"frame_{step:03d}.npz"
        require(
            sha(path) == rec["sha256"]
            and rec["session"] == scope.session
            and rec["step"] == step
            and rec["t_us"] == frame.t_us
            and rec["objects"] == len(frame.boxes),
            "committed observation",
        )
        stored = load(path)
        require(
            int(stored["t_us"]) == frame.t_us
            and previous < rec["begin"] <= rec["ready"] <= rec["written"],
            "commit sequence",
        )
        for k, v in arrays(frame).items():
            np.testing.assert_array_equal(v, stored[k], err_msg=f"{step} {k}")
        previous = rec["written"]
        rows.append(
            dict(
                group=mode,
                run=run,
                **rec,
                t0_us=frame.t_us,
                warmup=int(step < 0),
                observed_through_us=frame.t_us,
                frames=min(21, step + 21),
                max_pose_error=0,
                identity_mismatch=0,
                observation_ms=(rec["ready"] - rec["begin"]) / 1e6,
                observation_write_ms=(rec["written"] - rec["ready"]) / 1e6,
            )
        )
    return rows


def compare_choice(choice, stored):
    b = choice.decision
    fc = b.forecast
    snap = fc.snapshot
    require(fc.frames_available == 21, "warm-up")
    for name, val in dict(
        keys=np.array(snap.keys, dtype=str),
        sizes=snap.sizes,
        ch=snap.channels,
        counts=fc.observations,
        times=snap.times,
    ).items():
        np.testing.assert_array_equal(stored[name], val, err_msg=name)
    return dict(
        velocity_max=float(np.max(abs(stored["vel"] - fc.velocity_xy), initial=0.0)),
        forecast_max=float(np.max(abs(stored["poses"] - snap.poses), initial=0.0)),
    )


def prefixes(job, scope, clock, mode, run, vm, size, offset, stream, inputs, seq):
    result = []
    for stop in (0, clock.nodes // 2, clock.nodes - 1):
        session = new_session(scope, clock, mode, vm, size, offset)
        cutoff = clock.first + stop * DT_US
        prefix = {t: x for t, x in stream.items() if t <= cutoff}
        for t, frame in prefix.items():
            session.observe(frame)
            if t >= clock.first:
                q = session.choose(RearAxle(scope, t, inputs[t][0]), *inputs[t][1:])
        require(
            q.step == stop
            and q.decision.winner == seq[stop]["winner"]
            and q.intended == seq[stop]["sent"],
            "prefix intent",
        )
        z = load(job / "live" / f"choice_{stop:03d}.npz")
        gaps = compare_choice(q, z)
        for k in ("obs", "road", "om", "rm"):
            np.testing.assert_array_equal(z[k], q.decision.query["layers"][k])
        ds = float(np.max(abs(z["S"] - q.decision.scores.s)))
        dq = float(np.max(abs(z["Q"] - q.decision.scores.q)))
        require(max(ds, dq, *gaps.values()) < 1e-8, "prefix mismatch")
        result.append(
            dict(
                group=mode,
                run=run,
                session=scope.session,
                step=stop,
                t0_us=cutoff,
                latest_us=max(prefix),
                frames=len(prefix),
                winner=q.decision.winner,
                S_max=ds,
                Q_max=dq,
                **gaps,
                agree=1,
            )
        )
    return result
