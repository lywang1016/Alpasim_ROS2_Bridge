"""Native execution and raw evidence boundary shared by smoke and formal dispatch."""

import time
from pathlib import Path

import assets
import deploy
import native_run
import numpy as np
from a_pilot.common import readj, savej
from alpasim_utils.artifact import Artifact
from release import FORMAL, PROTOCOL_ID, clean, require

from step_C.online_c02.clock import DT_US, Clock


def clock_for(asset, row, timing):
    # Same clipped source as UnboundRollout and DE05. The terminal request is diagnostic.
    obj = Artifact(asset["path"], _smooth_trajectories=True)
    rig = obj.rig
    render = int(rig.first_camera_frame_end_us(assets.CAMERAS))
    end = int(rig.trajectory.time_range_us.stop) - 1
    total = min(timing["requested"], (end - render) // DT_US)
    last = render + total * DT_US
    require(
        render == timing["first_render_us"]
        and last <= end
        and total == timing["total"],
        "unbound clock",
    )
    clock = Clock(render + timing["forced"] * DT_US, last - DT_US, last)
    require(
        clock.intervals > 0 and clock.nodes + clock.tail == timing["expected"],
        "native duration",
    )
    ego = np.asarray(rig.trajectory.timestamps_us, dtype=np.int64)
    gaps = np.diff(ego)
    require(
        ego[0] <= render
        and ego[-1] >= last
        and np.all(gaps > 0)
        and gaps.max() < 1.5 * DT_US,
        "discontinuous original rig",
    )
    tracks = obj.traffic_objects
    max_gap = 0
    for key in tracks:
        t = tracks[key].trajectory
        stamps = np.asarray(t.timestamps_us, dtype=np.int64)
        steps = np.diff(stamps)
        require(
            len(stamps) and np.all(steps > 0) and key != "EGO", "invalid traffic life"
        )
        max_gap = max(max_gap, int(steps.max(initial=0)))
        # A sparse native track is evaluated only inside its original continuous lifetime.
        ticks = np.arange(clock.first, clock.source_last + 1, DT_US)
        ticks = ticks[(ticks >= stamps[0]) & (ticks <= stamps[-1])]
        if len(ticks):
            tr = t.interpolate(ticks.astype(np.uint64))
            require(
                np.isfinite(tr.positions).all() and np.isfinite(tr.quaternions).all(),
                "traffic gap",
            )
    return dict(
        first=clock.first,
        source_last=last,
        planned_last=clock.planned_last,
        last=clock.last,
        nodes=clock.nodes,
        intervals=clock.intervals,
        tail=clock.tail,
        dt=DT_US,
        run=row["scene_id"],
        scene=Path(asset["path"]).name,
        asset_sha=asset["sha256"],
        recording_last=end,
        render=render,
        tracks=len(tracks),
        max_track_gap_us=max_gap,
        max_ego_gap_us=int(gaps.max()),
    )


def record(job, row, cfg, health, stage, guard):
    require(clean() == health["bridge"], "release changed")
    host = cfg["host"]
    repo = host["native"]
    store = cfg["storage"]
    scene = {k: row[k] for k in FORMAL[0]}
    asset = assets.acquire(repo, store["usdz"], scene, True, guard)
    task = dict(
        scene=scene,
        requested_seed=row["seed"],
        identity=dict(protocol=PROTOCOL_ID, replicate_id=1),
    )
    savej(
        job / "request.json",
        dict(
            dispatch=row,
            asset=asset,
            bridge=health["bridge"],
            software=health["software"],
        ),
    )
    begin_launch = time.monotonic()
    settings = native_run.prepare(
        repo, host["hf_home"], job, task, asset, health["gpu"]["uuid"]
    )
    times = readj(job / "plan" / (row["scene_id"] + "-timing.json"))
    clock = clock_for(asset, row, times)
    savej(job / "clock.json", clock)
    deploy.local_network(job, settings)
    deploy.overlay(job, settings, row["world"], clock, row["group"], repo, stage)
    print(
        "START",
        row["mode"],
        row["group"],
        row["scene_id"],
        clock["intervals"],
        settings["project"],
        flush=True,
    )
    guard()
    savej(job / "started.json", dict(ns=time.time_ns()))
    try:
        native_run.execute(job, settings, guard)
    except Exception:
        guard()
        if (job / "live/no_output.json").exists():
            savej(
                job / "stopped.json",
                dict(
                    ns=time.time_ns(), launcher_wall_s=time.monotonic() - begin_launch
                ),
            )
        raise
    savej(
        job / "returned.json",
        dict(ns=time.time_ns(), launcher_wall_s=time.monotonic() - begin_launch),
    )
    print("NATIVE RETURN", row["group"], row["revision"], flush=True)
