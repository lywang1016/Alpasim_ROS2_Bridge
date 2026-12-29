"""Offline runner and verification utilities. Not used in the online selection path."""

import csv
import hashlib
import json
import os
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from a_pilot.native import layout, messages
from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import pose_from_grpc
from assets import CAMERAS

from .clock import DT_US
from .source import Online, Scope, clock_for, manifest, pose, require

RUNS = ("S2", "S4", "S5", "S1c", "S3")
W = Path(os.environ["W"])
P = Path(os.environ["P"])
F = Path(os.environ["F"])
U = Path(os.environ["U"])
G = Path(os.environ["G"])
O = Path(os.environ["O"])
R = Path(os.environ["R"])
N = Path(os.environ["N"])


def read(p):
    return json.loads(Path(p).read_text())


def save(p, d):
    def primitive(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        if isinstance(v, Path):
            return str(v)
        raise TypeError(type(v))

    Path(p).write_text(
        json.dumps(d, ensure_ascii=False, default=primitive, allow_nan=False, indent=2) + "\n"
    )


def rows(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rs, fields=None):
    rs = list(rs)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rs for k in row))
    with Path(p).open("w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n", restval="NA")
        w.writeheader()
        for r in rs:
            w.writerow(
                {
                    k: "NA"
                    if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v)
                    else v
                    for k, v in r.items()
                }
            )


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def config(p):
    return yaml.safe_load(Path(p).read_text())


def a_job(r):
    (row,) = [x for x in rows(W / "raw/jobs.csv") if x["run"] == r]
    require(row["batch_id"] == W.name, "batch")
    return W / "raw" / row["job_dir"]


def get_source(r):
    old = a_job(r)
    proof = read(old / "binding.json")
    (plan,) = [x for x in rows(W / "audit/rerun_plan.csv") if x["run"] == r]
    cfg = config(old / "native/generated-user-config-0.yaml")
    sim = cfg["simulation_config"]
    asset = U / (plan["uuid"] + ".usdz")
    require(proof["asset_sha256"] == plan["usdz_sha256"] == sha(asset), "USDZ")
    require(
        sim["route_generator_type"] == "RECORDED"
        and sim["physics_update_mode"] == "EGO_ONLY"
        and cfg["endpoints"]["trafficsim"]["skip"]
        and cfg["smooth_trajectories"]
        and sim["skip_driver_during_force_gt"]
        and sim["planner_delay_us"] == 0,
        "traffic or policy",
    )
    require(
        sim["control_timestep_us"] == DT_US and [c["logical_id"] for c in sim["cameras"]] == CAMERAS,
        "sensors",
    )
    art = Artifact(str(asset), _smooth_trajectories=cfg["smooth_trajectories"])
    rig = art.rig
    render = int(rig.first_camera_frame_end_us(CAMERAS))
    ctx = int(rig.trajectory.time_range_us.start)
    end = int(rig.trajectory.time_range_us.stop) - 1
    steps = min(sim["n_sim_steps"], (end - render) // DT_US)
    clock = clock_for(render, render, end, sim["force_gt_duration_us"], DT_US, steps)
    tr = art.traffic_objects
    clipped = tr.clip_trajectories(ctx, clock.source_last + 1, exclude_empty=True)
    objects = clipped.filter_short_trajectories(sim["min_traffic_duration_us"])
    with zipfile.ZipFile(asset) as f:
        entries = pl.read_parquet(BytesIO(f.read("clipgt/drivable_space.parquet")))[
            "drivable_space"
        ].to_list()
        require(
            sum(len(x["location"]) for x in entries) == 0 and art.map.road_edges, "recheck road source"
        )
    info = manifest(clock) | dict(
        run=r,
        scene=asset.name,
        asset_sha=proof["asset_sha256"],
        clip=proof["scene"],
        render=render,
        scene_first=ctx,
        recording_last=end,
        requested=sim["n_sim_steps"],
        available=steps,
        forced=sim["force_gt_duration_us"],
        min_life_us=sim["min_traffic_duration_us"],
        raw_tracks=len(tr),
        clipped_tracks=len(clipped),
        objects=len(objects),
        map_source=art.map_source,
        surface="EMPTY_LAYER",
    )
    return clock, objects, art.map, info


def read_actors(job, clock, keys):
    out = np.full((clock.source_last - clock.first) // DT_US + 1, np.nan)
    tracks = np.full((len(out), len(keys), 7), np.nan)
    raw = layout(job / "native")
    where = {k: i for i, k in enumerate(keys)}
    for e in messages(raw["asl"]):
        if e.WhichOneof("log_entry") != "actor_poses":
            continue
        a = e.actor_poses
        if a.timestamp_us < clock.first:
            continue
        i, j = divmod(a.timestamp_us - clock.first, DT_US)
        require(j == 0 and i < len(out) and np.isnan(out[i]), "ASL actor clock")
        out[i] = a.timestamp_us
        for obj in a.actor_poses:
            if obj.actor_id == "EGO":
                continue
            k = where[obj.actor_id]
            require(np.isnan(tracks[i, k, 0]), "duplicate id")
            tracks[i, k] = pose(pose_from_grpc(obj.actor_pose))
    return tracks, np.isfinite(out)


def meta_for(job, clock, objects, vm, info):
    m = next(messages(layout(job / "native")["asl"])).rollout_metadata
    sid = m.session_metadata.session_uuid
    require(m.session_metadata.nre_uuid + ".usdz" == info["scene"], "clip")
    scope = Scope(info["scene"], sid, info["asset_sha"])
    sizes = {
        o.actor_id: [o.aabb.size_x, o.aabb.size_y, o.aabb.size_z]
        for o in m.actor_definitions.actor_aabb
    }
    online = Online(
        scope,
        clock,
        objects,
        vm,
        sizes.pop("EGO"),
        pose(pose_from_grpc(m.transform_ego_coords_rig_to_aabb)),
    )
    require(
        set(sizes) == set(online.world.keys)
        and np.array_equal([sizes[k] for k in online.world.keys], online.world.sizes),
        "actor size",
    )
    return online
