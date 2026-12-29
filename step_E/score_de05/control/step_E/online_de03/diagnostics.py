"""After both seals and official scoring, inspect P/OUT against actual non-ego traffic.

Signed road depth uses the unchanged static geometry. Native bumper contacts and
road events remain separate from the full rectangular body and raster tests.
"""

import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_utils.geometry import Trajectory, Pose
from eval.data import RAABB, RenderableTrajectory
from eval.schema import MetricVehicleConfig
from eval.scorers.candidate_trajectory import CandidateWorldScorer
from step_C.online_c02.geometry import trees, first
from step_C.online_c02.world import RearAxle
from step_C.online_c02.local import (
    P,
    F,
    config,
    load,
    layout,
    read,
    rows,
    write,
    require,
    save,
    messages,
    meta_for,
    get_source,
    pose_from_grpc,
)
from step_E.st_e02.geometry import World, map_for

X = Path(os.environ["X"])
BP = Path(os.environ["BP"]) / "return"


def road(static, rig, t):
    empty = dict(
        rig=rig,
        t0=t,
        times=t + 100000 * np.arange(1, 65),
        keys=(),
        actors=np.empty((64, 0, 7)),
        sizes=np.empty((0, 3)),
    )
    world = World(empty, *static)
    grid, gap, mask, _ = world.roads(np.zeros((1, 3)), np.eye(3)[None])
    require(not mask[0], ("current road unknown", t))
    return float(grid[0]), float(gap[0])


def episodes(label, series):
    out = []
    for name in (
        "body_touch",
        "body_halo",
        "grid_touch",
        "grid_halo",
        "offroad",
        "collision_any",
        "fault",
    ):
        flag = np.array([v[name] for v in series], bool)
        starts = np.flatnonzero(flag & ~np.r_[False, flag[:-1]])
        ends = np.flatnonzero(flag & ~np.r_[flag[1:], False])
        for h, (i, j) in enumerate(zip(starts, ends, strict=True)):
            censored = j == len(series) - 1
            event = dict(
                label=label,
                kind=name,
                episode=h,
                at_start=int(i == 0),
                new=int(i > 0),
                repeat=int(h > 0),
                first=i,
                last=j,
                start_us=series[i]["t0_us"],
                last_us=series[j]["t0_us"],
                samples=j - i + 1,
                span_s=(j - i) * 0.1,
                time_to_first_clear_s=None if censored else (j - i + 1) * 0.1,
                clear_step=None if censored else j + 1,
                right_censored=int(censored),
            )
            if name not in ("fault", "collision_any"):
                event["max_rail_depth_m"] = max(
                    0.0, -min(v["gap_m"] for v in series[i : j + 1])
                )
            out.append(event)
    return out


def executed(label, choices, events, static, pilot=None, stopped=None):
    ev = {int(r["ts"]): r for r in events}
    seq = []
    root = P
    if stopped:
        directory = stopped / "live"
    else:
        (finished,) = (root / "runs" / label).glob("*/finished.json")
        directory = finished.parent / "live"
    for i, r in enumerate(choices):
        name = "fault" if stopped and i + 1 == len(choices) else "choice"
        with np.load(directory / f"{name}_{i:03}.npz", allow_pickle=False) as z:
            rig = z["rig"].astype(float)
        ledger = np.asarray(
            [r[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")], np.float32
        )
        np.testing.assert_array_equal(ledger, rig)
        t = int(r["t0_us"])
        dist, gap = road(static, rig, t)
        if pilot is not None and (stopped or i + 1 < len(choices)):
            require(
                gap == float(pilot[i]["t0_gap_m"]),
                ("road gap", i, gap, pilot[i]["t0_gap_m"]),
            )
        seq.append(
            dict(
                label=label,
                session=r["session"],
                step=i,
                t0_us=t,
                gap_m=gap,
                depth_m=max(0.0, -gap),
                grid_m=dist,
                body_touch=int(gap <= 0),
                body_halo=int(gap <= 0.5),
                grid_touch=int(dist <= 0),
                grid_halo=int(dist <= 0.5),
                **{
                    k: int(float(ev[t][k]))
                    for k in ("offroad", "collision_any", "fault")
                },
            )
        )
    return seq


def inspect(label, raw=None, end=None):
    group, run = label.split("-")
    ref = ("C" if group == "E" else "B") + "-" + run
    home = X / "tables" / label
    src = P / "reviews" / label
    gate = read(src / "gate.json")
    job = Path(gate["job"])
    if end is None:
        require(
            gate["status"] == "PASS"
            and read(home / "done.json")["seal"] == gate["seal"],
            "after scoring only",
        )
        raw = layout(job / "native")
    else:
        require(
            gate["status"] == "NO_VALID_OUTPUT" and raw is not None, "aborted source"
        )
    clock, objects, vm, info = get_source(run)
    env = meta_for(job, clock, objects, vm, info)
    meta = next(messages(raw["asl"])).rollout_metadata
    vehicle = MetricVehicleConfig(**config(raw["config"])["vehicle"])
    boxes = {
        a.actor_id: RAABB.from_grpc(a.aabb, vehicle)
        for a in meta.actor_definitions.actor_aabb
    }
    index = trees(env, boxes)
    off = pose_from_grpc(meta.transform_ego_coords_rig_to_aabb)
    scorer = CandidateWorldScorer.__new__(CandidateWorldScorer)
    scorer._lane_polygons = {}
    scorer._lane_unions = {}
    static = map_for(F / "cache" / (run + ".npz"))

    pilot = rows(src / "pilot.csv")
    q = rows(src / "choices.csv")
    actual = executed(
        label,
        q,
        rows(home / "events.csv"),
        static,
        pilot if group in "ED" else None,
        job if end is not None else None,
    )
    require(len(actual)==len(pilot)==gate["nodes"],"support")
    write(home/"road.csv", actual)
    save(home/"segments.json", episodes(label,actual))
    cases = []
    sdk = []
    diagnostics = []
    for i, row in enumerate(pilot):
        tick = int(row["t0_us"])
        z = (
            end
            if end is not None and i + 1 == len(pilot)
            else load(job / "live" / f"choice_{i:03}.npz")
        )
        sx, sr = z["sdk_xyz"].astype("f4"), z["sdk_rot"].astype("f4")
        np.testing.assert_array_equal(sx, z["sdk_xyz"])
        np.testing.assert_array_equal(sr, z["sdk_rot"])
        sdk.append(
            dict(
                x=sx,
                r=sr,
                t=z["times"],
                control=z["control"],
                route=z["route"],
                rig=z["rig"],
                est=z["est"],
                S=z["S"],
                Q=z["Q"],
                F=z["F"],
                first_c=z["first_c"],
                first_r=z["first_r"],
            )
        )
        if i == gate["intervals"]:
            break
        snap = env.world.snapshot(RearAxle(env.scope, tick, z["rig"]))
        world = World(
            dict(
                t0=tick,
                rig=z["rig"],
                times=snap.times,
                keys=snap.keys,
                actors=snap.poses,
                sizes=snap.sizes,
            ),
            *static,
        )
        if group in "BC":
            j=int(row["parent_idx"])
            for k in ("x","r","v","s"):
                z["P_"+k]=z["OUT_"+k]
            for k in ("obs","road","signed_o","signed_r"):
                dest=dict(signed_o="box_o",signed_r="box_r").get(k,k)
                z["P_"+dest]=z["OUT_"+dest]=z[k][j]
        names = ["P", "OUT"]
        xyz = np.stack([z[k + "_x"] for k in names])
        rot = np.stack([z[k + "_r"] for k in names])
        truth = world.query(xyz, rot)
        require(not truth["om"].any() and not truth["rm"].any(), "recorded support")
        current = Pose(z["rig"][:3], z["rig"][3:])
        for h, name in enumerate(names):
            tr = (
                Trajectory(
                    z["times"].astype(np.uint64),
                    xyz[h],
                    Rotation.from_matrix(rot[h]).as_quat(),
                )
                .transform(current)
                .transform(off, is_relative=True)
            )
            poly = RenderableTrajectory(
                tr.timestamps_us, tr.positions, tr.quaternions, boxes["EGO"]
            ).to_extruded_polygons()
            poses = np.c_[
                tr.positions, Rotation.from_quat(tr.quaternions).as_euler("ZYX")[:, 0]
            ]
            road_bad = np.asarray(
                scorer._offroad(vm, poses, np.array([v.footprint for v in poly])), bool
            )
            hits = np.zeros(64, bool)
            ids = set()
            for k, (people, tree) in enumerate(index[i : i + 64]):
                for n in tree.query(poly[k].footprint, predicate="intersects"):
                    actor, body = people[n]
                    if poly[k].intersects(body):
                        hits[k] = True
                        ids.add(actor)
            prefix = name + "_"
            obs = z[prefix + "obs"]
            rail = z[prefix + "road"]
            if group in "EC":
                np.testing.assert_array_equal(obs, truth["obs"][h])
            np.testing.assert_array_equal(rail, truth["road"][h])
            speed = z[prefix + "v"]
            risk = dict(
                label=label,
                run=run,
                session=gate["session"],
                step=i,
                t0_us=tick,
                plan=name,
                native_collision_tick=first(hits),
                native_actors="|".join(sorted(ids)) or "-",
                native_offroad_tick=first(road_bad),
                grid_obs_tick=first(obs <= 0),
                halo_obs_tick=first(obs <= 0.5),
                grid_road_tick=first(rail <= 0),
                halo_road_grid_tick=first(rail <= 0.5),
                halo_road_geom_tick=first(z[prefix + "box_r"] <= 0.5),
                halo_road_tick=first(z[prefix + "box_r"] <= 0.5),
                oracle_grid_tick=first(truth["obs"][h] <= 0),
                oracle_halo_tick=first(truth["obs"][h] <= 0.5),
                oracle_rect_tick=first(truth["box_o"][h] <= 0),
                body_road_tick=first(z[prefix + "box_r"] <= 0),
                min_body_road_m=z[prefix + "box_r"].min(),
                min_v_mps=speed.min(),
                final_v_mps=speed[-1],
                near_stop_samples=int((abs(speed) < 0.05).sum()),
                end_s=z[prefix + "s"][-1],
            )
            cases.append(risk)
        diagnostics.append(
            dict(
                p_v=z["P_v"],
                p_s=z["P_s"],
                forecast=z["OUT_obs"],
                truth=truth["obs"][1],
                body=z["OUT_box_r"],
                grid=z["OUT_road"],
                p_grid=z["P_road"],
                p_body=z["P_box_r"],
            )
        )
    write(home / "plan_risk.csv", cases)
    for tag, seq in [("proposals", sdk), ("detail", diagnostics)]:
        np.savez_compressed(
            home / (tag + ".npz"), **{k: np.stack([r[k] for r in seq]) for k in seq[0]}
        )
    save(home / "checked.json", dict(label=label, nodes=len(q), seal=gate["seal"]))


if __name__ == "__main__":
    for label in sys.argv[1:]:
        inspect(label)
