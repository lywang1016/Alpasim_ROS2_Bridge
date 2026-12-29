"""Post-seal provenance audit against raw control, routing, traffic and map data."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from a_pilot.native import layout, messages
from a_pilot.telemetry import records
from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import pose_from_grpc
from common import channel

from step_C.online_c02.navigation import polylines

from ..a01r_io import FIX, RUNS, check, digest, metadata, read, write
from ..cv import DT_US
from .replay import check_seal


def pose(wire):
    q = pose_from_grpc(wire)
    return np.r_[q.vec3, q.quat]


def validate(job, assets, cache, run):
    scope, clock, tracks, edges = metadata(run)
    meta = json.loads((cache / f"{run}_meta.json").read_text())
    cfg = yaml.safe_load((job / "native/generated-user-config-0.yaml").read_text())
    check(cfg["smooth_trajectories"] is True and meta["surface_vertices"] == 0, "source")
    with np.load(cache / f"{run}.npz", allow_pickle=False) as data:
        d = {
            k: data[k]
            for k in (
                "control",
                "rig",
                "route",
                "actors",
                "ts",
                "sizes",
                "channel",
                "offset",
                "dims",
                "extent",
                "edge",
                "split",
                "lane",
                "lsplit",
                "valid",
            )
        }
    vm = Artifact(str(assets / scope.scene)).map
    rail, split = polylines([x.polyline for x in vm.road_edges])
    lane, lsplit = polylines([x.center for x in vm.lanes])
    for k, val in {
        "edge": rail,
        "split": split,
        "lane": lane,
        "lsplit": lsplit,
        "extent": vm.extent,
    }.items():
        np.testing.assert_array_equal(val, d[k])
    asl = layout(job / "native")["asl"]
    check(digest(asl) == meta["asl"], "ASL binding")
    (ctrl,) = (job / "native/controller").glob("alpasim_controller_*.csv")
    check(digest(ctrl) == meta["controller"], "controller binding")
    actuator = {int(r["timestamp_us"]): r for r in read(ctrl)}
    models = records(job / "trace", "model")
    idx = {int(t): i for i, t in enumerate(d["ts"])}
    check(sorted(models) == list(idx) and len(idx) == clock.nodes + clock.tail, "SDK clock")
    route, speed, last, seen, rigs, traffic, labels = {}, {}, {}, set(), set(), set(), {}
    for entry in messages(asl):
        tag = entry.WhichOneof("log_entry")
        if tag not in (
            "rollout_metadata",
            "actor_poses",
            "traffic_session_request",
            "driver_ego_trajectory",
            "controller_request",
            "controller_return",
            "driver_request",
            "route_request",
        ):
            continue
        m = getattr(entry, tag)
        if tag == "rollout_metadata":
            dims = {
                a.actor_id: [a.aabb.size_x, a.aabb.size_y, a.aabb.size_z]
                for a in m.actor_definitions.actor_aabb
            }
            np.testing.assert_array_equal(dims["EGO"], d["dims"])
            np.testing.assert_array_equal([dims[k] for k in tracks], d["sizes"])
            np.testing.assert_array_equal(pose(m.transform_ego_coords_rig_to_aabb)[:3], d["offset"])
        elif tag == "traffic_session_request":
            labels = {
                obj.object_id: channel(obj.label_class)
                for obj in m.logged_object_trajectories
                if obj.object_id != "EGO"
            }
        elif tag == "actor_poses" and clock.first <= m.timestamp_us <= clock.source_last:
            delta = m.timestamp_us - clock.first
            check(delta % DT_US == 0 and delta not in traffic, "ASL clock")
            traffic.add(delta)
            expected = d["actors"][delta // DT_US]
            values = {x.actor_id: pose(x.actor_pose) for x in m.actor_poses if x.actor_id != "EGO"}
            keys = [k for j, k in enumerate(tracks) if np.isfinite(expected[j, 0])]
            check(set(keys) == values.keys(), "traffic identity")
            np.testing.assert_array_equal(
                np.array([values[k] for k in keys]).reshape(-1, 7),
                expected[np.isfinite(expected[:, 0])],
            )
        elif tag == "route_request":
            route[m.route.timestamp_us] = [[u.x, u.y, u.z] for u in m.route.waypoints]
        elif tag == "driver_ego_trajectory":
            for p, s in zip(m.trajectory.poses, m.dynamic_states, strict=True):
                speed[p.timestamp_us] = s.linear_velocity.x
        elif tag == "controller_return":
            u = m.states[-1]
            last[u.timestamp_us] = u.dynamic_state.linear_velocity.x
        elif tag == "controller_request" and m.state.timestamp_us in idx:
            t = m.state.timestamp_us
            np.testing.assert_array_equal(d["rig"][idx[t]], pose(m.state.pose))
            rigs.add(t)
        elif tag == "driver_request":
            t = m.time_now_us
            i = idx[t]
            check(
                t not in seen and abs(float(actuator[t]["vx"]) - last[t]) < 1e-4, "stale endpoint"
            )
            seen.add(t)
            np.testing.assert_array_equal(route[t], d["route"][i])
            np.testing.assert_array_equal(
                [
                    speed[t],
                    float(actuator[t]["front_steering_angle"]),
                    float(actuator[t]["acceleration"]),
                ],
                d["control"][i],
            )
            if i < clock.nodes:
                check(int(models[t]["index"]) == edges[i], "Edge ID")
    check(
        len(traffic) == len(idx) + 1 and d["valid"].all() and seen == rigs == idx.keys(),
        "raw count",
    )
    check(set(labels) == tracks.keys(), "track dictionary")
    np.testing.assert_array_equal([labels[k] for k in tracks], d["channel"])
    return {
        "run": run,
        "scene": scope.scene,
        "session": scope.session,
        "asl": meta["asl"],
        "smoothed": cfg["smooth_trajectories"],
        "timestamps": len(traffic),
        "ctrl_route_rig": len(seen),
        "sdk_edge": clock.nodes,
        "ids": len(tracks),
        "roads": len(split) - 1,
        "lanes": len(lsplit) - 1,
        "surface": 0,
        "ego_l": d["dims"][0],
        "ego_w": d["dims"][1],
        "ego_h": d["dims"][2],
        "dx": d["offset"][0],
        "dy": d["offset"][1],
        "dz": d["offset"][2],
        "result": "PASS",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a01r", "c01", "assets", "c02_return", "run", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    check_seal(a.run)
    for name in ("clocks.csv", "tracks.csv", "choices.csv"):
        local = read(FIX / name)
        ref = read(a.c02_return / name)
        rows = [
            {k: r[k] for k in local[0]} for r in ref if name == "tracks.csv" or r["group"] == "A"
        ]
        check(sorted(map(str, rows)) == sorted(map(str, local)), name)
        print(name, len(rows), "rows match C02 whitelisted fields")
    jobs = {r["run"]: a.a01r / "raw" / r["job_dir"] for r in read(a.a01r / "raw/jobs.csv")}
    rows = []
    for r in RUNS:
        rows.append(validate(jobs[r], a.assets, a.c01 / "cache", r))
        print(r, "raw inputs verified")
    write(a.dest / "raw_binding.csv", rows)


if __name__ == "__main__":
    main()
