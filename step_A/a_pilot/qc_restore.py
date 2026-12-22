"""E4-only readback. Export masks and relative root indices locally, never model features."""

import csv
import io
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import digest, readj, require, savej, table
from .e4_map import E4_SHA
from .native import layout, messages


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def read_asl(files, asset, review):
    from alpasim_utils.artifact import Artifact
    from alpasim_utils.geometry import pose_from_grpc
    from eval.accumulator import EvalDataAccumulator
    from eval.data import SimulationResult
    from eval.schema import EvalConfig
    from omegaconf import OmegaConf
    from PIL import Image

    cfg = OmegaConf.merge(OmegaConf.structured(EvalConfig), OmegaConf.load(files["config"]))
    cfg.parse_unstructured_debug_info = False
    acc = EvalDataAccumulator(cfg=cfg)
    frames, requests, cameras, nav, route, est = {}, [], {}, set(), set(), set()
    sessions = set()
    traffic_ids = {}
    for msg in messages(files["asl"]):
        kind = msg.WhichOneof("log_entry")
        item = getattr(msg, kind)
        if kind == "driver_camera_image":
            im = item.camera_image
            key = (im.logical_id, im.frame_end_us)
            require(key not in cameras, "Duplicate exposure")
            with Image.open(io.BytesIO(im.image_bytes)) as raw:
                raw.load()
                require(raw.width > 0 and raw.height > 0, "Empty camera frame")
            cameras[key] = im.frame_start_us
            continue
        acc.handle_message(msg)
        if kind == "rollout_metadata":
            sessions.add(item.session_metadata.session_uuid)
        if kind == "traffic_session_request":
            traffic_ids = {
                a.object_id: (
                    a.trajectory.poses[0].timestamp_us,
                    a.trajectory.poses[-1].timestamp_us,
                )
                for a in item.logged_object_trajectories
            }
        if kind in (
            "route_request",
            "driver_request",
            "navigation_instruction",
            "driver_ego_trajectory",
            "traffic_session_request",
            "driver_session_request",
        ):
            sessions.add(item.session_uuid)
        if kind == "actor_poses":
            require(item.timestamp_us not in frames, "Duplicate world frame")
            frame = {}
            for a in item.actor_poses:
                require(a.actor_id not in frame, "Duplicate actor sample")
                pose = pose_from_grpc(a.actor_pose)
                vec = np.r_[pose.vec3, pose.quat]
                require(
                    np.isfinite(vec).all() and abs(np.linalg.norm(vec[3:]) - 1) < 0.005,
                    "Invalid pose",
                )
                frame[a.actor_id] = vec
            frames[item.timestamp_us] = frame
        if kind == "driver_request":
            requests.append(item.time_now_us)
        if kind == "driver_ego_trajectory":
            est.update(a.timestamp_us for a in item.trajectory.poses)
        if kind == "navigation_instruction" and item.instruction_text:
            nav.add(item.timestamp_us)
        if kind == "route_request" and item.route.waypoints:
            route.add(item.route.timestamp_us)
    require(len(sessions) == 1 and files["asl"].parent.name in sessions, "Session mismatch")
    references = read_csv(review / "sdk-inputs.csv")
    require(
        all(cameras[(m["camera_id"], int(m["end_us"]))] == int(m["start_us"]) for m in references),
        "Exposure mismatch",
    )
    vec = Artifact(str(asset)).map
    sim = SimulationResult.from_scenario_input(
        acc.build_scenario_eval_input(run_uuid="QC", run_name="QC", vec_map=vec), cfg
    )
    meta = {
        "actor_pose_frames": len(frames),
        "driver_requests": len(requests),
        "session_join": True,
        "decoded_exposures": len(cameras),
        "input_links": len(references),
        "unique_input_images": len({(m["camera_id"], m["end_us"]) for m in references}),
        "navigation_nonempty": len(nav),
        "route_nonempty": len(route),
    }
    return sim, frames, requests, est, nav, route, traffic_ids, meta


def masked_states(frames, info, actors, grid, traffic_ids):
    """Reconcile present samples, including pre-roll, to the raw ASL. No lifecycle padding."""
    names = [a["id"] for a in info]
    require(set(names) | {"EGO"} == set(traffic_ids), "Replay identities differ")
    raw = {t: {k for k in f if k != "EGO"} for t, f in frames.items()}
    count = 0
    for a in info:
        name = a["id"]
        sl = slice(a["start"], a["stop"])
        require(
            a["static"] in (True, False) and all(d > 0 for d in a["aabb"]), "Missing actor metadata"
        )
        for t, p, q in zip(
            actors["t_us"][sl], actors["positions"][sl], actors["quaternions"][sl], strict=True
        ):
            v = frames[int(t)][name]
            require(
                np.linalg.norm(v[:3] - p) < 1e-4 and abs(abs(v[3:] @ q) - 1) < 1e-4,
                "Actor mismatch",
            )
            raw[int(t)].remove(name)
            count += 1
    require(not any(raw.values()), "ASL poses missing from recovered tracks")
    valid = np.zeros((len(grid), len(names)), bool)
    states = np.full((len(grid), len(names), 7), np.nan)
    index = {k: i for i, k in enumerate(names)}
    for i, t in enumerate(grid):
        for k, v in frames.get(int(t), {}).items():
            if k != "EGO":
                valid[i, index[k]] = True
                states[i, index[k]] = v
    gaps = sum(bool(np.any(np.diff(np.flatnonzero(a)) > 1)) for a in valid.T)
    return (
        states,
        valid,
        {
            "asl_pairs_matched": count,
            "regular_grid_pairs": int(valid.sum()),
            "actors": len(names),
            "actors_with_internal_gaps": gaps,
            "min_active": int(valid.sum(1).min()),
            "max_active": int(valid.sum(1).max()),
        },
    )


def layers(asset, sim, times, box, info, out):
    import polars as pl
    from eval.scorers.offroad import _get_lane_polygon
    from shapely.geometry import LineString, Point, Polygon
    from shapely.ops import unary_union
    from shapely.strtree import STRtree

    with zipfile.ZipFile(asset) as z:

        def frame(k):
            return pl.read_parquet(io.BytesIO(z.read("clipgt/" + k + ".parquet")))

        ds = frame("drivable_space")
        lanes = frame("lane")
        lights = frame("traffic_light")
        assoc = frame("association")
        area = frame("intersection_area")
        obs = frame("obstacle")
        xodr = ET.fromstring(z.read("map.xodr"))

    def poly(value):
        return Polygon([(p["x"], p["y"]) for p in value["location"]])

    require(
        {k["clip_id"] for df in (ds, lanes, lights, area, assoc, obs) for k in df["key"]}
        == {lanes["key"][0]["clip_id"]},
        "Cross-clip map",
    )
    triangle = [poly(s) for s in ds["drivable_space"]]
    require(
        all(p.is_valid and p.area > 0 and len(p.exterior.coords) == 4 for p in triangle),
        "Bad triangles",
    )
    surface = unary_union(triangle)
    require(surface.is_valid, "Invalid surface union")
    raw = {k["map_id"]: r for k, r in lanes.select("key", "lane").iter_rows()}
    shared_ref = {v["egomotion_label_class_id"] for v in (*ds["drivable_space"], *lanes["lane"])}
    require(len(shared_ref) == 1 and all(shared_ref), "Unconfirmed map frame")
    native = list(sim.vec_map.lanes)
    errors = []
    for a in native:
        rail = raw[a.id]["left_rail"]
        points = np.array([[p["x"], p["y"]] for p in rail])
        # The native loader may insert collinear samples when resampling one rail.
        errors.append(LineString(points).hausdorff_distance(LineString(a.left_edge.points[:, :2])))
    require(max(errors) < 1e-3, "Check ClipGT-to-native coordinate transform")
    polygons = [_get_lane_polygon(a) for a in native]
    tree = STRtree(polygons)
    lights_by_lane = defaultdict(set)
    for k, v in assoc.select("key", "association").iter_rows():
        if k["kind"] == "LIGHT_TO_LANE":
            for s in v["subjects"]:
                lights_by_lane[s].update(v["objects"])
    speeds = defaultdict(set)
    for road in xodr.findall("road"):
        for s in road.findall("type/speed") + road.findall(".//lane/speed"):
            speeds[road.get("name")].add((s.get("max"), s.get("unit")))
    matched = {k for k in raw if (raw[k]["speed_limit"], "mph") in speeds.get(k, set())}
    used, rows = set(), []
    for j, (t, center) in enumerate(zip(times, box, strict=True)):
        at = sim.actor_polygons.get_polygons_at_time(int(t))
        ego = at.boxes[at.get_idx_for_agent("EGO")].footprint
        require(
            ego.is_valid and ego.centroid.distance(Point(*center[:2])) < 1e-3,
            "Wrong footprint origin",
        )
        ids = {native[i].id for i in tree.query(ego.centroid, predicate="intersects")}
        if j >= 22:
            used.update(ids)
        limits = {raw[k]["speed_limit"] for k in ids}
        covered = surface.covers(ego)
        margin = ego.distance(surface.boundary) if covered else None
        rows.append(
            {
                "offset": j,
                "center_on_surface": surface.covers(ego.centroid),
                "body_on_surface": covered,
                "inside_margin_xy_m": margin,
                "raw_lane_candidates": len(ids),
                "raw_limit_if_consensus": next(iter(limits)) if len(limits) == 1 else None,
                "light_association": any(lights_by_lane[k] for k in ids),
                "matched_xodr_candidate": any(k in matched for k in ids),
            }
        )
    table(out / "layer-observations.csv", rows)
    all_rows = rows
    rows = all_rows[22:]
    box = box[22:]
    observed = [s["inside_margin_xy_m"] for s in rows if s["body_on_surface"]]
    path = LineString(box[:, :2])
    intersections = Counter(
        v["category"] for v in area["intersection_area"] if poly(v).intersects(path)
    )

    def xy(v):
        return Point(v["x"], v["y"])

    nearest = min(path.distance(xy(s["center"])) for s in lights["traffic_light"])
    raw_obstacles = {v["trackline_id"] for v in obs["obstacle"]}
    replay_ids = {a["id"] for a in info}
    meta = {
        "triangles": len(triangle),
        "valid_union": bool(surface.is_valid),
        "same_local_map_ref": True,
        "map_rails_checked": len(errors),
        "max_rail_xy_error_m": max(errors),
        "sampled_frames": len(rows),
        "footprints_covered": len(observed),
        "centers_covered": sum(r["center_on_surface"] for r in rows),
        "minimum_interior_clearance_xy_m": min(observed, default=None),
        "intersection_types": dict(intersections),
        "lights": len(lights),
        "light_associations": len(lights_by_lane),
        "closest_signal_m": nearest,
        "frames_with_linked_signal": sum(r["light_association"] for r in rows),
        "native_light_timeline": sim.vec_map.traffic_light_status is not None,
        "xodr_phase_rows": len(xodr.findall(".//phase")),
        "xodr_controllers": len(xodr.findall(".//controller")),
        "xodr_speed_units": dict(Counter(s.get("unit") for s in xodr.findall(".//speed"))),
        "xodr_agreeing_lane_names": len(matched),
        "xodr_matching_candidates_used": len(used & matched),
        "xodr_candidate_frames": sum(r["matched_xodr_candidate"] for r in rows),
        "raw_lane_candidate_count": len(used),
        "unique_lane_frames": sum(r["raw_lane_candidates"] == 1 for r in rows),
        "raw_limit_consensus": dict(Counter(str(r["raw_limit_if_consensus"]) for r in rows)),
        "raw_map_limits": dict(Counter(d["speed_limit"] for d in raw.values())),
        "raw_obstacle_tracks": len(raw_obstacles),
        "overlap_with_replay": len(raw_obstacles & replay_ids),
    }
    bounds = defaultdict(list)
    for k, v in obs.select("key", "obstacle").iter_rows():
        bounds[v["trackline_id"]].append(k["timestamp_micros"])
    return meta, np.array([r["body_on_surface"] for r in all_rows], bool), bounds


def ttc_sources(sim, files, review, info, grid, valid, replay, bounds):
    """Assess missing velocity history only. Do not change the frozen full-window TTC."""
    import polars as pl

    from .geometry import measure
    from .score import FLAGS

    prior = [{"ts": int(ts), "t_s": (ts - grid[22]) / 1e6} for ts in grid[21:23]]
    by_ts = {row["ts"]: row for row in prior}
    for r in pl.read_parquet(files["parquet"]).iter_rows(named=True):
        if r["timestamps_us"] in by_ts and r["name"] in FLAGS and r["valid"]:
            by_ts[r["timestamps_us"]][r["name"]] = r["values"]
    _, probe, _, _ = measure(sim, prior, info, readj(review / "protocol.json"))
    unknown = {
        i for i, row in enumerate(read_csv(review / "proximity.csv")) if row["ttc_valid"] == "False"
    }
    arrivals = {i: np.flatnonzero(valid[i + 22] & ~valid[i + 21]) for i in range(1, len(grid) - 22)}
    missing = {i for i, v in arrivals.items() if len(v)}
    require(unknown == missing | {0}, "Unexplained TTC gap")
    prior_raw = prior_replay = static = total = 0
    for i in missing:
        ts = int(grid[i + 21])
        for j in arrivals[i]:
            k = info[j]["id"]
            static += int(info[j]["static"])
            total += 1
            prior_raw += int(min(bounds[k]) <= ts <= max(bounds[k]))
            prior_replay += int(replay[k][0] <= ts <= replay[k][1])
    return {
        "unknown_frames": len(unknown),
        "entrant_frames": len(missing),
        "entrant_actors": total,
        "static_entrants": static,
        "prior_step_in_replay": prior_replay,
        "prior_step_in_raw": prior_raw,
        "handover_with_prefix_valid": probe[1]["ttc_valid"],
        "handover_with_prefix_censored": probe[1]["ttc_censored"],
        "handover_with_prefix_ttc_s": probe[1]["ttc_xy_s"],
    }


def recover(run, review, asset, out):
    out.mkdir()
    files = layout(run)
    sources = readj(review / "sources.json")
    require(
        digest(asset) == sources["asset"]["sha256"] == E4_SHA
        and digest(files["asl"]) == sources["asl"]["sha256"],
        "Wrong recording or scene",
    )
    sim, frames, requests, est, nav, route, ids, meta = read_asl(files, asset, review)
    info = readj(review / "actor-index.json")
    with np.load(review / "aligned.npz", allow_pickle=False) as x:
        t = x["t_us"]
        origins = x["origin_us"]
        box = x["box"]
        require(
            np.array_equal(requests, origins) and np.array_equal(origins, t[:-1]), "Decision join"
        )
        require(np.array_equal(t, np.arange(t[0], t[-1] + 1, 100000)), "Gaps")
        require(np.isfinite(x["plans"]).all() and x["plans"].shape == (177, 6, 65, 3), "K readback")
        require(
            np.array_equal(x["a"], x["plans"][np.arange(len(origins)), x["a_idx"]]), "A readback"
        )
        expected_mask = (x["grid_us"] > origins[:, None]) & (x["grid_us"] <= t[-1])
        require(np.array_equal(expected_mask, x["stored_world_mask"]), "Clock mask mismatch")
    grid = np.arange(t[0] - 2_200_000, t[-1] + 1, 100000)
    with np.load(review / "actors.npz", allow_pickle=False) as actors:
        states, valid, actors_summary = masked_states(frames, info, actors, grid, ids)
    # Use actual recorded ego poses on the history grid, including the forced prefix.
    map_info, on_surface, bounds = layers(
        asset, sim, grid, np.array([frames[int(k)]["EGO"][:3] for k in grid]), info, out
    )
    require(
        np.allclose(box, np.array([frames[int(k)]["EGO"][:3] for k in t]), atol=1e-4, rtol=0),
        "ASL ego origin differs from box",
    )
    gaps = ttc_sources(sim, files, review, info, grid, valid, ids, bounds)
    plan_rows = read_csv(review / "plan-metrics.csv")
    selected = [int(r["i"]) for r in plan_rows if r["matched_64"] == "True"]
    require(selected == list(range(114)), "Unexpected common cohort")
    timeslots = np.array([np.arange(22 + i - 20, 22 + i + 65) for i in selected])
    per_root = []
    for i, slots in zip(selected, timeslots):
        stamps = grid[slots]
        require(stamps[20] == origins[i] and stamps[-1] == origins[i] + 6400000, "Wrong alignment")
        mask = valid[slots]
        count = mask.sum(0)
        per_root.append(
            {
                "decision": i,
                "history_and_t0_frames": 21,
                "future_frames": 64,
                "all_world_snapshots": all(
                    int(v) in frames and "EGO" in frames[int(v)] for v in stamps
                ),
                "estimated_ego_history": all(int(v) in est for v in stamps[:21]),
                "nav_and_route": int(stamps[20]) in nav & route,
                "sampled_actor_pairs": int(count.sum()),
                "actors_seen": int((count > 0).sum()),
                "actors_continuous": int((count == len(stamps)).sum()),
                "history_complete_for_seen": bool(mask[:21].all(0)[mask[:21].any(0)].all()),
                "all_t0_actors_covered_future": bool(mask[21:, mask[20]].all()),
                "same_actor_set": bool((mask == mask[20]).all()),
                "observed_surface_history": bool(on_surface[slots[:21]].all()),
                "observed_surface_future": bool(on_surface[slots[21:]].all()),
                "t0_box_to_gt_m": float(plan_rows[i]["t0_box_to_gt_m"]),
            }
        )
    table(out / "root-availability.csv", per_root)
    np.savez_compressed(
        out / "visibility.npz",
        grid_us=grid,
        slots=timeslots,
        actor_states=states,
        actor_mask=valid,
        observed_ego_surface_mask=on_surface,
    )
    with np.load(out / "visibility.npz", allow_pickle=False) as saved:
        require(
            np.array_equal(saved["actor_mask"], np.isfinite(saved["actor_states"]).all(axis=2)),
            "Mask readback mismatch",
        )
    counts = {
        k: sum(bool(v[k]) for v in per_root)
        for k in (
            "all_world_snapshots",
            "estimated_ego_history",
            "nav_and_route",
            "history_complete_for_seen",
            "all_t0_actors_covered_future",
            "same_actor_set",
            "observed_surface_history",
            "observed_surface_future",
        )
    }
    dist = [r["actors_continuous"] for r in per_root]
    result = {
        "recording": meta,
        "actor_tracks": actors_summary,
        "layers": map_info,
        "ttc_recovery": gaps,
        "roots": dict(
            matched=len(selected),
            first_decision=selected[0],
            last_decision=selected[-1],
            history_including_t0=21,
            future_samples=64,
            range_continuous_actors=[min(dist), max(dist)],
            **counts,
            full_bev_verified=None,
        ),
    }
    savej(out / "recovery.json", result)
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "review", "asset", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    recover(**vars(parser.parse_args()))
