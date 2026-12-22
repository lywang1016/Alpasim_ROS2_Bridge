"""Batch-independent offline checks of actual past and future support. Local files only."""

import io
import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from experiment import model_protocol
import polars as pl
from a_pilot.common import digest, readj, require, savej, table
from a_pilot.geometry import pet
from a_pilot.native import layout
from a_pilot.qc_restore import masked_states, read_asl, read_csv
from a_pilot.telemetry import records
from shapely import get_coordinates
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree


def read_map(asset, clip):
    """Treat missing, blank, corrupt and unsupported map layers separately."""
    with zipfile.ZipFile(asset) as z:

        def layer(name):
            key = f"clipgt/{name}.parquet"
            if key not in z.namelist():
                return []
            df = pl.read_parquet(io.BytesIO(z.read(key)))
            data = list(df.select("key", name).iter_rows())
            require(all(row["clip_id"] == clip for row, _ in data), "Cross-clip map data")
            return data

        layers = {
            k: layer(k)
            for k in (
                "drivable_space",
                "lane",
                "wait_line",
                "traffic_sign",
                "association",
                "road_boundary",
                "intersection_area",
                "traffic_light",
                "obstacle",
            )
        }
        xml = ET.fromstring(z.read("map.xodr")) if "map.xodr" in z.namelist() else None
        fields = list(next(iter(json.loads(z.read("sequence_tracks.json")).values()))["tracks_data"])
    return layers, xml, fields


def xyz(points):
    return np.array([[p["x"], p["y"], p["z"]] for p in points], float)


def surface_check(data, lanes, max_error):
    rows = [d for _, d in data if d["location"]]
    summary = dict(
        source_rows=len(data),
        geometries=len(rows),
        types=dict(Counter(d["category"] for d in rows)),
        status="EMPTY_LAYER" if data else "NO_LAYER",
        boundary_valid=None,
    )
    if not rows:
        return None, summary
    if not lanes or max_error is None or max_error >= 1e-3:
        return None, dict(summary, status="UNKNOWN_FRAME")
    refs = {d["egomotion_label_class_id"] for d in rows + list(lanes.values())}
    if len(refs) != 1 or not all(refs):
        return None, dict(summary, status="MULTIPLE_REFERENCES")
    triangles = [xyz(d["location"]) for d in rows]
    if not all(t.shape == (3, 3) and np.isfinite(t).all() for t in triangles):
        return None, dict(summary, status="UNSUPPORTED_GEOMETRY")
    shapes = [Polygon(t[:, :2]) for t in triangles]
    if not all(p.is_valid and p.area > 0 for p in shapes):
        return None, dict(summary, status="INVALID_TRIANGLE")
    union = unary_union(shapes)
    # A valid MultiPolygon can have point contacts between otherwise simple rings.
    parts = list(union.geoms) if union.geom_type == "MultiPolygon" else [union]
    simple = all(p.exterior.is_simple and all(r.is_simple for r in p.interiors) for p in parts)
    summary.update(
        boundary_valid=bool(union.is_valid and union.boundary.is_valid and simple),
        components=len(parts),
        whole_boundary_simple=bool(union.boundary.is_simple),
        z_span_m=float(np.ptp(np.concatenate(triangles)[:, 2])),
        overlap_area_m2=float(max(0, sum(p.area for p in shapes) - union.area)),
    )
    if not summary["boundary_valid"]:
        return None, dict(summary, status="INVALID_BOUNDARY")
    if set(summary["types"]) != {"normal"} or summary["overlap_area_m2"] > 0.01:
        return None, dict(summary, status="UNVERIFIED_CATEGORIES_OR_LAYERS")
    return union, dict(summary, status="XY_DIAGNOSTIC_ONLY")


def stop_crossing(sim, t, lane_at, motion, threshold):
    """Only an on-approach STOP association with a leading bumper crossing is eligible."""
    from trajdata.maps.vec_map_elements import MapElementType

    m = sim.vec_map
    mapped = m.elements[MapElementType.ROAD_LANE]
    wait = m.elements[MapElementType.WAIT_LINE]
    traffic = m.elements[MapElementType.TRAFFIC_SIGN]
    found = []
    front = [
        sim.actor_polygons.get_polygons_at_time(int(ts)).get_front_bumper_line_for_agent("EGO")
        for ts in t
    ]
    for k in sorted(set().union(*lane_at)):
        lane = mapped[k]
        for lid in lane.wait_line_ids:
            w = wait[lid]
            if w.wait_line_type != "STOP":
                continue
            path = w.polyline.points[:, :2]
            line = LineString(path)
            tangent = path[-1] - path[0]
            normal = np.array([-tangent[1], tangent[0]])
            direction = lane.center.points[-1, :2] - lane.center.points[0, :2]
            if np.linalg.norm(normal) < 1e-8 or np.linalg.norm(direction) < 1e-8:
                continue
            normal = normal / np.linalg.norm(normal)
            if direction @ normal < 0:
                normal = -normal
            if abs(normal @ direction) / np.linalg.norm(direction) < 0.5:
                continue
            near = [lane] + [
                mapped[u] for u in set(lane.prev_lanes) | set(lane.next_lanes) if u in mapped
            ]
            ids = {
                i
                for l in near
                for i in l.traffic_sign_ids
                if i in traffic and traffic[i].sign_type.endswith("_R1_STOP")
            }
            if not ids:
                continue
            signed = [max((get_coordinates(f) - path[0]) @ normal) for f in front]
            upstream = {k} | set(lane.prev_lanes)
            for i in range(1, len(t)):
                if not (
                    signed[i - 1] < 0 <= signed[i]
                    and front[i - 1].union(front[i]).convex_hull.intersects(line)
                ):
                    continue
                if not upstream.intersection(lane_at[i - 1]):
                    continue
                j = i - 1
                while j > 0 and upstream.intersection(lane_at[j - 1]) and signed[j - 1] < 0:
                    j -= 1
                speed = np.array([float(r["speed_mps"]) for r in motion[j:i]])
                hit = np.flatnonzero(speed <= threshold)
                restored = None
                if len(hit):
                    restored = next(
                        (
                            b
                            for b in range(j + hit[-1] + 1, len(t))
                            if float(motion[b]["speed_mps"]) > threshold
                        ),
                        None,
                    )
                found.append(
                    dict(
                        index=i,
                        t_s=i / 10,
                        implicit=bool(w.is_implicit),
                        line_id=lid,
                        lane=k,
                        signs=sorted(ids),
                        approach_samples=len(speed),
                        min_speed_mps=float(speed.min()),
                        stop_points=len(hit),
                        threshold_met=bool(len(hit)),
                        first_stop_s=(j + int(hit[0])) / 10 if len(hit) else None,
                        motion_resumed_s=restored / 10 if restored is not None else None,
                    )
                )
    combined = []
    for row in sorted(found, key=lambda r: (r["implicit"], r["index"])):
        if not any(
            abs(row["index"] - r["index"]) <= 3 and set(row["signs"]) & set(r["signs"]) for r in combined
        ):
            combined.append(row)
    return sorted(combined, key=lambda r: r["index"])


def layers(asset, clip, sim, grid, forced, states, info, motion, threshold, out):
    from eval.scorers.offroad import _get_lane_polygon

    layers, xml, fields = read_map(asset, clip)
    raw = {k["map_id"]: d for k, d in layers["lane"] if k.get("map_id") and d["left_rail"]}
    native = list(sim.vec_map.lanes)
    errors = [
        LineString(xyz(raw[l.id]["left_rail"])[:, :2]).hausdorff_distance(
            LineString(l.left_edge.points[:, :2])
        )
        for l in native
        if l.id in raw
    ]
    max_error = max(errors) if errors and len(errors) == len(native) else None
    surface, summary = surface_check(layers["drivable_space"], raw, max_error)
    boundaries = [
        LineString(xyz(d["location"])[:, :2])
        for _, d in layers["road_boundary"]
        if len(d["location"] or []) >= 2
    ]
    regions = [
        Polygon(xyz(d["location"])[:, :2])
        for _, d in layers["intersection_area"]
        if len(d["location"] or []) >= 3
    ]
    areas = [a for a in regions if a.is_valid and not a.is_empty]
    links = defaultdict(lambda: defaultdict(set))
    for key, value in layers["association"]:
        for k in value["subjects"] or []:
            if k in raw:
                links[key["kind"]][k].update(value["objects"] or [])
    savej(
        out / "associations.json",
        {k: {i: sorted(v) for i, v in vals.items()} for k, vals in links.items()},
    )
    polygons = [_get_lane_polygon(l) for l in native]
    valid_polygons = [v for v in polygons if v.is_valid and v.area > 0]
    tree = STRtree(polygons)
    rows = []
    lane_at = []
    surface_mask = np.full(len(grid), -1, dtype=np.int8)
    for i, (ts, pos) in enumerate(zip(grid, states, strict=True)):
        at = sim.actor_polygons.get_polygons_at_time(int(ts))
        body = at.boxes[at.get_idx_for_agent("EGO")].footprint
        require(body.centroid.distance(Point(*pos[:2])) < 1e-3, "Wrong ego origin")
        ids = {native[j].id for j in tree.query(body.centroid, predicate="intersects")}
        lane_at.append(ids)
        if surface is not None:
            surface_mask[i] = int(surface.covers(body))
        values = {raw[k]["speed_limit"] for k in ids if k in raw}
        rows.append(
            dict(
                frame=i - forced,
                lanes="|".join(sorted(ids)),
                lane_count=len(ids),
                lights=len(set().union(*(links["LIGHT_TO_LANE"].get(k, set()) for k in ids))),
                wait_lines=len(set().union(*(links["WAIT_LINE_TO_LANE"].get(k, set()) for k in ids))),
                speed_raw=next(iter(values)) if len(values) == 1 else None,
                body_on_surface=int(surface_mask[i]),
                inside_margin_m=surface.boundary.distance(body) if surface_mask[i] == 1 else None,
                intersection=any(a.covers(body.centroid) for a in areas),
            )
        )
    table(out / "surface.csv", rows)
    live = rows[forced:]
    summary.update(
        ego_on_surface=int((surface_mask[forced:] == 1).sum()) if surface is not None else None,
        observed_margin_min_m=min(
            (r["inside_margin_m"] for r in live if r["inside_margin_m"] is not None),
            default=None,
        ),
    )
    ids = {a["id"] for a in info}
    raw_ids = {v["trackline_id"] for _, v in layers["obstacle"]}
    velocity_fields = [
        k
        for k in fields + list(layers["obstacle"][0][1] if layers["obstacle"] else {})
        if "veloc" in k or "speed" in k
    ]
    details = stop_crossing(sim, grid[forced:], lane_at[forced:], motion, threshold)
    savej(out / "stop.json", details)
    return (
        dict(
            surface=summary,
            lanes=len(native),
            lane_polygons_valid=len(valid_polygons),
            matched_rails=len(errors),
            max_rail_error_m=max_error,
            road_boundaries=len(boundaries),
            boundary_lines_simple=sum(int(v.is_simple and v.is_valid) for v in boundaries),
            unique_lane_frames=sum(r["lane_count"] == 1 for r in live),
            lights=sum(bool(v["center"]) for _, v in layers["traffic_light"]),
            signal_frames=sum(r["lights"] > 0 for r in live),
            wait_frames=sum(r["wait_lines"] > 0 for r in live),
            signal_lanes=len(links["LIGHT_TO_LANE"]),
            wait_lanes=len(links["WAIT_LINE_TO_LANE"]),
            native_phases=sim.vec_map.traffic_light_status is not None,
            xodr_phases=None if xml is None else len(xml.findall(".//phase")),
            intersection_frames=sum(r["intersection"] for r in live),
            raw_speed_values=dict(Counter(str(r["speed_raw"]) for r in live)),
            raw_obstacles=len(raw_ids),
            overlap_with_replay=len(ids & raw_ids),
            velocity_fields=velocity_fields,
            stops=len(details),
            stops_met=sum(r["threshold_met"] for r in details),
            stop_samples=[
                {k: v for k, v in d.items() if k not in ("lane", "signs", "line_id")} for d in details
            ],
        ),
        surface_mask,
        areas,
    )


def crossing_zones(ego, other):
    """Screen transverse, close-in-height crossings of two recorded box center paths."""
    a, b = LineString(ego[:, :2]), LineString(other[:, :2])
    if min(a.length, b.length) < 2:
        return []
    intersection = a.intersection(b)
    if intersection.is_empty:
        return []

    def tangent(line, points, p):
        dist = line.project(p)
        h = min(dist, line.length - dist, 1.0)
        if h < 0.1:
            return None, None
        v = np.array(line.interpolate(dist + h).coords[0]) - np.array(
            line.interpolate(dist - h).coords[0]
        )
        if np.linalg.norm(v) < 0.1:
            return None, None
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1))]
        return v / np.linalg.norm(v), np.interp(dist, d, points[:, 2])

    pts = (
        intersection.geoms
        if intersection.geom_type in ("GeometryCollection", "MultiPoint")
        else [intersection]
    )
    result = []
    for p in pts:
        if p.geom_type != "Point" or any(p.distance(q[0]) < 1 for q in result):
            continue
        v, z = tangent(a, ego, p)
        w, h = tangent(b, other, p)
        if v is None or w is None:
            continue
        angle = np.rad2deg(np.arccos(min(abs(v @ w), 1.0)))
        if angle >= 30 and abs(z - h) <= 1.0:
            result.append((p, float(angle), float(abs(z - h))))
    return result


def passage(a, b, t):
    """Require both observed across the two passages. Do not bridge track gaps."""
    seen = [i for i, v in enumerate(b) if v is not None]
    if len(seen) < 2 or len(seen) != seen[-1] - seen[0] + 1:
        return dict(status="coverage_gap", pet_s=None)
    if any(v and b[i] is None for i, v in enumerate(a)):
        return dict(status="censored", pet_s=None)
    sl = slice(seen[0], seen[-1] + 1)
    result = pet(a[sl], b[sl], t[sl])
    if result["status"] == "not_both_entered" and not all(v is not None for v in b) and not any(b):
        return dict(status="censored", pet_s=None)
    return result


def screen_pet(sim, times, reference, info, areas, out, method):
    live_t = (times - times[0]) / 1e6
    frames = [sim.actor_polygons.get_polygons_at_time(int(t)) for t in times]
    ego = [f.boxes[f.get_idx_for_agent("EGO")].footprint for f in frames]
    results = []
    for idx, item in enumerate(info):
        if item["static"] is not False:
            continue
        key = item["id"]
        traj = sim.actor_trajectories[key]
        mask = (traj.timestamps_us >= times[0]) & (traj.timestamps_us <= times[-1])
        if mask.sum() < 2:
            continue
        for p, angle, dz in crossing_zones(reference, np.asarray(traj.positions)[mask]):
            zone = box(p.x - 0.5, p.y - 0.5, p.x + 0.5, p.y + 0.5)
            a = [v.intersects(zone) for v in ego]
            b = [
                f.boxes[f.get_idx_for_agent(key)].footprint.intersects(zone)
                if key in f.agent_ids
                else None
                for f in frames
            ]
            r = passage(a, b, live_t)
            results.append(
                dict(
                    pair=len(results) + 1,
                    actor_index=idx,
                    category=item["label"],
                    angle_deg=angle,
                    height_gap_m=dz,
                    in_mapped_intersection=any(q.covers(p) for q in areas),
                    ego_samples=sum(a),
                    other_samples=sum(bool(v) for v in b),
                    common_observed=sum(v is not None for v in b),
                    **r,
                )
            )
    savej(out / f"pet-{method}.json", results)
    return results


def stopped_intervals(rows):
    stopped = np.array([bool(int(row["stopped"])) for row in rows])
    changes = np.diff(np.r_[0, stopped, 0])
    return [
        dict(
            first_s=i / 10,
            stopped_s=(min(j, len(rows) - 1) - i) / 10,
            left_censored=i == 0,
            moving_again_s=j / 10 if j < len(rows) else None,
        )
        for i, j in zip(np.flatnonzero(changes > 0), np.flatnonzero(changes < 0), strict=True)
    ]


def history_windows(data, frames, est, nav, route, valid, grid, forced, surface_mask):
    times = data["t_us"]
    mask = np.isfinite(data["gt"][:, :2]).all(axis=1)
    matched = [i for i in range(len(times) - 64) if mask[i : i + 65].all()]
    slots = np.arange(-20, 65)[None, :] + forced + np.array(matched, dtype=int)[:, None]
    require(forced >= 20 and np.array_equal(times, grid[forced:]), "History time base")
    availability = []
    for i, s in zip(matched, slots, strict=True):
        stamps = grid[s]
        seen = valid[s]
        present = seen[20]
        h = surface_mask[s]
        availability.append(
            dict(
                decision=i,
                world=all(int(ts) in frames and "EGO" in frames[int(ts)] for ts in stamps),
                estimated=all(int(ts) in est for ts in stamps[:21]),
                navigation=int(stamps[20]) in nav & route,
                observations=int(seen.sum()),
                actors_seen=int(seen.any(0).sum()),
                continuous=int(seen.all(0).sum()),
                t0_actors_future_complete=bool(seen[21:, present].all()),
                history_complete_for_seen=bool(seen[:21, seen[:21].any(0)].all()),
                constant_actors=bool((seen == present).all()),
                observed_surface_complete=bool((h == 1).all()) if (h >= 0).all() else None,
            )
        )
    summary = dict(
        reference_complete=len(matched),
        past_points=21,
        future_points=64,
        full_bev_verified=None,
    )
    for k in [
        "world",
        "estimated",
        "navigation",
        "t0_actors_future_complete",
        "history_complete_for_seen",
        "constant_actors",
        "observed_surface_complete",
    ]:
        vals = [item[k] for item in availability if item[k] is not None]
        summary[k] = int(sum(vals)) if vals else None
    summary.update(
        continuous_min=min((a["continuous"] for a in availability), default=None),
        continuous_max=max((a["continuous"] for a in availability), default=None),
    )
    return slots, availability, summary


def entrants(valid, grid, forced, info, replay, proximity, out):
    rows = []
    unknown = {i for i, row in enumerate(proximity) if row["ttc_valid"] == "False"}
    arrivals = set()
    for i in range(forced, len(grid)):
        for j in np.flatnonzero(valid[i] & ~valid[i - 1]):
            item = info[j]
            name = item["id"]
            arrivals.add(i - forced)
            lo, hi = replay[name]
            rows.append(
                dict(
                    frame=i - forced,
                    source_us=int(grid[i]),
                    actor_index=int(j),
                    category=item["label"],
                    static=item["static"],
                    first_replay_us=lo,
                    last_replay_us=hi,
                    prior_sample_in_track=bool(lo <= grid[i - 1] <= hi),
                    native_velocity_valid=False,
                    native_velocity_mps=None,
                    ttc_unknown=(i - forced in unknown),
                )
            )
    table(
        out / "entrants.csv",
        rows,
        [
            "frame",
            "source_us",
            "actor_index",
            "category",
            "static",
            "first_replay_us",
            "last_replay_us",
            "prior_sample_in_track",
            "native_velocity_valid",
            "native_velocity_mps",
            "ttc_unknown",
        ],
    )
    return dict(
        transitions=len(rows),
        entrant_frames=len(arrivals - {0}),
        static_entries=sum(r["static"] for r in rows),
        previous_in_track=sum(r["prior_sample_in_track"] for r in rows),
        native_velocity_samples=0,
        unknown_samples=len(unknown),
        unknown_not_at_entry=len(unknown - arrivals - {0}),
        discrepancy_with_entrants=len(unknown ^ (arrivals | {0})),
    )


def recover(run, review, out):
    out.mkdir()
    files = layout(run)
    sources = readj(review / "sources.json")
    summary = readj(review / "summary.json")
    asset = Path(sources["asset"]["path"])
    require(
        digest(asset) == sources["asset"]["sha256"] and digest(files["asl"]) == sources["asl"]["sha256"],
        "Wrong sources",
    )
    sim, frames, requests, est, nav, route, replay, meta = read_asl(files, asset, review)
    raw = readj(review / "evidence.json")
    expected = summary["execution"]["decisions"]
    forced = summary["execution"]["prefix_controls"]
    dt = raw["clock"]["dt_us"]
    require(
        forced * dt == raw["clock"]["forced_us"] and dt == 100000,
        "Control setup changed",
    )
    with np.load(review / "aligned.npz", allow_pickle=False) as z:
        t = z["t_us"]
        grid = np.arange(int(t[0]) - forced * dt, int(t[-1]) + 1, dt, dtype=np.int64)
        require(
            np.array_equal(requests, z["origin_us"]) and np.array_equal(t[:-1], requests),
            "Decision join",
        )
        require(
            len(t) == expected + 1 and np.array_equal(t, grid[forced:]),
            "Wrong execution clock",
        )
        require(
            z["plans"].shape == (expected, 6, 65, 3) and np.isfinite(z["plans"]).all(),
            "Incomplete K",
        )
        require(
            np.array_equal(z["a"], z["plans"][np.arange(expected), z["a_idx"]]),
            "Wrong selected trajectory",
        )
        require(
            np.array_equal(
                z["stored_world_mask"],
                (z["grid_us"] > z["origin_us"][:, None]) & (z["grid_us"] <= t[-1]),
            ),
            "Future mask",
        )
        info = readj(review / "actor-index.json")
        with np.load(review / "actors.npz", allow_pickle=False) as actors:
            states, valid, tracks = masked_states(frames, info, actors, grid, replay)
        box_states = np.array([frames[int(u)]["EGO"][:3] for u in grid])
        require(
            np.allclose(z["box"], box_states[forced:], rtol=0, atol=1e-4),
            "Ego pose mismatch",
        )
        motion = read_csv(review / "motion.csv")
        maps, inside, areas = layers(
            asset,
            raw["log_clip_id"].removeprefix("clipgt-"),
            sim,
            grid,
            forced,
            box_states,
            info,
            motion,
            readj(review / "protocol.json")["stop_mps"],
            out,
        )
        slots, rows, roots = history_windows(z, frames, est, nav, route, valid, grid, forced, inside)
        require(
            roots["reference_complete"] == summary["plan"]["6.4s"]["valid"],
            "Window mismatch",
        )
        opportunities = screen_pet(sim, t, z["gt"], info, areas, out, "reference")
        observed = screen_pet(sim, t, z["box"], info, areas, out, "executed")
        speed_source = entrants(
            valid, grid, forced, info, replay, read_csv(review / "proximity.csv"), out
        )
        table(out / "roots.csv", rows, fields=list(rows[0]) if rows else ["decision"])
        np.savez_compressed(
            out / "visibility.npz",
            grid_us=grid,
            slots=slots,
            actor_states=states,
            actor_mask=valid,
            ego_surface=inside,
            ego_xyz=box_states,
        )
        with np.load(out / "visibility.npz", allow_pickle=False) as saved:
            require(
                np.array_equal(saved["actor_mask"], np.isfinite(saved["actor_states"]).all(axis=2)),
                "Mask mismatch",
            )
    res = dict(
        recording=meta,
        actors=tracks,
        classes=dict(Counter(item["label"] for item in info)),
        roots=roots,
        layers=maps,
        speeds=speed_source,
        pet=opportunities,
        executed_screen=observed,
        stop_intervals=stopped_intervals(motion),
    )
    savej(out / "recovery.json", res)
    return res


def audit(work, review, out, plan):
    """A failed driving score is valid. Any core discrepancy blocks advancing the batch."""
    s = readj(review / "summary.json")
    basic = readj(review / "checks.json")
    source = readj(review / "sources.json")
    native = readj(review / "run-native.json")
    verified = readj(work / "setup/verified.json")
    frozen = readj(plan / "frozen.json")
    c = frozen["common"]
    key = verified["alias"]
    timing = readj(plan / (key + "-timing.json"))
    entry = frozen["scenes"][key]
    ev = readj(review / "evidence.json")
    original = readj(review / "official-original.json")
    target = timing["expected"]
    rec = recover(work / "native", review, out)
    checks = []

    def check(k, value, ref, method="通用", impact="阻断", ok=None, reason=""):
        if ok is None:
            ok = value == ref
        checks.append(
            dict(
                check=k,
                expected=ref,
                observed=value,
                status="PASS" if ok else "FAIL",
                applicability=method,
                impact="无" if ok else impact,
                reason="" if ok else reason or "实测与期望不一致",
            )
        )

    for k, v in basic.items():
        check(
            "native_" + k,
            v,
            True,
            impact="单列" if k in ("ttc_exposure", "solver_coverage") else "阻断",
        )
    check("native_rollouts", len(original["rollouts"]), 1)
    check("native_technical", original["n_failed_rollouts"], 0)
    check(
        "official_U_abs_error",
        s["score"]["absolute_delta"],
        "<=1e-9",
        ok=s["score"]["absolute_delta"] <= 1e-9,
    )
    for k, v in s["score"]["native_components"].items():
        val = original["rollouts"][0]["score_metrics"][k]
        check("score_" + k, val, v, ok=abs(val - v) <= 1e-9)
    check("frozen_settings", verified["common"], frozen["fingerprint"], "本批")
    check(
        "model_revision_and_sdk",
        model_protocol(ev["model"]) == model_protocol(c["model"]) and ev["model"]["device"] == "cuda",
        True,
        "本批",
    )
    check("service_images", ev["container_images"] == c["images"], True, "本批")
    check("runtime_version", source["HEAD"], c["source"], "本批")
    check(
        "policy_capture",
        verified["capture_sha256"] == c["capture"] and verified["patch_sha256"] == c["hooks"],
        True,
        "本批",
    )
    check("protocol", digest(review / "protocol.json"), c["protocol"], "本批")
    check(
        "asset_identity",
        source["asset"]["sha256"] == entry["sha"] and ev["log_clip_id"] == entry["entry"]["clip_id"],
        True,
        "按场景",
    )
    check("asset_cache", source["asset"]["origin"], "HIT", "本批")
    if entry["seed"]:
        check(
            "request_seed",
            int(native["seed"]),
            entry["seed"],
            "显式种子" if "replicate_id" in verified else "S2/R1",
        )
    check(
        "model_determinism",
        ev["driver_config"]["model"]["force_determinism"],
        False,
        "本批",
    )
    check("raw_step", ev["clock"]["dt_us"], timing["dt_us"])
    check("handover", ev["clock"]["forced_us"], timing["dt_us"] * timing["forced"])
    check("first_render", ev["clock"]["render_us"] == timing["first_render_us"], True)
    q = s["execution"]

    for k, ref in {
        "decisions": target,
        "k": 6,
        "h": 64,
        "prefix_controls": timing["forced"],
        "controls": timing["total"],
        "calibration_count": 6,
        "selected_confirmed": target,
        "calibrated_exposures": 6 * (timing["total"] + 1),
    }.items():
        check(
            k,
            q[k],
            ref,
            "按场景" if k not in ("k", "h", "calibration_count") else "Edge",
        )
    check("actual_frames", s["score"]["full_frames"], target + 1)
    check("cameras_decodable", rec["recording"]["decoded_exposures"], q["camera_frames"])
    check("camera_references", rec["recording"]["input_links"], 22 * target, "Edge")
    check("session_identity", rec["recording"]["session_join"], True)
    check("history_and_future", rec["roots"]["world"], rec["roots"]["reference_complete"])
    check("est_history", rec["roots"]["estimated"], rec["roots"]["reference_complete"])
    inputs = records(work / "trace", "inputs")
    check("captured_input_stages", len(inputs), target, "本批")
    models = records(work / "trace", "model")
    check(
        "stage_clocks",
        set(inputs) == set(models)
        and all(
            abs(inputs[t]["sdk_ms"] - models[t]["model_ms"]) < 1e-6
            and all(v >= 0 for k, v in inputs[t].items() if k.endswith("_ms"))
            for t in inputs
        ),
        True,
        "本批",
    )
    for k, n in [
        ("sdk_readbacks", target),
        ("rng_snapshots", target),
        ("previous_plans_checked", target - 1),
        ("matched_exposures", target * 22),
    ]:
        check(k, s["timing"][k], n, "Edge")
    d = s["events"]
    check("pair_union_mismatches", d["pair_union_mismatches"], 0)
    check("fault_union_mismatches", d["pair_fault_union_mismatches"], 0)
    check("pair_rows", len(read_csv(review / "pairs.csv")), d["pair_samples"])
    block = d["collision_or_offroad_time_blocks"]
    check(
        "event_denominators",
        0 <= block["at_onset"] <= block["ever"] <= block["total"]
        and block["ever"] == s["exposure"]["fault_or_off_count"]
        and block["total"] == s["exposure"]["any_or_off_count"],
        True,
    )
    check("continuous_exposure", s["exposure"]["eligible"], True)
    check("clock_gap", d["clock_gaps"], 0)
    phase = d["ttc"]
    for k in [
        "elapsed_s",
        "valid_s",
        "unknown_s",
        "measured_s",
        "censored_s",
        "below_s",
        "samples",
        "intervals",
        "below_samples",
    ]:
        delta = (phase["full"][k] or 0) - sum(
            (phase[stage][k] or 0) for stage in ["outside_contact", "during_contact"]
        )
        check("partition_" + k, round(delta, 10), 0, ok=abs(delta) < 1e-8)
    check("ttc_threshold", d["threshold_s"], 1.5, "本批")
    check("ttc_cap", d["cap_s"], 5.0, "本批")
    check("recovery_mask", rec["speeds"]["discrepancy_with_entrants"], 0, impact="单列")
    check(
        "cross_horizon_cohort",
        set(row["matched_n"] for row in s["plan"]["matched_windows"])
        == {rec["roots"]["reference_complete"]},
        True,
    )
    check("solver_failure_steps", q["solver_failure_steps"], 0, impact="保留实测")
    check(
        "known_velocity_on_entry",
        rec["speeds"]["native_velocity_samples"],
        rec["speeds"]["transitions"],
        impact="速度未知",
        reason="位姿消息没有原生瞬时速度",
    )
    if checks[-1]["status"] == "FAIL":
        checks[-1]["status"] = "NA"
    table(out / "checks.csv", checks)
    status = dict(
        passed=all(row["impact"] != "阻断" for row in checks),
        n=len(checks),
        non_blocking=[r["check"] for r in checks if r["status"] != "PASS" and r["impact"] != "阻断"],
        failed=[r["check"] for r in checks if r["impact"] == "阻断"],
        report=review.name,
        review_sha256=digest(review / "summary.json"),
    )
    savej(out / "gate.json", status)
    print(status, flush=True)
    require(status["passed"], "Core data gate failed")
