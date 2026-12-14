# SPDX-License-Identifier: Apache-2.0
"""Audit typed map IDs and geometry. No lane, signal phase or maneuver is imputed."""

import math
import re
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

from auto_annotation.map_source import AuditError

STOP = "TRAFFIC_SIGN_REGULATORY_R1_STOP"


def ident(value):
    if value is None or isinstance(value, (list, dict, bool)):
        return ""
    return str(value).strip()


def seq(x):
    return x if isinstance(x, (list, tuple)) else ([] if x is None else [x])


def point(p, dims="xyz"):
    return isinstance(p, dict) and all(
        isinstance(p.get(k), (int, float)) and math.isfinite(p[k]) for k in dims
    )


def line(points):
    return (
        isinstance(points, list)
        and len(points) >= 2
        and all(point(p, "xy") for p in points)
    )


def valid(k, g):
    if k == "lane":
        return line(g.get("left_rail")) and line(g.get("right_rail"))
    if k in ("traffic_light", "traffic_sign"):
        return point(g.get("center"))
    if k == "lane_line":
        return line(g.get("line_rail"))
    return line(g.get("location"))


def links(data, *, resolved=None):
    """Check both orientations against typed ID sets. No nearest-neighbor guesses."""
    geo = {}
    stats = {}
    labels = defaultdict(set)
    for k in (
        "lane",
        "lane_line",
        "traffic_light",
        "traffic_sign",
        "wait_line",
        "intersection_area",
        "road_boundary",
        "crosswalk",
        "drivable_space",
    ):
        rows = data.get(k, [])
        found = {}
        types = Counter()
        ids = Counter()
        geometry = poses = 0
        for r in rows:
            key = r.get("key") or {}
            g = r.get(k) or {}
            mid = ident(key.get("map_id"))
            if mid:
                ids[mid] += 1
            if g.get("egomotion_label_class_id"):
                labels[k].add(g["egomotion_label_class_id"])
            if not valid(k, g):
                continue
            geometry += 1
            if (
                point(g.get("orientation"), "xyzw")
                and sum(g["orientation"][v] ** 2 for v in "xyzw") > 0
            ):
                poses += 1
            if mid:
                found[mid] = g
                if g.get("category"):
                    types[str(g["category"])] += 1
        # Multiple rows per ID cannot be used as an unambiguous static spatial join.
        geo[k] = {key: g for key, g in found.items() if ids[key] == 1}
        if k in data:
            stats[k] = dict(
                rows=len(rows),
                with_id=sum(ids.values()),
                geometry_rows=geometry,
                unique_joinable=len(geo[k]),
                duplicate_ids=sum(v > 1 for v in ids.values()),
            )
            if types:
                stats[k]["categories"] = dict(sorted(types.items()))
            if k in ("traffic_light", "traffic_sign"):
                stats[k]["with_pose_3d"] = poses
    lanes = geo["lane"]
    waits = geo["wait_line"]
    stop = {mid for mid, g in geo["traffic_sign"].items() if g.get("category") == STOP}
    by_base = defaultdict(set)
    implied = set()
    for mid in waits:
        parts = mid.split("-")
        if len(parts) >= 2 and parts[1] in lanes:
            implied.add((parts[1], mid))
            by_base[(parts[1], parts[0])].add(mid)
    controls = {
        "LIGHT_TO_LANE": "traffic_light",
        "SIGN_TO_LANE": "traffic_sign",
        "WAIT_LINE_TO_LANE": "wait_line",
    }
    grouped = defaultdict(list)
    for r in data.get("association", []):
        k = (r.get("key") or {}).get("kind")
        if k:
            grouped[k].append(r.get("association") or {})
    rel = {}
    pairs = defaultdict(set)
    for kind, obj in controls.items():
        count = Counter()
        for a in grouped.get(kind, []):
            subjects = [ident(x) for x in seq(a.get("subjects")) if ident(x)]
            objects = [ident(x) for x in seq(a.get("objects")) if ident(x)]
            if not subjects or not objects:
                count["empty_rows"] += 1
                continue
            if len(subjects) > 1 and len(objects) > 1:
                count["ambiguous_multi_rows"] += 1
                continue
            for s in subjects:
                for o in objects:
                    count["raw_pairs"] += 1
                    matches = []
                    for lane, target, direction in (
                        (s, o, "lane_in_subjects"),
                        (o, s, "lane_in_objects"),
                    ):
                        if lane not in lanes:
                            continue
                        if target in geo[obj]:
                            matches.append((lane, target, direction, "exact"))
                        elif obj == "wait_line":
                            matches.extend(
                                (lane, w, direction, "composite")
                                for w in by_base.get((lane, target), ())
                            )
                    if len(matches) != 1:
                        count["ambiguous_pairs" if matches else "unmatched_pairs"] += 1
                        continue
                    lane, target, direction, method = matches[0]
                    count[direction] += 1
                    count[method] += 1
                    pairs[obj].add((lane, target))
        p = pairs[obj]
        rel[kind] = dict(
            rows=len(grouped.get(kind, [])),
            unique_pairs=len(p),
            unique_lanes=len({a for a, b in p}),
            unique_targets=len({b for a, b in p}),
            **count,
        )
    light_lanes = {lane for lane, _ in pairs["traffic_light"]}
    explicit_wait = {lane for lane, _ in pairs["wait_line"]}
    marked_wait = {
        lane for lane, w in pairs["wait_line"] if waits[w].get("is_implicit") is False
    }
    possible_wait = explicit_wait | {lane for lane, _ in implied}
    stop_pairs = {(lane, mid) for lane, mid in pairs["traffic_sign"] if mid in stop}
    stop_lanes = {a for a, _ in stop_pairs}
    fanout = Counter(lane for lane, _ in pairs["traffic_light"])
    fanin = Counter(mid for _, mid in pairs["traffic_light"])
    summary = dict(
        lanes=len(lanes),
        lights=len(geo["traffic_light"]),
        signs=len(geo["traffic_sign"]),
        stop_signs=len(stop),
        stop_signs_linked=len({b for _, b in stop_pairs}),
        stop_lane_pairs=len(stop_pairs),
        stop_lanes=len(stop_lanes),
        wait_lines=len(waits),
        light_rows=rel["LIGHT_TO_LANE"]["rows"],
        light_lane_pairs=len(pairs["traffic_light"]),
        linked_lights=len(fanin),
        light_lanes=len(light_lanes),
        multi_light_lanes=sum(v > 1 for v in fanout.values()),
        lights_linked_to_multiple_lanes=sum(v > 1 for v in fanin.values()),
        light_lanes_with_wait_relation=len(light_lanes & explicit_wait),
        light_lanes_with_nonimplicit_wait=len(light_lanes & marked_wait),
        light_lanes_with_wait_including_id_hint=len(light_lanes & possible_wait),
        stop_lanes_with_wait_relation=len(stop_lanes & explicit_wait),
        wait_id_hint_pairs=len(implied),
        wait_id_hint_matches=len(implied & pairs["wait_line"]),
    )
    examples = []
    for lane in sorted(light_lanes, key=lambda j: (-fanout[j], j))[:3]:
        examples.append(
            dict(
                lane=lane,
                direction_attribute=lanes[lane].get("lane_direction"),
                lights=sorted(b for a, b in pairs["traffic_light"] if a == lane),
                wait_lines=sorted(b for a, b in pairs["wait_line"] if a == lane),
            )
        )
    # Let the offline viewer use the exact same joins as the audit.
    if resolved is not None:
        resolved.update(geometry=geo, pairs=pairs)
    return dict(
        summary=summary,
        geometry=stats,
        relations=rel,
        association_kinds={k: len(v) for k, v in sorted(grouped.items())},
        light_lane_examples=examples,
        ego_frame_references={k: sorted(v) for k, v in labels.items()},
    )


def xodr(blob):
    if re.search(b"<!DOCTYPE|<!ENTITY", blob, re.I):
        raise AuditError("unexpected_xml_declaration")
    doc = ET.fromstring(blob)
    tags = Counter()
    dynamic = Counter()
    types = Counter()
    for x in doc.iter():
        tag = x.tag.split("}")[-1]
        tags[tag] += 1
        if tag == "signal":
            dynamic[x.get("dynamic", "unknown")] += 1
            types[x.get("type", "unknown")] += 1
    return dict(
        tags={
            k: tags[k]
            for k in (
                "road",
                "lane",
                "signal",
                "signalReference",
                "validity",
                "controller",
                "control",
                "phase",
                "state",
            )
        },
        dynamic_attribute=dict(dynamic),
        signal_types=dict(types),
    )
