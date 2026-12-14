# SPDX-License-Identifier: Apache-2.0
"""OpenDRIVE-only recordings. Keep road-local references separate from ROS map coordinates."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET

from auto_annotation import map_fields as fields

STATUS = "XODR_ONLY"
PROFILE = "XODR_ROS_VECTOR_V1"
UNAVAILABLE = ("barrier", "tall_curb", "signal_phase", "signal_lane_links")


def rig_anchor(z):
    """Only retain the rigid anchor for possible later reprojection, never the trajectory."""
    name = "rig_trajectories.json"
    if z.namelist().count(name) != 1 or z.getinfo(name).file_size > 16 * 1024**2:
        return None
    try:
        raw = z.read(name)
        mat = json.loads(raw)["T_world_base"]
        if (
            not isinstance(mat, list)
            or len(mat) != 4
            or any(
                not isinstance(row, list)
                or len(row) != 4
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
                for row in mat
            )
        ):
            return None
        if mat[-1] != [0, 0, 0, 1]:
            return None
        r = [row[:3] for row in mat[:3]]
        if any(
            abs(sum(x * y for x, y in zip(a, b)) - (i == j)) > 1e-4
            for i, a in enumerate(r)
            for j, b in enumerate(r)
        ):
            return None
        det = sum(
            r[0][i]
            * (
                r[1][(i + 1) % 3] * r[2][(i + 2) % 3]
                - r[1][(i + 2) % 3] * r[2][(i + 1) % 3]
            )
            for i in range(3)
        )
        if abs(det - 1.0) > 1e-4:
            return None
        return dict(T_world_base=mat, source_sha256=hashlib.sha256(raw).hexdigest())
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        return None


def tag(node):
    return node.tag.rsplit("}", 1)[-1]


def inventory(directory, manifest):
    """The caller already verified the recording, manifest and member hashes."""
    entries = manifest["files"]
    if (
        manifest["map_status"] != STATUS
        or "map.xodr" not in entries
        or any(g["summary"]["lanes"] for g in manifest["groups"].values())
        or any(
            k.endswith("/lane.parquet") and v.get("rows") != 0
            for k, v in entries.items()
        )
    ):
        raise ValueError(
            "Cannot downgrade an ambiguous or malformed Parquet map to OpenDRIVE"
        )
    blob = (directory / "map.xodr").read_bytes()
    if b"\0" in blob:
        raise ValueError("Unsupported XML encoding")
    stats = fields.xodr(blob)
    root = ET.fromstring(blob)
    if (
        tag(root) != "OpenDRIVE"
        or stats != manifest.get("xodr")
        or not any(
            tag(r) == "road" and any(tag(x) == "lane" for x in r.iter()) for r in root
        )
    ):
        raise ValueError("OpenDRIVE lane inventory does not match a verified road map")

    # Keep the raw road ID and lane validity interval. Neither is a ROS lane ID.
    signals = []
    controllers = []
    for road in root:
        if tag(road) == "road":
            for node in road.iter():
                if tag(node) in ("signal", "signalReference"):
                    signals.append(
                        dict(
                            road_id=road.get("id"),
                            kind=tag(node),
                            attributes=node.attrib,
                            validity=[x.attrib for x in node if tag(x) == "validity"],
                        )
                    )
        elif tag(road) == "controller":
            controllers.append(
                dict(
                    attributes=road.attrib,
                    controls=[x.attrib for x in road if tag(x) == "control"],
                )
            )
    return dict(
        summary=stats,
        signals=signals,
        controllers=controllers,
        coordinate_system="OpenDRIVE road-local s,t. No projection or phase inferred.",
        anchor_saved=manifest.get("xodr_anchor") is not None,
    )


def index(items):
    ids = [str(x["id"]) if x.get("id") is not None else "" for x in items]
    counts = Counter(ids)
    valid = {k: row for k, row in zip(ids, items) if k.strip() and counts[k] == 1}
    return valid, len(items) - len(valid)


def vector_controls(vm, geom, evidence):
    """Use only explicit references within the validated vector map."""
    waits, bad_waits = index(vm.get("wait_lines", []))
    signs, bad_signs = index(vm.get("traffic_signs", []))
    waiting = {}
    for key in ("wait_lines", "implicit_wait"):
        for wid, line in geom.lines[key]:
            if wid in waits:
                item = waits[wid]
                waiting[wid] = dict(
                    points=line[:, :2].round(3).tolist(),
                    implicit=item.get("is_implicit"),
                    category=item.get("wait_line_type") or "UNKNOWN",
                )
    objects = {}
    by_id = {}
    for mid, item in sorted(signs.items()):
        try:
            xyz = [float(item["position"][k]) for k in "xyz"]
            if not all(math.isfinite(v) for v in xyz):
                raise ValueError
        except (KeyError, TypeError, ValueError, OverflowError):
            bad_signs += 1
            continue
        category = item.get("sign_type") or "UNKNOWN"
        category = {
            "STOP": fields.STOP,
            "YIELD": "TRAFFIC_SIGN_REGULATORY_R1_YIELD",
        }.get(category, category)
        key = f"S{len(objects)+1:02d}"
        by_id[mid] = key
        objects[key] = dict(
            map_id=mid,
            kind="stop" if category == fields.STOP else "sign",
            category=category,
            xyz=xyz,
            lanes=[],
        )
    lanes = {}
    missing = defaultdict(int)
    for lane in vm["lanes"]:
        lid = str(lane["id"])
        if lid not in geom.lanes:
            continue

        def resolve(field, table):
            ids = lane.get(field, [])
            if not isinstance(ids, list):
                raise ValueError(f"Bad lane references for {field}")
            keys = {str(i) for i in ids}
            missing[field] += len(keys - table.keys())
            return sorted(keys & table.keys())

        marks = resolve("wait_line_ids", waiting)
        linked = resolve("traffic_sign_ids", by_id)
        if not (marks or linked):
            continue
        _, left, right, _ = geom.lanes[lid]
        lanes[lid] = dict(
            direction="UNKNOWN",
            left=left[:, :2].round(3).tolist(),
            right=right[:, :2].round(3).tolist(),
            wait=marks,
        )
        for mid in linked:
            objects[by_id[mid]]["lanes"].append(lid)
    summary = dict(
        lanes=len(geom.lanes),
        lights=0,
        linked_lights=0,
        signs=len(objects),
        stop_signs=sum(o["kind"] == "stop" for o in objects.values()),
        wait_lines=len(waiting),
    )
    audit = dict(
        source=PROFILE,
        summary=summary,
        vector_lane_ids=len(geom.lanes),
        shared_lane_ids=None,
        light_table="UNAVAILABLE_XODR",
        missing_tables=[
            "lane",
            "association",
            "traffic_light",
            "traffic_sign",
            "wait_line",
        ],
        skipped_signs=bad_signs,
        skipped_waits=bad_waits + len(waits) - len(waiting),
        unresolved_references=dict(missing),
        xodr=evidence,
        unavailable=list(UNAVAILABLE),
    )
    return (
        dict(objects=objects, lanes=lanes, waiting=waiting, signal_unavailable=True),
        audit,
    )
