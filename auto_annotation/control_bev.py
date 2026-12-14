# SPDX-License-Identifier: Apache-2.0
"""Inspectable lane and wait-line evidence. Nothing here grants right of way."""

from collections import Counter
from itertools import chain

import numpy as np

from auto_annotation import grid, signs
from auto_annotation.static_map import M, N, segment_pixels

CIRCLES = ("red", "yellow", "green")
UNKNOWN = "unknown"
PRIOR = ("stop", "yield")
CHANNELS = (
    "marked_wait",
    "implicit_wait",
    "unspecified_wait",
    "linked_light",
    "red",
    "yellow",
    "green",
    "signal_complete",
    "partial",
    "compound",
    "conflict",
    "unknown",
    "ambiguous_wait",
    "map_stop",
    "map_yield",
    "seen_stop",
    "seen_yield",
    "sign_conflict",
    "overlap",
    "signal_invalid",
)


def points(value, n=2):
    pts = np.array(value, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != n or len(pts) < 2 or not np.isfinite(pts).all():
        raise ValueError("Invalid map polyline")
    return pts


def validate_ids(ids, table, label):
    if (
        not isinstance(ids, list)
        or len(set(ids)) != len(ids)
        or any(x not in table for x in ids)
    ):
        raise ValueError(f"Missing or duplicate {label} reference")


def graph(links):
    """Use the typed pairs resolved in 6A, including their original string IDs."""
    lanes = {}
    waits = {}
    objects = links["objects"]
    seen = set()
    for wid, item in links["waiting"].items():
        points(item["points"])
        if not any(item["implicit"] is v for v in (True, False, None)):
            raise ValueError("Invalid wait marking")
        waits[wid] = dict(**item, lanes=[], lights=[], signs=[], ambiguous=False)
    for lid, item in links["lanes"].items():
        for rail in ("left", "right"):
            points(item[rail])
        validate_ids(item["wait"], waits, "wait")
        lanes[lid] = dict(**item, lights=[], signs=[])
        for wid in item["wait"]:
            waits[wid]["lanes"].append(lid)
            if len(item["wait"]) > 1:
                waits[wid]["ambiguous"] = True
    for tag, o in objects.items():
        light = o["kind"] == "light"
        key = light, o["map_id"]
        if (
            o["kind"] not in ("light", "stop", "sign")
            or not tag.startswith("L" if light else "S")
            or not o["map_id"]
            or key in seen
            or np.shape(o["xyz"]) != (3,)
            or not np.isfinite(o["xyz"]).all()
        ):
            raise ValueError(f"Invalid or duplicate control {tag}")
        seen.add(key)
        validate_ids(o["lanes"], lanes, "lane")
        for lid in o["lanes"]:
            lanes[lid]["lights" if light else "signs"].append(tag)
    for group in waits.values():
        for field in ("lights", "signs"):
            group[field] = sorted(
                {tag for lid in group["lanes"] for tag in lanes[lid][field]}
            )
    for g in chain(lanes.values(), waits.values()):
        g["rules"] = sorted(
            {
                signs.RULES[objects[tag]["category"]]
                for tag in g["signs"]
                if signs.RULES.get(objects[tag]["category"]) in PRIOR
            }
        )
    result = dict(objects=objects, lanes=lanes, waiting=waits)
    if links.get("signal_unavailable"):
        if any(obj["kind"] == "light" for obj in objects.values()):
            raise ValueError(
                "Unavailable signal evidence cannot contain projected lamps"
            )
        result["signal_unavailable"] = True
        for group in chain(lanes.values(), waits.values()):
            group["signal_unavailable"] = True
    return result


def coverage(g):
    data = {}
    for name in ("light", "stop", "yield"):
        objs = [
            o
            for o in g["objects"].values()
            if (
                o["kind"] == "light"
                if name == "light"
                else signs.RULES.get(o["category"]) == name
            )
        ]
        lanes = {lid for o in objs for lid in o["lanes"]}
        by_count = Counter(len(g["lanes"][i]["wait"]) for i in lanes)
        data[name] = dict(
            objects=len(objs),
            unlinked=sum(not o["lanes"] for o in objs),
            lanes=len(lanes),
            with_wait=len(lanes) - by_count[0],
            without_wait=by_count[0],
            multiple_waits=len(lanes) - by_count[0] - by_count[1],
        )
    return data


def phase(group, obs):
    tags = group["lights"]
    if not tags:
        return UNKNOWN if group.get("signal_unavailable") else "none"
    rows = [obs.get(k, {}) for k in tags]
    values = [r["label"] for r in rows if r.get("label", UNKNOWN) != UNKNOWN]
    if any(r.get("reason") == "camera_conflict" for r in rows) or len(set(values)) > 1:
        return "conflict"
    if not values:
        return UNKNOWN
    if values[0] not in CIRCLES:
        return "compound"
    if len(values) != len(tags):
        return "partial"
    return values[0]


def state(group, obs):
    color = phase(group, obs)
    visible = [obs[tag] for tag in group["signs"] if tag in obs]
    seen = sorted({v["label"] for v in visible if v["label"] in PRIOR})
    sign_conflict = (
        any(
            v.get("map_check") == "conflict" or v["reason"] == "camera_conflict"
            for v in visible
        )
        or len(set(seen).union(group["rules"])) > 1
    )
    if group.get("ambiguous") and group["lights"]:
        color = "ambiguous_wait"
    return dict(signal=color, seen=seen, sign_conflict=sign_conflict)


def states(g, obs):
    return {
        name: {
            key: state(group, obs)
            for key, group in g[name].items()
            if group["lights"] or group["signs"] or group.get("signal_unavailable")
        }
        for name in ("lanes", "waiting")
    }


class WaitGrid:
    """Project each linked line, then resolve shared cells independent of draw order."""

    def __init__(self, g):
        self.graph = g
        self.lines = {wid: points(w["points"]) for wid, w in g["waiting"].items()}

    def render(self, ref, groups):
        raw = np.zeros((len(CHANNELS), N * N), np.uint8)
        mask = dict(zip(CHANNELS, raw))
        used = np.zeros(N * N, bool)
        for wid, line in self.lines.items():
            p = np.column_stack(grid.local_xy(line[:, 0], line[:, 1], ref))
            if (np.min(p, axis=0) > N * M / 2).any() or (
                np.max(p, axis=0) < -N * M / 2
            ).any():
                continue
            cells = np.unique(segment_pixels(p[:-1], p[1:]))
            if not cells.size:
                continue
            g = self.graph["waiting"][wid]
            marking = {
                True: "implicit_wait",
                False: "marked_wait",
                None: "unspecified_wait",
            }[g["implicit"]]
            mask[marking][cells] = 1
            mask["overlap"][cells[used[cells]]] = 1
            used[cells] = True
            if wid not in groups:
                continue
            st = groups[wid]
            if g["lights"]:
                mask["linked_light"][cells] = 1
            if st["signal"] != "none":
                mask[st["signal"]][cells] = 1
            if g["ambiguous"]:
                mask["ambiguous_wait"][cells] = 1
                continue
            for label in g["rules"]:
                mask["map_" + label][cells] = 1
            for label in st["seen"]:
                mask["seen_" + label][cells] = 1
            if st["sign_conflict"]:
                mask["sign_conflict"][cells] = 1

        counts = sum(mask[k] for k in CIRCLES)
        blocked = mask["overlap"].astype(bool)
        mask["conflict"][counts > 1] = 1
        mask["signal_complete"][:] = (counts == 1) & ~blocked
        mask["signal_invalid"][:] = mask["linked_light"] & (1 - mask["signal_complete"])
        if self.graph.get("signal_unavailable"):
            mask["signal_invalid"][used] = 1
        for k in CIRCLES:
            mask[k][blocked] = 0
        mask["sign_conflict"][:] |= (mask["map_stop"] | mask["seen_stop"]) & (
            mask["map_yield"] | mask["seen_yield"]
        )
        # STOP/YIELD flags are separate evidence channels, including conflicts.
        return np.packbits(raw.reshape(len(CHANNELS), N, N), axis=-1, bitorder="little")


def read_masks(path, frame):
    """Read a single row number in the review (may differ from the original 6A index)."""
    with np.load(path, allow_pickle=False) as archive:
        planes = np.unpackbits(
            archive["packed"][frame], axis=-1, bitorder="little", count=N
        )
        return dict(zip(archive["channels"].tolist(), planes, strict=True))
