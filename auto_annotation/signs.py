# SPDX-License-Identifier: Apache-2.0
"""Sign observations. Association uses geometry only, independent of either label."""
from collections import Counter, defaultdict

from auto_annotation import lights
from auto_annotation.map_fields import STOP
from auto_annotation.signals import VIEWS

UNKNOWN = "unknown"
MIN_IOU = 0.25
MIN_SIDE = 8
GAP = 0.10
SCORE_MARGIN = 0.10
RULES = {
    STOP: "stop",
    "TRAFFIC_SIGN_REGULATORY_R1_YIELD": "yield",
    "TRAFFIC_SIGN_REGULATORY_R2_SPEED_LIMIT": "speed_limit",
    "TRAFFIC_SIGN_REGULATORY_R3_NO_LEFT_TURN": "no_left_turn",
    "TRAFFIC_SIGN_REGULATORY_R3_NO_RIGHT_TURN": "no_right_turn",
    "TRAFFIC_SIGN_REGULATORY_R5_DO_NOT_ENTER": "do_not_enter",
    "TRAFFIC_SIGN_WARNING_W3_STOP_AHEAD": "stop_ahead",
    "TRAFFIC_SIGN_REGULATORY_R10_NO_TURN_ON_RED": "no_turn_on_red",
}


def compare(category, label):
    if label == UNKNOWN:
        return "unknown"
    expected = RULES.get(category)
    if not expected:
        return "not_comparable"
    if label.startswith("speed_limit_") and expected == "speed_limit":
        return "family_only"
    return "agree" if label == expected else "conflict"


def extent(b):
    return min(b[2] - b[0], b[3] - b[1])


def overlap(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / max(1e-9, area_a + area_b - intersection)


def best(pairs):
    if not pairs:
        return None
    pairs = sorted(pairs, reverse=True)
    if pairs[0][0] < MIN_IOU or (len(pairs) > 1 and pairs[0][0] - pairs[1][0] < GAP):
        return None
    return pairs[0][1]


def associate(hits, detections):
    """Require a unique mutual best match, including a gap over nearby alternatives."""
    by_tag = defaultdict(list)
    by_detection = defaultdict(list)
    for tag, h in hits.items():
        if h["box"] is None:
            continue
        for i, det in enumerate(detections):
            iou = overlap(h["box"], det["box"])
            if iou > 0:
                by_tag[tag].append((iou, i))
                by_detection[i].append((iou, tag))
    matches = {}
    for tag, edges in by_tag.items():
        i = best(edges)
        if i is not None and best(by_detection[i]) == tag:
            matches[tag] = (i, max(edges)[0])
    return matches, {
        t for t, e in by_tag.items() if max(e)[0] >= MIN_IOU and t not in matches
    }


def crop(image, box):
    if box is None:
        return None
    h, w = image.shape[:2]
    x, y, r, b = lights.box_pixels(box, w, h, 0.25)
    if x >= r or y >= b or extent(box) < 4:
        return None
    return lights.thumbnail(image[y:b, x:r])


def camera(hits, raw, threshold):
    matches, ambiguous = associate(hits, raw)
    detections = [dict(d, detection_index=i, tag=None) for i, d in enumerate(raw)]
    views = {}
    for tag, h in hits.items():
        box = h["box"]
        result = dict(
            uv=h["uv"],
            box=box,
            distance_m=h["distance_m"],
            short_side_px=extent(box) if box else 0,
            label=UNKNOWN,
            reason="no_detection",
        )
        views[tag] = result
        if box is None:
            result["reason"] = "no_full_box"
        elif tag in ambiguous:
            result["reason"] = "ambiguous_match"
        elif tag in matches:
            i, iou = matches[tag]
            det = detections[i]
            det["tag"] = tag
            side = min(extent(box), extent(det["box"]))
            result.update(
                detection_index=i,
                score=det["score"],
                detected_label=det["label"],
                iou=round(iou, 5),
                detected_box=det["box"],
                short_side_px=side,
            )
            if side < MIN_SIDE:
                result["reason"] = "too_small"
            elif det["score"] < threshold:
                result["reason"] = "low_score"
            elif det["score"] - det["runner_up_score"] < SCORE_MARGIN:
                result["reason"] = "uncertain_class"
            else:
                result.update(label=det["label"], reason="accepted")
        elif extent(box) < MIN_SIDE:
            result["reason"] = "too_small"
    return views, detections


def inventory_for(objects, meta):
    signs = {k: v for k, v in objects.items() if v["kind"] in {"stop", "sign"}}
    if (
        len(signs) != meta["map_counts"]["signs"]
        or len(set(o["map_id"] for o in signs.values())) != len(signs)
        or sum(o["category"] == STOP for o in signs.values())
        != meta["map_counts"]["stop_signs"]
    ):
        raise ValueError("Sign map identity or count changed")
    return signs


def review_frame(frame, images, net, signs, history, threshold, stats, ui):
    observed = defaultdict(dict)
    pictures = defaultdict(dict)
    detections = {}
    stamp = int(frame["stamp_ns"])
    when = {k: frame[k] for k in ("index", "stamp_ns", "time_s")}
    for cam in VIEWS:
        image = images.read(frame, cam)
        hits = {}
        for h in frame["cameras"][cam]["hits"]:
            tag = h["tag"]
            if tag not in signs:
                continue
            if tag in hits:
                raise ValueError(f"Duplicate sign {tag} in {cam}")
            hits[tag] = h
        views, rows = camera(hits, net(image), threshold)
        detections[cam] = rows
        for det in rows:
            det["map_id"] = signs[det["tag"]]["map_id"] if det["tag"] else None
            stats["detections"] += 1
            if not det["tag"]:
                stats["unmatched"] += 1
                ui["unmatched"].append(
                    dict(**when, cam=cam, **det, crop=crop(image, det["box"]))
                )
        for tag, view in views.items():
            observed[tag][cam] = view
            pictures[tag][cam] = dict(**view, crop=crop(image, view["box"]))
    observations = []
    for tag, views in sorted(observed.items()):
        candidate = lights.fuse(views)
        confirmed = history.step(tag, stamp, candidate)
        confirmed.pop("elements")
        obj = signs[tag]
        check = compare(obj["category"], confirmed["label"])
        core = dict(candidate=candidate, confirmed=confirmed, map_check=check)
        observations.append(
            dict(
                tag=tag,
                map_id=obj["map_id"],
                map_category=obj["category"],
                lanes=obj["lanes"],
                views=views,
                **core,
            )
        )
        ui["by_tag"][tag].append(dict(**when, views=pictures[tag], **core))
        stats["projected_sign_frames"] += 1
        stats["camera_conflicts"] += int(candidate["reason"] == "camera_conflict")
        stats["map_conflicts"] += int(check == "conflict")
        if confirmed["label"] != UNKNOWN:
            stats["confirmed"] += 1
    return dict(**when, observations=observations, detections=detections)


def initial(key, signs):
    ui = dict(**key, signs=signs, by_tag=defaultdict(list), unmatched=[])
    stats = Counter(
        {
            k: 0
            for k in (
                "detections",
                "unmatched",
                "projected_sign_frames",
                "confirmed",
                "camera_conflicts",
                "map_conflicts",
            )
        }
    )
    return stats, ui
