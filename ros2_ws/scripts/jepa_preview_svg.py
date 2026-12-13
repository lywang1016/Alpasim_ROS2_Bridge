# SPDX-License-Identifier: Apache-2.0
"""Offline Step 5 presentation graphics. The label arrays are never resampled."""

from __future__ import annotations

import math

import numpy as np
from alpasim_dataset_tools.jepa_static import M, N

# Display names, swatches and default visibility. The same order is used by the
# interactive page and by the standalone SVGs written alongside the QA masks.
ACTORS = ("vehicle", "pedestrian", "cycle", "other")
CONTROLS = (
    ("road", "Road surface", True),
    ("center", "Centerlines", True),
    ("boundary", "Lane boundaries", True),
    ("edge", "Road edges", True),
    ("wait", "Explicit wait lines", True),
    ("implicit", "Implicit wait lines", False),
    ("arrow", "Lane direction", True),
    ("conflict", "Direction conflicts", False),
    ("grid", "Distance grid", True),
    ("type", "Edge classes", False),
    ("vehicle", "Vehicles", True),
    ("pedestrian", "Pedestrians", True),
    ("cycle", "Two-wheelers", True),
    ("other", "Other actors", True),
    ("ego", "Ego origin", True),
    ("trace", "Ego history", True),
)
ORDER = (
    "road",
    "conflict",
    "grid",
    "boundary",
    "center",
    "edge",
    "tall_curb",
    "barrier",
    "implicit",
    "wait",
    "arrow",
    *ACTORS,
    "trace",
    "ego",
    "key",
)
WIDTH = 1024
SCALE = WIDTH / (N * M)
MID = WIDTH / 2
OPEN = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" '
    'width="3072" height="3072" stroke-linejoin="round" stroke-linecap="round">'
)


def pos(x, y):
    return MID - SCALE * y, MID - SCALE * x


def paths(curves, *, closed=False):
    """All lane polygons wind alike so overlapping lanes form a union."""
    out = []
    for curve in curves:
        points = np.asarray(curve)[:, :2]
        if len(points) < 2:
            continue
        if (points.min(axis=0) > 65).any() or (points.max(axis=0) < -65).any():
            continue
        if closed:
            x, y = points.T
            if x @ np.roll(y, -1) < y @ np.roll(x, -1):
                points = points[::-1]
        xy = MID - points[:, ::-1] * SCALE
        out.append(
            "M" + " ".join(f"{x:.2f},{y:.2f}" for x, y in xy) + ("Z" if closed else "")
        )
    return "".join(out)


def line(d, color, width, opacity=1):
    if not d:
        return ""
    return (
        f'<path d="{d}" fill="none" stroke="{color}" '
        f'stroke-width="{width}" stroke-opacity="{opacity}"/>'
    )


def guides(ego):
    title = "Forward" if ego else "Local +X"
    return (
        '<g fill="#0b1521" fill-opacity="0.91">'
        '<rect x="22" y="22" width="145" height="46" rx="8"/>'
        '<rect x="22" y="938" width="110" height="63" rx="8"/></g>'
        '<path d="M45 55V35M38 42L45 35 52 42M37 981V988H117V981" '
        'stroke="#e2efff" stroke-width="2.5" fill="none"/>'
        '<g font-family="Arial, sans-serif" font-size="19" fill="#eff7ff">'
        f'<text x="65" y="52" font-weight="bold">{title}</text>'
        '<text x="77" y="968" text-anchor="middle">10 m</text></g>'
    )


def layers(frame, vectors, colors):
    """Build SVG only from finite geometry, fixed strings and internal colors."""
    result = {}
    surface = paths(vectors["road"], closed=True)
    if surface:
        result["road"] = (
            f'<path d="{surface}" fill="{colors["road"]}" fill-rule="nonzero"/>'
        )
    for key, source, width, opacity in (
        ("boundary", "boundary", 1.75, 0.87),
        ("center", "center", 1.65, 0.92),
        ("edge", "road_edges", 2.9, 1),
        ("barrier", "barrier", 3.8, 1),
        ("tall_curb", "tall_curb", 3.8, 1),
        ("wait", "wait_lines", 3.5, 1),
        ("implicit", "implicit_wait", 2.2, 0.94),
    ):
        result[key] = line(paths(vectors.get(source, [])), colors[key], width, opacity)
    grid = "".join(f"M{i} 0V1024M0 {i}H1024" for i in range(32, WIDTH, 80) if i != MID)
    result["grid"] = line(grid, "#adcbea", 1.2, 0.095) + line(
        "M512 0V1024M0 512H1024", "#d6edff", 1.4, 0.20
    )
    # Direction glyphs deliberately stay tied to the validated grid, including
    # its conflict mask. Do not infer a unique heading from crossing centerlines.
    arrows = []
    for row, col, dx, dy in frame["arrows"]:
        x, y = (col + 0.5) * WIDTH / N, (row + 0.5) * WIDTH / N
        arrows.append(
            f"M{x + 7 * dy:.2f} {y + 7 * dx:.2f}l{-14 * dy:.2f} {-14 * dx:.2f}"
            f"l{5 * dy - 4 * dx:.2f} {5 * dx + 4 * dy:.2f}m{-5 * dy + 4 * dx:.2f} {-5 * dx - 4 * dy:.2f}"
            f"l{5 * dy + 4 * dx:.2f} {5 * dx - 4 * dy:.2f}"
        )
    result["arrow"] = line("".join(arrows), "#b7f4ec", 1.95, 0.87)
    for _, _, kind, x, y, yaw, length, width in frame["actors"]:
        cx, cy = pos(x, y)
        angle = -math.degrees(yaw)
        w, h = width * SCALE, length * SCALE
        key = ACTORS[kind]
        stroke = min(1.85, min(w, h) * 0.22)
        result[key] = result.get(key, "") + (
            f'<g transform="translate({cx:.3f} {cy:.3f}) rotate({angle:.4f})" '
            f'stroke="#0a2538" stroke-width="{stroke:.3f}">'
            f'<rect x="{-w / 2:.3f}" y="{-h / 2:.3f}" width="{w:.3f}" height="{h:.3f}" fill="{colors[key]}"/>'
            f'<path d="M0 0V{-h / 2:.3f}"/></g>'
        )
    if frame["ego"]:
        result["trace"] = line(
            paths([frame["history"]]) if frame["history"] else "", colors["ego"], 4
        )
        result["ego"] = (
            f'<path d="M512 492L500 524L512 519L524 524Z" fill="{colors["ego"]}" '
            'stroke="#0b2537" stroke-width="2.3"/>'
        )
    else:
        result["key"] = line("M503 512H521M512 503V521", "#f7fbff", 2)
    result["key"] = result.get("key", "") + guides(frame["ego"])
    return {key: value for key, value in result.items() if value}


def header(colors):
    return OPEN + f'<rect width="1024" height="1024" fill="{colors["bg"]}"/>'


def standalone(art, colors):
    enabled = {k for k, _, show in CONTROLS if show} | {"key"}
    return (
        header(colors)
        + "".join(art.get(k, "") for k in ORDER if k in enabled)
        + "</svg>\n"
    )
