"""Sweep supplement. Bound movement, refine uncertain intervals, retain both verdicts."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely as sh
from eval.data import RenderableTrajectory

from ..stomp_e01.vector_check import body_corners
from .inspect import (
    ROOT,
    VEH,
    at_native,
    check,
    data_for,
    episodes,
    preload,
    rows,
    table,
    verify,
)


def uncertain(gaps, limit):
    """Endpoint lower bounds: an interior zero needs their sum in travel."""
    return (np.abs(gaps[:-1]) + np.abs(gaps[1:]) <= limit) | (
        np.signbit(gaps[:-1]) != np.signbit(gaps[1:])
    )


def evidence(task):
    folder, row, dest = task
    rec, z, shape, env, vector, vm, sc, tree = data_for(task)
    art = row["artifact"]
    f = ROOT / ("review_" + folder.name) / "paths" / (art + ".npz")
    with np.load(f) as src:
        g = dict(src)
    u, s = g["u"], g["s"]
    box = VEH[rec["label"]]
    mp = env.map
    ctr = g["center"]
    xyz = g["world"]
    yaw = g["yaw"]
    corners = body_corners(ctr, yaw, z["dims"])
    pt = np.dstack(
        [
            np.concatenate([ctr[:, None, :2], corners], axis=1),
            np.repeat(ctr[:, 2, None], 5, axis=1),
        ]
    )
    foot = pt @ env.rot.T + z["rig"][:3]
    d, idx = mp.tree.query(foot)
    dh = np.abs(mp.anchors[idx, 2] - foot[:, :, 2])
    closest = d.max(axis=1)
    # Anchor and road-side evidence. Test the entire center polyline as well as points.
    track = sh.LineString(ctr[:, :2])
    same = np.all(abs(mp.edges[:, :, 2] - xyz[0, 2]) < 3, axis=1)
    ia = vector.tree.query(track, predicate="dwithin", distance=2.0)
    ia = ia[same[ia]]
    center_dist = float(sh.distance(track, vector.segments[ia]).min(initial=2.0))
    ids = sc._possible_lanes(vm, xyz[:1])[0]
    initial_center = sh.Point(xyz[0, :2])
    inside = any(sc._lane_polygon(l).covers(initial_center) for l in ids)
    # Even when contact is absent, require connection to a known lane.
    anchor_line = None
    if not inside:
        for lane in ids:
            a = lane.center.points
            nearest = a[np.argmin(np.linalg.norm(a[:, :3] - xyz[0], axis=1)), :3]
            if np.linalg.norm(nearest - xyz[0]) > 6:
                continue
            link = sh.LineString([nearest[:2], xyz[0, :2]])
            if not len(tree.query(link, predicate="intersects")):
                anchor_line = float(link.length)
                break
    # For the official failure rule a road edge closer than 1 mm is necessary.
    # Use all map rails (any layer) and the enclosing sharp-corner rectangle first.
    if "rounded_gap" in g:
        native_gap = g["rounded_gap"]
    else:
        vol = RenderableTrajectory(
            np.arange(1, len(u) + 1, dtype=np.uint64), xyz, g["q"], box
        )
        polys = sh.polygons(vol.corners)
        indices, dist = tree.query_nearest(
            polys, return_distance=True, all_matches=False
        )
        native_gap = np.empty(len(u))
        native_gap[indices[0]] = dist
    # Conservative padding for float32 in the native body builder.
    eps = max(2e-5, 8 * np.finfo(np.float32).eps * (float(abs(xyz).max()) + 5))
    R = np.linalg.norm(z["offset"][:2] + 0.5 * z["dims"][:2])
    ds = np.maximum(np.diff(s), np.linalg.norm(np.diff(g["rear"], axis=0), axis=1))
    lim = (1 + 0.35 * R) * ds * 1.25 + 1.0e-8
    anchor_slack = 6 - closest
    und = uncertain(g["gap"], lim)
    und |= native_gap[:-1] + native_gap[1:] <= lim + 2 * (0.001 + eps)
    und |= g["native"][:-1] | g["native"][1:]
    und |= uncertain(anchor_slack, lim)
    selected = np.flatnonzero(und)
    out = dict(
        artifact=art,
        interv=len(u) - 1,
        uncertain=len(selected),
        initial_lane=int(inside),
        lane_link=anchor_line,
        center_dist=center_dist,
        anchor_max=float(closest.max()),
        zmax=float(dh.max()),
        corner_radius=R,
        native_tol=eps,
        extra=0,
        extra_max_ds=0.0,
        new_body=0,
        new_native=0,
        suspect=int(g["suspect"].any()),
        anchor_fail=0,
        unverified=int(
            not (inside or anchor_line is not None)
            or center_dist < 0.1
            or np.any(dh > 3)
            or np.any(closest > 6)
            or not g["valid"].all()
            or g["suspect"].any()
        ),
    )
    all_s = s
    native = g["native"]
    hit = g["gap"] <= 0
    gap = g["gap"]
    if len(selected):
        # Include a narrow neighborhood on each side for detecting transient re-entry.
        ii = np.unique(
            np.clip(np.r_[selected, selected - 1, selected + 1], 0, len(s) - 2)
        )
        cnt = np.maximum(2, np.ceil(ds[ii] / 0.000085).astype(int))
        k = np.repeat(ii, cnt)
        j = np.arange(len(k)) - np.repeat(cnt.cumsum() - cnt, cnt)
        uq = u[k] + np.diff(u)[k] * j / np.repeat(cnt, cnt)
        uq = np.setdiff1d(uq, u)
        if len(uq):
            new = shape.evaluate(uq)
            n2, polys = at_native(vm, sc, box, new)
            body, b2, _, mixed = vector.evaluate(new["center"], new["yaw"])
            oo, rr = env.query(body, new["center"][:, 2])
            check(np.max(abs(b2 - rr.gap_m)) < 1e-7, "sweep geometry")
            out["unverified"] |= int(
                bool(mixed or rr.suspect_outside.any() or oo.gap_m.min() <= 0)
            )
            out["extra"] = len(uq)
            uq_idx = np.searchsorted(u, uq) - 1
            q2 = np.interp(uq, u, s)
            out["extra_max_ds"] = float(np.max(ds[ii] / cnt))
            out["new_native"] = int(np.any(n2 & ~native[uq_idx] & ~native[uq_idx + 1]))
            out["new_body"] = int(np.any((b2 <= 0) & ~hit[uq_idx] & ~hit[uq_idx + 1]))
            order = np.argsort(np.r_[u, uq])
            all_s = np.r_[s, q2][order]
            native = np.r_[native, n2][order]
            gap = np.r_[gap, b2][order]
            hit = gap <= 0
            np.savez_compressed(
                dest / "paths" / (art + ".npz"),
                u=uq,
                s=q2,
                native=n2,
                gap=b2,
                refine=ii,
                body=body,
                valid=rr.valid & oo.valid,
            )
    out.update(episodes(hit, all_s, "body_"))
    out.update(episodes(native, all_s, "native_"))
    out["min_gap"] = float(gap.min())
    out["peak"] = max(0.0, -float(gap.min()))
    out["worst"] = float(all_s[gap.argmin()])
    out["before_native_exit"] = (
        max(0.0, -float(gap[all_s <= float(out["native_return_s"] or 0)].min()))
        if native[0]
        else 0.0
    )
    return out


def run(mode, dest, workers):
    folder = ROOT / mode
    aud = ROOT / ("review_" + mode)
    if mode not in ("refs", "oldextra"):
        verify(folder / "runs.csv", (folder / "SEALED").read_text())
    verify(aud / "review.csv", (aud / "SEALED").read_text())
    a = (
        rows(aud / "review.csv")
        if mode in ("refs", "oldextra")
        else rows(folder / "runs.csv")
    )
    dest.mkdir()
    (dest / "paths").mkdir()
    preload(set(r["name"].rsplit("-", 1)[0] for r in a))
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        output = list(pool.map(evidence, [(folder, row, dest) for row in a]))
    table(dest / "sweep.csv", output)
    print(
        "sweep",
        len(output),
        "uncertain states",
        sum(x["unverified"] for x in output),
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
