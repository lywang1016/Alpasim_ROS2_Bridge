"""Count raw pixels independently by testing cell centres in box coordinates."""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from step_C.online_c02.world import HIGH, LOW, RES

from ..a01r_io import RUNS, check, load_fields, metadata, read, write
from ..sample_check import HORIZONS
from .replay import check_seal

SHAPE = np.rint((HIGH - LOW) / RES).astype(int)


def occupancy(pose, lengths, rig):
    present = np.isfinite(pose[:, 0])
    boxes = pose[present]
    if not len(boxes):
        return np.empty(0, dtype=int)
    local = Rotation.from_quat(rig[3:]).inv()
    xy = local.apply(boxes[:, :3] - rig[:3])[:, :2]
    forward = (local * Rotation.from_quat(boxes[:, 3:])).apply([1.0, 0.0, 0.0])[:, :2]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    half = lengths[present, :2] / 2
    bounds = abs(forward) * half[:, 0, None] + abs(forward[:, ::-1]) * half[:, 1, None]
    lo = np.maximum(0, np.ceil((xy - bounds - LOW) / RES - 0.5)).astype(int)
    hi = np.minimum(SHAPE, np.floor((xy + bounds - LOW) / RES - 0.5) + 1).astype(int)
    width = np.maximum(hi - lo, 0)
    count = width.prod(1)
    idx = np.repeat(np.arange(len(xy)), count)
    start = (count.cumsum() - count)[idx]
    dx, dy = np.divmod(np.arange(len(idx)) - start, width[idx, 1])
    ix, iy = lo[idx, 0] + dx, lo[idx, 1] + dy
    x = LOW[0] + (ix + 0.5) * RES - xy[idx, 0]
    y = LOW[1] + (iy + 0.5) * RES - xy[idx, 1]
    c, s = forward[idx].T
    inside = (abs(x * c + y * s) <= half[idx, 0]) & (abs(y * c - x * s) <= half[idx, 1])
    return np.unique((ix * SHAPE[1] + iy)[inside])


def audit(f, root, dest):
    src = check_seal(root)
    assessed = {
        (r["run"], round(float(r["seconds"]) * 10)): r
        for r in read(root / "assessment/horizons.csv")
    }
    rows = []
    for run in RUNS:
        clock = metadata(run)[1]
        data = load_fields(f / f"cache/{run}.npz", "actors sizes rig")
        sums = {h: np.zeros(3, dtype=np.int64) for h in HORIZONS}
        for i in range(clock.nodes):
            pred = load_fields(src / run / f"{i:03d}.npz", "poses size")
            rig = data["rig"][i]
            for h in HORIZONS:
                p = occupancy(pred["poses"][h - 1], pred["size"], rig)
                q = occupancy(data["actors"][i + h], data["sizes"], rig)
                tp = np.intersect1d(p, q, assume_unique=True).size
                sums[h] += [tp, len(p) - tp, len(q) - tp]
        for h, (tp, fp, fn) in sums.items():
            ref = assessed[run, h]
            check(
                [tp, fp, fn] == [int(ref[k]) for k in ("occ_tp", "occ_fp", "occ_fn")],
                f"pixel counts {run} {h}: {tp} {fp} {fn}",
            )
            rows.append(
                {
                    "run": run,
                    "tick": h,
                    "windows": clock.nodes,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "iou": tp / (tp + fp + fn),
                    "status": "PASS",
                }
            )
        print(
            run,
            clock.nodes * len(HORIZONS),
            "window/horizon pairs, all aggregate pixel counts match",
        )
    write(dest / "pixels.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("c01", "run", "dest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.c01, args.run, args.dest)
