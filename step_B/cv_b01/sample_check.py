"""Diagnostic on partial C02 neighbourhood tables. Not a complete BEV evaluation.

Only the XY positions can be reconstructed. Dummy z and orientation never
participate in this centre-only diagnostic. No steering or scoring occurs.
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .cv import Box, Frame, History, HISTORY, DT_US
from step_C.online_c02.world import Scope, RearAxle
from step_C.online_c02.clock import Clock

HORIZONS = (1, 10, 20, 30, 40, 50, 64)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def array(row, fields):
    return np.array([float(row[k]) for k in fields.split()])


def reduce_errors(label, rows):
    result = []
    for tick in HORIZONS:
        data = [r for r in rows if r[0] == tick]
        if not data:
            continue
        e = np.array([r[1] for r in data])
        result.append(dict(session=label, seconds=tick / 10, pairs=len(e),
                           unique_session_ids=len(set(r[2] for r in data)),
                           mean_xy_m=round(e.mean(), 5), median_xy_m=round(np.median(e), 5),
                           p90_xy_m=round(np.quantile(e, .9), 5)))
    return result


def run(root, dest):
    logs = read(root / "clocks.csv")
    motion = {(x["session"], int(x["t0_us"])): x for x in read(root / "motion.csv")
              if x["label"].startswith("C-")}
    rigs = {(x["session"], int(x["t0_us"])): array(x, "x y z qx qy qz qw")
            for x in read(root / "choices.csv") if x["group"] == "C"}
    tracks = {(x["run"], x["key"]): (array(x, "length width height"), int(x["channel"]))
              for x in read(root / "tracks.csv")}
    meta = json.loads((root / "provenance.json").read_text())["sessions"]
    total = 0
    seen = 0
    full = 0
    speeds = []
    summary = []
    errors = []
    for row in logs:
        if row["group"] != "C":
            continue
        label, sid = row["label"], row["session"]
        clock = Clock(*(int(row[k]) for k in ("first", "planned_last", "source_last")))
        scope = Scope(row["scene"], sid, row["asset_sha"])
        hist = History(scope, clock)
        cal = meta[label]["rig_to_box"]
        offset = np.array([cal["vec"].get(k, 0.) for k in "xyz"])
        box_rot = Rotation.from_quat([cal["quat"].get(k, 0.) for k in "xyzw"])
        positions = {}
        predictions = []
        for i in range(clock.nodes):
            t = clock.first + i * DT_US
            m = motion[sid, t]
            if m["label"] != label or int(m["step"]) != i:
                raise ValueError("mixed clock")
            rig = rigs[sid, t]
            rot = Rotation.from_quat(rig[3:])
            ctr = (rig[:3] + rot.apply(offset))[:2]
            fwd = (rot * box_rot).as_matrix()[:2, 0]
            fwd /= np.linalg.norm(fwd)
            R = np.stack([fwd, [-fwd[1], fwd[0]]], axis=1)
            pts = {}
            for prefix in ("nearest", "ahead", "behind"):
                key = m[prefix + "_id"]
                if key in ("NA", "-", ""):
                    continue
                xy = ctr + R @ array(m, f"{prefix}_dx_m {prefix}_dy_m")
                if key in pts:
                    np.testing.assert_allclose(pts[key], xy, atol=1e-9)
                    continue
                pts[key] = xy
                prev = positions.get((t - DT_US, key))
                v = m[prefix + "_projected_mps"]
                if prev is not None and v not in ("NA", "-", ""):
                    speeds.append(abs(10 * (xy - prev) @ fwd - float(v)))
            boxes = []
            for key, xy in pts.items():
                size, ch = tracks[row["run"], key]
                boxes.append(Box(key, [*xy, 0., 0., 0., 0., 1.], size, ch))
                positions[t, key] = xy
            hist.observe(Frame(scope, t, boxes))
            f = hist.forecast(RearAxle(scope, t, rig))
            total += 1
            seen += len(boxes)
            for j, key in enumerate(f.snapshot.keys):
                if f.observations[j] != HISTORY + 1:
                    continue
                full += 1
                for tick in HORIZONS:
                    predictions.append((tick, key, t, f.snapshot.poses[tick-1, j, :2].copy()))
        # Match endpoints only after all predictions have been made.
        samples = []
        for tick, key, t, pred in predictions:
            later = positions.get((t + tick * DT_US, key))
            if later is not None:
                samples.append((tick, np.linalg.norm(pred - later), (sid, key)))
        errors.extend(samples)
        summary.extend(reduce_errors(label, samples))
    summary.extend(reduce_errors("pooled_descriptive", errors))
    if not speeds or not summary:
        raise ValueError("no validation pairs")
    print(f"C02 partial XY: {total} ticks, {seen} unique object-ticks, {full} with 21 observations")
    print(f"independent one-step projected speed checks: {len(speeds)}, "
          f"p99 absolute residual {np.quantile(speeds, .99):.6g} m/s, max {max(speeds):.6g} m/s")
    if max(speeds) > .01:
        raise ValueError("review the relative-pose conversion")
    with dest.open("x", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    print("Only selected neighbour centres, matched endpoint required. No occupancy or driving inference.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c02_return", type=Path)
    parser.add_argument("new_csv", type=Path)
    args = parser.parse_args()
    run(args.c02_return, args.new_csv)
