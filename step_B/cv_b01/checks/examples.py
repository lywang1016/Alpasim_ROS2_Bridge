"""Post-seal matched error by history length and inspection of fixed A01R samples."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..a01r_io import RUNS, check, load_fields, metadata, read, write
from ..sample_check import HORIZONS
from .replay import check_seal

# (step, actor ID). Selections are for inspection only, chosen after the full evaluation.
CASES = {"S1c": {54: "103"}, "S4": {4: "11"}, "S2": {49: "15"}, "S5": {93: "110"}}


def examples(f, root, dest):
    src = check_seal(root)
    out = dest / "examples"
    nodes = {(r["run"], int(r["step"])): r for r in read(root / "assessment/paired.csv")}
    gt = load_fields(f / "result/inputs.npz", "run step obs")
    lookup = {(r, s): i for i, (r, s) in enumerate(zip(gt["run"], gt["step"], strict=True))}
    errors = defaultdict(list)
    paths = []
    for run in RUNS:
        _, clock, tracks, _ = metadata(run)
        d = load_fields(f / f"cache/{run}.npz", "actors rig centers")
        index = {k: j for j, k in enumerate(tracks)}
        for i in range(clock.nodes):
            z = load_fields(src / run / f"{i:03d}.npz", "key now counts vel poses obs")
            idx = [index[k] for k in z["key"]]
            future = d["actors"][i + 1 : i + 65, idx, :3]
            dist = np.linalg.norm(z["poses"][..., :2] - future[..., :2], axis=-1)
            counts = z["counts"]
            for h in HORIZONS:
                for label, subset in (
                    ("1", counts == 1),
                    ("2-20", (counts > 1) & (counts < 21)),
                    ("21", counts == 21),
                ):
                    v = dist[h - 1, subset]
                    errors[run, h, label].extend(v[np.isfinite(v)])
            if run not in CASES or i not in CASES[run]:
                continue
            key = CASES[run][i]
            j = z["key"].tolist().index(key)
            rig = d["rig"][i]
            rot = Rotation.from_quat(rig[3:]).as_matrix()
            xy = (z["poses"][:, j, :3] - rig[:3]) @ rot
            truth = (future[:, j] - rig[:3]) @ rot
            check(np.isfinite(truth).all(), "example requires continuous observations")
            now = (z["now"][j, :3] - rig[:3]) @ rot
            row = nodes[run, i]
            b, c = int(row["b"]), int(row["c"])
            ci = lookup[run, i]
            for tick in range(64):
                paths.append(
                    {
                        "run": run,
                        "step": i,
                        "t0_us": row["t0_us"],
                        "tick": tick + 1,
                        "key": key,
                        "n": counts[j],
                        "vx_world": z["vel"][j, 0],
                        "vy_world": z["vel"][j, 1],
                        "x0": now[0],
                        "y0": now[1],
                        "predicted_x": xy[tick, 0],
                        "predicted_y": xy[tick, 1],
                        "recorded_x": truth[tick, 0],
                        "recorded_y": truth[tick, 1],
                        "world_xy_m": dist[tick, j],
                        "edge": row["edge"],
                        "b": b,
                        "c": c,
                        "b_center_x": d["centers"][i, b, tick, 0],
                        "b_center_y": d["centers"][i, b, tick, 1],
                        "b_forecast_m": z["obs"][b, tick],
                        "b_recorded_m": gt["obs"][ci, b, tick],
                        "c_recorded_m": gt["obs"][ci, c, tick],
                    }
                )
    summary = []
    for group in (*RUNS, "FIRST5"):
        for h in HORIZONS:
            for label in ("1", "2-20", "21"):
                values = [
                    v
                    for run in RUNS
                    if (run != "R1" if group == "FIRST5" else group == run)
                    for v in errors[run, h, label]
                ]
                row = {"run": group, "seconds": h / 10, "history": label, "n": len(values)}
                stats = (
                    (np.mean(values), np.median(values), np.quantile(values, 0.9), max(values))
                    if values
                    else ["NA"] * 4
                )
                summary.append(
                    row | dict(zip(("mean_m", "median_m", "p90_m", "max_m"), stats, strict=True))
                )
    write(dest / "diagnostics/by_history.csv", summary)
    write(out / "paths.csv", paths)
    write(
        out / "six.csv",
        [
            r
            for r in read(root / "assessment/candidates.csv")
            if (r["run"], int(r["step"]))
            in {(k, i) for k in CASES for i in CASES[k]} | {("S5", 44)}
        ],
    )
    print(len(paths), "case ticks. XY errors grouped by history on all matched IDs.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("c01", "run", "dest"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    examples(a.c01, a.run, a.dest)
