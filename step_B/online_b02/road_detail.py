"""S5 executed rear-axle poses against same-height recorded rails, independent of scoring."""

import os
from pathlib import Path

import numpy as np
import shapely as sh
from grid import segment_data
from scipy.spatial.transform import Rotation

from step_C.online_c02.local import F, O, load, require, rows, write


def run():
    scene = load(F / "cache/S5.npz")
    edges, ids = segment_data(scene["edge"], scene["split"])
    seg = edges[:, 1] - edges[:, 0]
    sq = np.sum(seg[:, :2] ** 2, axis=1)
    offset = scene["offset"]
    extent = scene["dims"][:2] / 2
    body = sh.box(*(offset[:2] - extent), *(offset[:2] + extent))
    out = []

    def records(filename, label):
        return [r for r in rows(O / filename) if r["label"] == label]

    for label in ("A-S5", "B-S5", "C-S5"):
        plans = records("choices.csv", label)
        for q, z in zip(plans, records("motion.csv", label), strict=True):
            require(q["t0_us"] == z["t0_us"], "realized pose clock")
            rig = np.array(
                [q[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")], float
            )
            rot = Rotation.from_quat(rig[3:]).as_matrix()
            center = rig[:3] + rot @ offset
            frac = np.clip(
                ((center - edges[:, 0])[:, :2] * seg[:, :2]).sum(axis=1) / sq, 0, 1
            )
            dz = np.abs(edges[:, 0, 2] + frac * seg[:, 2] - center[2])
            keep = dz <= 3
            local = ((edges[keep] - rig[:3]) @ rot)[:, :, :2]
            d = sh.distance(body, sh.linestrings(local))
            if len(d):
                k = d.argmin()
                out.append(
                    dict(
                        label=label,
                        session=q["session"],
                        run="S5",
                        group=q["group"],
                        step=q["step"],
                        t0_us=q["t0_us"],
                        rail_idx=ids[keep][k],
                        native_edge_m=z["raw_edge_m"],
                        native_offroad=z["offroad"],
                        rect_edge_m=d[k],
                        rect_touch=int(d[k] == 0),
                        rect_within_05m=int(d[k] <= 0.5),
                    )
                )
        here = [v for v in out if v["label"] == label]
        require(len(here) == len(plans), "missing rails")
        print(
            label,
            min(here, key=lambda v: v["rect_edge_m"]),
            sum(v["rect_touch"] for v in here),
            sum(v["rect_within_05m"] for v in here),
        )
    for ref in rows(Path(os.environ["OLD"]) / "return/S5_edge.csv"):
        z = next(
            v for v in out if v["label"] == ref["label"] and v["step"] == ref["step"]
        )
        require(
            float(ref["rect_edge_m"]) == z["rect_edge_m"]
            and float(ref["native_edge_m"]) == float(z["native_edge_m"]),
            "S5 legacy geometry",
        )
    write(O / "S5_edge.csv", out)


if __name__ == "__main__":
    run()
