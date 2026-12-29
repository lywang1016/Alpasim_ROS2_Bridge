"""Compare the arbitrary-K adapter with the original live six-candidate result."""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import dynamics
import numpy as np
import progress_score
import scoring

from step_C.online_c02.navigation import route_progress

from ..stomp_e01.replay import rows, table
from .geometry import World, angles, map_for, read, require


def check(pair):
    folder, row = pair
    name = row["label"] + "-%03d" % int(row["step"])
    z = read(folder / (name + ".npz"))
    w = World(z, *map_for(folder / (name.split("-")[1] + ".npz")))
    original = read(row["choice"])
    ctx = route_progress(z["route"], w.off, z["xyz"] + z["rot"] @ w.off)
    error = 0.0
    n = 0
    for ids in (
        ([0, 1, 2, 3, 4, 5], [4, 0, 2, 3, 5, 1], [5], [1, 1, 1, 3, 0, 3, 3])
        if int(row["step"]) == 0
        else ([0, 1, 2, 3, 4, 5],)
    ):
        x, r = z["xyz"][ids], z["rot"][ids]
        layers = w.query(x, r)
        for k in ("om", "rm", "obs", "road"):
            np.testing.assert_array_equal(layers[k], original[k][ids], err_msg=name + k)
        poses = np.dstack((x[:, :, :2], angles(r)))
        advances = (
            [
                progress_score.net_progress(
                    z["route"][np.isfinite(z["route"]).all(1), :2], w.off[:2], v[:, :2]
                )[0]
                for v in x + r @ w.off
            ]
            if ctx.available
            else [None] * len(ids)
        )
        a = scoring.score(
            poses,
            dynamics.Initial(*z["state"]),
            layers["obs"],
            layers["road"],
            ctx,
            advances_m=advances,
        )
        for k, val in dict(
            S=a.s,
            Q=a.q,
            progress=a.progress_term,
            F=a.dynamics.feasible,
            first_c=a.first_collision_tick,
            first_r=a.first_road_tick,
        ).items():
            error = max(error, float(np.max(abs(val.astype(float) - original[k][ids]))))
        n += len(ids)
    require(error < 1e-7, name)
    return dict(name=name, n=n, error=error)


if __name__ == "__main__":
    root = Path(os.environ["V"])
    for group, branch in [("C", "E"), ("B", "D")]:
        with ProcessPoolExecutor(8) as pool:
            a = list(
                pool.map(
                    check,
                    [
                        (root / "feed" / branch, r)
                        for r in rows(root / "input/inputs.csv")
                        if r["label"][0] == group
                    ],
                )
            )
        table(root / (branch + "_arbitrary.csv"), a)
        print(group, len(a), sum(r["n"] for r in a), max(x["error"] for x in a))
