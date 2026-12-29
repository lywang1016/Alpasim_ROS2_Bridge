"""Synthetic checks only. Never mixed into the real batch denominator."""

import sys
from pathlib import Path

import numpy as np

from ..controlled import CASES, fixture
from ..stomp_e01.replay import table
from ..stomp_e01.search import seed_for
from .prepare import rebuild
from .solve import Config, optimize


def run(dest):
    z = {
        "xyz": np.c_[np.linspace(0.75, 48.0, 64), np.zeros((64, 2))],
        "rot": np.tile(np.eye(3), (64, 1, 1)),
    }
    fit, _ = rebuild(z["xyz"], z["rot"])
    records = []
    for case in CASES:
        _, env = fixture(case)
        for i in range(5):
            rec, _, o, r = optimize(fit, z, env, seed_for(case, 0, i), Config())
            records.append(
                dict(
                    case=case,
                    rep=i,
                    seed=rec["seed"],
                    J=rec["all_trials"][rec["selected"]]["J"],
                    feasible=int(rec["feasible"] is not None),
                    obs_min=o.gap_m[1:].min(),
                    grid=o.grid_m[1:].min(),
                    road_min=r.gap_m[1:].min(),
                    margin=int(o.grid_m[1:].min() <= 0.5),
                    n=rec["trials"],
                )
            )
    table(dest, records)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
