"""Synthetic controls and the historical near-stop rejection, independently measured."""

import os
import sys
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..controlled import fixture
from ..stomp_e01.replay import check, rows, table
from ..stomp_e01.vector_check import VectorCheck, static_gap
from .curve import actual
from .prepare import rebuild
from .solve import Config, optimize


def static_controls(path):
    z = dict(
        xyz=np.c_[np.linspace(0.75, 48.0, 64), np.zeros((64, 2))],
        rot=np.tile(np.eye(3), (64, 1, 1)),
    )
    fit, _ = rebuild(z["xyz"], z["rot"])
    u = np.unique(np.r_[fit[0].u, fit[0].at, np.linspace(0.0, 48.0, 12001)])
    result = []
    for row in rows(path / "final_controlled.csv"):
        _, env = fixture(row["case"])
        audit = VectorCheck(env.map, env.rig, Rotation.identity(), env.dims)
        trace, p, obs, road = optimize(fit, z, env, int(row["seed"]), Config())
        v = trace["all_trials"][trace["selected"]]
        check(v["J"] == float(row["J"]), row["case"])
        fine = actual(fit, np.array(v["c"]), v["near"], u)
        centers = np.c_[fine.rear, u * 0.0] + Rotation.from_euler(
            "z", fine.yaw[:, None]
        ).apply(env.offset)
        body, rg, _, mixed = audit.evaluate(centers, fine.yaw)
        og = np.full(len(body), 10.0)
        for box in env.objects:
            og = np.minimum(
                og, static_gap(sh.polygons(body), sh.Polygon(box), env.dims)
            )
        ix = np.searchsorted(u, p.u)
        err = max(abs(og[ix] - obs.gap_m).max(), abs(rg[ix] - road.gap_m).max())
        check(not mixed and err < 1e-6, "synthetic body")
        result.append(
            dict(
                case=row["case"],
                rep=row["rep"],
                draws=trace["trials"],
                repair=trace["repair"],
                low=trace["lowest"],
                safe=trace["feasible"],
                selected=trace["selected"],
                max_ds=np.diff(fine.s).max(),
                min_obs=og.min(),
                min_road=rg.min(),
                grid_obs=obs.grid_m.min(),
                grid_road=road.grid_m.min(),
                max_err=err,
                buffer_miss=int(obs.grid_m.min() > 0.5 and og.min() <= 0.5),
            )
        )
    print(
        "synthetic",
        len(result),
        "hits",
        sum(min(x["min_obs"], x["min_road"]) <= 0 for x in result),
        "grid discrepancy",
        sum(x["buffer_miss"] for x in result),
    )
    return result


def near_stop(root):
    rec = []
    with np.load(root / "regression/B-S2-110-excluded.npz") as z:
        t = z["t"]
        xy = np.vstack(([0.0, 0.0], z["xyz"][:, :2]))
        a = np.unwrap(np.r_[0.0, z["yaw"]])
        keep = z["keep"]
        f, _ = rebuild(z["xyz"], z["rot"])
        for typ, ts in [
            ("rejected_diagnostic_only", t),
            (
                "coalesced",
                np.interp(
                    t,
                    t[keep],
                    np.r_[
                        0.0,
                        np.cumsum(np.linalg.norm(np.diff(xy[keep], axis=0), axis=1)),
                    ],
                ),
            ),
        ]:
            sp = CubicSpline(
                ts[keep], xy[keep], bc_type=((1, [1.0, 0.0]), "natural"), axis=0
            )
            dense = np.unique(
                np.r_[
                    ts,
                    np.linspace(0, ts[-1], max(101, int(np.ceil(ts[-1] / 0.025)) + 1)),
                ]
            )
            norm = np.linalg.norm(sp(dense, 1), axis=1)
            arc = cumulative_trapezoid(norm, dense, initial=0.0)
            at = np.interp(ts, dense, arc)
            stations = np.linspace(0.0, arc[-1], int(np.ceil(arc[-1] / 0.25)) + 1)
            param = np.interp(stations, arc, dense)
            approx = np.column_stack([np.interp(at, stations, v) for v in sp(param).T])
            yaw = np.interp(at, stations, np.unwrap(np.arctan2(*sp(param, 1).T[::-1])))
            rec.append(
                dict(
                    method=typ,
                    ratio_lo=norm.min(),
                    ratio_hi=norm.max(),
                    max_xy=np.linalg.norm(approx - xy, axis=1).max(),
                    max_yaw=abs(yaw - a).max(),
                    end_error=np.linalg.norm(approx[-1] - xy[-1]),
                    arc=arc[-1],
                    correspondences=len(at) - 1,
                )
            )
        check(abs(rec[-1]["max_xy"] - f[0].xy_error) < 1e-10, "stationary reference")
    print(rec)
    return rec


if __name__ == "__main__":
    root = Path(os.environ["Z"])
    dest = Path(sys.argv[1])
    dest.mkdir()
    table(dest / "near_stop.csv", near_stop(root))
    table(dest / "controlled_dense.csv", static_controls(root))
