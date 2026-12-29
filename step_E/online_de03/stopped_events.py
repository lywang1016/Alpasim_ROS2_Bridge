"""Unaggregated, witnessed event diagnostics only. No U or normalized progress on a prefix."""

import sys
from pathlib import Path
import os
from unittest.mock import patch
import numpy as np
from eval.schema import EvalConfig
from omegaconf import OmegaConf
from a_pilot.score import FLAGS
from step_C.online_c02.contacts import details
from step_C.online_c02.evaluate import reconstruct
from step_C.online_c02.local import P, read, get_source, require, write, pose, rows
from step_C.online_c02.validate import parsed
from .stop import RejectedFit
from .diagnostics import inspect


def events(label):
    stop = RejectedFit(label)
    src = P / "reviews" / label
    gate = read(src / "gate.json")
    require(
        gate["status"] == "NO_VALID_OUTPUT" and gate["seal"] == stop.seal, "prefix seal"
    )
    home = Path(os.environ["X"]) / "tables" / label
    clock, _, vm, _ = get_source(stop.run)
    raw = dict(asl=stop.asl, config=stop.job / "native/eval-config.yaml")
    cfg = OmegaConf.merge(EvalConfig, OmegaConf.load(raw["config"]))
    df, _, length, sim = reconstruct(raw, stop.job, vm, cfg, stop.t)
    result = {
        t: dict(
            ts=t,
            label=label,
            session=gate["session"],
            step=i,
            t_s=i / 10,
            coverage="PREFIX_ONLY",
        )
        for i, t in enumerate(range(clock.first, stop.t + 1, 100000))
    }
    names = FLAGS + (
        "dist_to_gt_trajectory",
        "progress",
        "min_distance_to_obstacle_m",
        "min_distance_to_lane_boundary_m",
        "eval_relevant",
    )
    for row in df.to_dicts():
        t = int(row["timestamps_us"])
        k = row["name"]
        if t in result and k in names and row["valid"]:
            require(k not in result[t], "duplicate event")
            result[t][k] = row["values"]
    for x in result.values():
        require(
            all(x[k] in (0, 1) for k in FLAGS)
            and x["eval_relevant"]
            and bool(x["collision_any"]) == any(x[k] for k in FLAGS[1:4]),
            "prefix events",
        )
        x.update(
            fault=int(x["collision_front"] or x["collision_lateral"]),
            along_gt_m=x["progress"] * length,
        )
    series = list(result.values())
    require(len(series) == gate["nodes"], "event support")
    write(home / "events.csv", series)
    details(label, sim, vm, series, home)
    print({k: sum(int(x[k]) for x in series) for k in FLAGS})
    # The driver feed survived. Join ASL sensed pose and independently rebuilt scores.
    with patch("step_C.online_c02.validate.layout", stop.asl_location):
        rec, _ = parsed(stop.job)
    scores = rows(src / "scores.csv")[-6:]
    z = stop.feed
    end = dict(
        sdk_xyz=z["xyz"],
        sdk_rot=z["rot"],
        times=z["times"],
        control=z["state"],
        route=z["route"],
        rig=z["rig"],
        est=pose(rec[stop.t]["sensed"][0]),
        **{
            k: np.array([float(s[k]) for s in scores])
            for k in ("S", "Q", "first_c", "first_r")
        },
        F=np.array([s["F"] == "True" for s in scores]),
    )
    with patch("step_C.online_c02.local.layout", stop.asl_location):
        inspect(label, raw, end)


if __name__ == "__main__":
    events(sys.argv[1])
