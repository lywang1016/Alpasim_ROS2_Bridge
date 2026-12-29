"""Local integration tests using archived inputs, before any new session."""

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
from scipy.spatial.transform import Rotation
from alpasim_utils.geometry import (
    Pose,
    Trajectory,
    trajectory_from_grpc,
    trajectory_to_grpc,
)
import scoring
import dynamics
from step_C.online_c02.clock import Clock
from step_E.st_e02.geometry import map_for, read
from step_E.st_e02.planner import Planner, plan_hash
from .entry import Selected
from .reference import compare_local, local_arrays, for_policy
from .r27 import R27
from .live import json_data


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("accepted invalid reference")


def loopback(sel, decision):
    t, ts = sel.t0, sel.future.times
    est = Pose(
        np.array([17.0, -32.0, 1.5]),
        Rotation.from_euler("xyz", [0.03, 0.02, -0.8]).as_quat(),
    )
    samples = []
    for x, r in zip(sel.xyz, sel.rot, strict=True):
        v = dict(x=x, r=r)
        a = local_arrays(t, ts, v, plan_hash(ts, x, r))
        samples.append(trajectory_to_grpc(Trajectory(*a).transform(est)))
    edge = sel.winner
    orig = trajectory_from_grpc(samples[edge])
    for i, (x, r) in enumerate(zip(sel.xyz, sel.rot, strict=True)):
        p = NS(
            output=dict(plan_hash=plan_hash(ts, x, r)),
            vectors=dict(x=x, r=r),
            method="P",
        )
        plan, err = for_policy(
            p,
            t0=t,
            times=ts,
            parent_idx=i,
            edge_idx=edge,
            samples=samples,
            original=orig,
            estimated_pose=est,
        )
        assert (plan is orig) == (i == edge) and max(err) < 0.001
    plan, err = sel.policy_plan(decision, samples, orig, est)
    assert (plan is orig) == (decision.method == "P")
    expected = local_arrays(t, ts, decision.vectors, decision.output["plan_hash"])
    compare_local(plan.transform(est.inverse()), expected)
    rejects(lambda: compare_local(plan, expected))
    bad = expected[0].copy()
    bad[20] += 1
    rejects(lambda: compare_local(plan.transform(est.inverse()), (bad, *expected[1:])))


def run():
    data = Path(os.environ["T"]) / "validation/feed"
    with (Path(os.environ["KIT"]) / "audit/frozen_1120.csv").open() as f:
        old = {v["name"]: v for v in csv.DictReader(f)}
    with (Path(os.environ["E02"]) / "return/tables/gate.csv").open() as f:
        gate = {v["artifact"]: v for v in csv.DictReader(f) if v["mode"] == "P"}
    for name in (
        "C-S2-000",
        "C-S2-002",
        "C-S2-103",
        "C-S4-005",
        "C-S5-000",
        "B-S2-110",
        "B-S4-012",
        "B-S5-000",
        "B-S5-013",
    ):
        src, r, index = name.split("-")
        info = old[name]
        side = info["branch"]
        root = data / side
        z = read(root / (name + ".npz"))
        t = int(z["t0"])
        k = int(z["sent"])
        mp = map_for(root / (r + ".npz"))
        p = Planner(z, mp)
        layer = p.w.query(z["xyz"], z["rot"])
        scores = scoring.score(
            dynamics.sdk_to_rig(z["xyz"], z["rot"]),
            p.initial,
            layer["obs"],
            layer["road"],
            p.ctx,
        )
        assert scoring.choose(scores, k) == k
        snap = NS(
            current=NS(scope=name, t_us=t, pose_w_rig=z["rig"]),
            times=z["times"],
            poses=z["actors"],
            keys=z["keys"],
            sizes=z["sizes"],
            channels=z["channels"],
        )
        sel = Selected(
            side,
            name,
            Clock(t, t + 100000, t + 6500000),
            t,
            snap,
            k,
            scores,
            p.ctx,
            layer,
            z["xyz"],
            z["rot"],
            k,
            tuple(z["state"]),
            z["route"],
            NS(snapshot=snap, frames_available=21),
        )
        mask = (z["channels"] == 3) & np.isfinite(z["now"]).all(axis=1)
        solve = R27(r, int(index), z["now"][mask], z["sizes"][mask])
        d, search = sel.optimize(mp, solve)
        ref = gate[name + "-r8-s0"]
        assert (
            d.output["plan_hash"] == info["out_hash"]
            and d.method == info["out_method"]
            and solve.calls == int(info["trigger"])
            and d.parent["plan_hash"] == info["P_plan_hash"]
            and d.parent["F"] == int(ref["F"])
            and d.parent["first_r"] == int(info["first_r"])
            and d.parent["road_ok"] == int(info["road_ok"])
            and d.gap0 == float(info["t0_gap"])
            and d.parent["S"] == float(info["P_S"])
            and d.parent["Q"] == float(info["P_Q"])
        ), name
        loopback(sel, d)
        json.dumps(
            [
                search.results,
                search.pool,
                search.diagnostics,
                solve.result,
                solve.fit_fix,
            ],
            default=json_data,
            allow_nan=False,
        )
        print(
            "PASS",
            name,
            k,
            d.branch,
            d.method,
            d.parent["first_c"],
            d.parent["first_r"],
            max(map(abs, d.offsets)),
            d.output["plan_hash"],
            flush=True,
        )


if __name__ == "__main__":
    run()
