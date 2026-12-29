"""Separate reproduction of failed inputs and controlled static geometry."""

import json
import os
from pathlib import Path

import numpy as np
import shapely as sh
from a_pilot.native import messages
from alpasim_utils.geometry import pose_from_grpc
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ..controlled import fixture, optimize, seed_for
from ..path_cost import Rejected
from .layers import Scene
from .precheck import sha
from .replay import check, prepare_cache, rows, table
from .vector_check import VectorCheck, body_corners, static_gap


def support(dst):
    root = Path(os.environ["BP"]) / "return/tests/technical/run-1798337195626830670"
    f = json.loads((root / "failure.json").read_text())
    job = Path(f["job"])
    (asl,) = job.glob("native/rollouts/*/*/rollout.asl")
    sdk = job / "trace" / f"sdk_{f['t0_us']}.npz"
    frame = job / "live/frame_019.npz"
    for name, p in [("sdk", sdk), ("asl", asl), ("frame", frame)]:
        check(sha(p) == f[name + "_sha"], name)
    check(not (job / "live/choice_019.npz").exists(), "excluded decision")
    mp, size, offset, _ = prepare_cache(Path(os.environ["BASE"]), "B", "S4")
    header = json.loads((job / "live/start.json").read_text())
    size = np.asarray(header["size"])
    offset = np.asarray(header["offset"][:3])
    sends = []
    for e in messages(asl):
        if e.WhichOneof("log_entry") == "actor_poses" and e.actor_poses.timestamp_us == f["t0_us"]:
            (ego,) = [a for a in e.actor_poses.actor_poses if a.actor_id == "EGO"]
            b = pose_from_grpc(ego.actor_pose)
            rig = np.r_[b.vec3, b.quat]
            rig[:3] -= Rotation.from_quat(b.quat).apply(offset)
        if e.WhichOneof("log_entry") == "controller_request":
            sends.append(int(e.controller_request.state.timestamp_us))
    np.testing.assert_allclose(rig, f["asl_rig"], rtol=0, atol=1e-9)
    check(max(sends) == f["last_control_us"] < f["t0_us"], "sent on invalid frame")
    with np.load(frame) as z:
        mask = z["channels"] == 3
        env = Scene(mp, rig, size, offset, z["poses"][mask], z["sizes"][mask])
    with np.load(sdk) as z:
        x, r = z["xyz"], z["rot"]
    frozen = rows(root / "unscored.csv")
    res = []
    for k in range(6):
        c = x[k] + r[k] @ offset
        yaw = np.arctan2(r[k, :, 1, 0], r[k, :, 0, 0])
        body = body_corners(c, yaw, size)
        points = np.repeat(c[:, None, :], 5, axis=1)
        points[:, 1:, :2] = body
        world = Rotation.from_quat(rig[3:]).apply(points.reshape(-1, 3)) + rig[:3]
        dist = mp.tree.query(world)[0].reshape(-1, 5).max(axis=1)
        for i, d in enumerate(dist):
            rec = frozen[64 * k + i]
            check((int(rec["k"]), int(rec["tick"])) == (k, i + 1), "source key")
            try:
                env.query(body[i : i + 1], c[i, 2])
                rm = 0
            except Rejected as ex:
                check(str(ex) == "map support rm6", str(ex))
                rm = 6
            check(
                rm == int(rec["rm"]) == 6 * int(d > 6) and abs(d - float(rec["anchor_m"])) < 1e-6,
                "mask",
            )
            res.append(
                {
                    "k": k,
                    "tick": i + 1,
                    "anchor_m": d,
                    "saved": rec["anchor_m"],
                    "rm": rm,
                    "valid": int(not rm),
                }
            )
    check(sum(x["rm"] == 6 for x in res) == 22, "rm6")
    table(dst / "technical_S4.csv", res)
    print(
        "S4 rm=6", sum(x["rm"] == 6 for x in res), "of 384. Peak", max(x["anchor_m"] for x in res)
    )


def controlled(work, dst):
    records = []
    for row in rows(work / "controlled/controlled.csv"):
        name = row["case"]
        parent, sc = fixture(name)
        result = optimize(parent, sc, seed_for(name, 0, int(row["rep"])))
        vc = VectorCheck(sc.map, sc.rig, Rotation.identity(), sc.dims)
        out = {"case": name, "rep": row["rep"]}
        for key, tr in [("before", result.zero), ("after", result.best)]:
            check(tr.J == float(row[key + "_J"]), "controlled exact replicate")
            p = tr.path
            centers = np.c_[p.rear, np.zeros(len(p.rear))] + Rotation.from_euler(
                "z", p.yaw[:, None]
            ).apply(sc.offset)
            body, rg, _, mixed = vc.evaluate(centers, p.yaw)
            check(mixed == 0, "static test layer mismatch")
            og = np.full(len(body), 10.0)
            for o in sc.objects:
                og = np.minimum(og, static_gap(sh.polygons(body), sh.Polygon(o), sc.dims))
            for kind, gap, layer in zip(("obs", "road"), (og, rg), tr.layers, strict=True):
                err = np.max(np.abs(gap - layer.gap_m))
                check(err < 1.0e-6, "controlled vector mismatch " + str(err))
                hit = gap[1:] <= 0
                prefix = key + "_" + kind + "_"
                out.update(
                    {
                        prefix + k: v
                        for k, v in {
                            "err": err,
                            "min_m": gap[1:].min(),
                            "grid": layer.grid_m[1:].min(),
                            "worst_s": p.s[1:][gap[1:].argmin()],
                            "depth_m": max(0.0, -gap[1:].min()),
                            "touch_m": np.diff(p.s)[hit].sum(),
                            "buffer_m": np.diff(p.s)[gap[1:] <= 0.5].sum(),
                            "miss": int(layer.grid_m[1:].min() > 0.5 and gap[1:].min() <= 0.5),
                        }.items()
                    }
                )
        records.append(out)
    table(dst / "controlled_vector.csv", records)
    miss = sum(r["after_obs_miss"] for r in records if r["case"].startswith("box_"))
    print("controlled cases", len(records), "box misses", miss)
    check(miss == 6, "controlled discrepancy")


def rejected(work, dst):
    inputs = {(r["session"], r["step"]): r for r in rows(work / "input/inputs.csv")}
    rejects = []
    for r in rows(Path(os.environ["P"]) / "full/decisions.csv"):
        if r["status"] == "ok":
            continue
        raw = inputs[r["session"], r["step"]]
        k = int(raw["k"])
        check(
            raw["static_boxes"] == "0" and sha(Path(raw["choice"])) == raw["sha256"],
            "static/choice",
        )
        with np.load(raw["choice"]) as f:
            rig, x, b = f["rig"], f["sdk_xyz"][k], f["sdk_rot"][k]
            grid, box = f["road"][k], f["box_r"][k]
        mp, size, offset, _ = prepare_cache(Path(os.environ["BASE"]), r["group"], r["run"])
        sc = Scene(mp, rig, size, offset, np.empty((0, 7)), np.empty((0, 3)))
        center = x + b @ offset
        yaw = np.arctan2(b[:, 1, 0], b[:, 0, 0])
        body, gap, ix, mixed = VectorCheck(mp, rig, Rotation.from_quat(rig[3:]), size).evaluate(
            center, yaw
        )
        _, road = sc.query(body, center[:, 2])
        np.testing.assert_allclose(road.grid_m, grid, rtol=0, atol=1.0e-7)
        np.testing.assert_allclose(np.maximum(gap, 0), box, rtol=0, atol=1.0e-5)
        check(not mixed, "raw mixed")
        xy = np.vstack(([0.0, 0.0], x[:, :2]))
        t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        keep = [0]
        for i in range(1, len(xy)):
            if t[i] - t[keep[-1]] >= (0.5 if len(keep) == 1 else 0.02):
                keep.append(i)
        if keep[-1] != 64:
            keep[-1] = 64
        sp = CubicSpline(t[keep], xy[keep], bc_type=((1, [1.0, 0.0]), "natural"), axis=0)
        u = np.unique(np.r_[np.linspace(0, t[-1], max(101, int(np.ceil(t[-1] / 0.025)) + 1)), t])
        norm = np.linalg.norm(sp(u, 1), axis=1)
        check(norm.min() <= 0.8 and r["reason"] == "irregular parent tangent", "unexpected failure")
        forward = np.sum(np.diff(xy, axis=0) * np.c_[np.cos(yaw), np.sin(yaw)], axis=1)
        rejects.append(
            {
                "label": r["label"],
                "step": r["step"],
                "sent": k,
                "reason": r["reason"],
                "length": t[-1],
                "min_norm": norm.min(),
                "max_norm": norm.max(),
                "worst": u[norm.argmin()],
                "negative_steps": (forward < 0).sum(),
                "backward_m": -forward[forward < 0].sum(),
                "min_step": forward.min(),
                "grid_err": np.max(abs(road.grid_m - grid)),
                "box_err": np.max(abs(np.maximum(gap, 0) - box)),
                "vector_err": np.max(abs(gap - road.gap_m)),
                "min_gap": gap.min(),
                "min_grid": grid.min(),
            }
        )
        np.savez_compressed(
            dst / f"{r['label']}-{r['step']}-excluded.npz",
            xyz=x,
            rot=b,
            rig=rig,
            center=center,
            body=body,
            edges=mp.edges[ix],
            yaw=yaw,
            grid=grid,
            box=box,
            gap=gap,
            t=t,
            u=u,
            tangent_norm=norm,
            keep=keep,
            forward=forward,
        )
    table(dst / "rejected.csv", rejects)
    print(rejects)


if __name__ == "__main__":
    work = Path(os.environ["Z"])
    dst = work / "regression"
    dst.mkdir(exist_ok=False)
    support(dst)
    rejected(work, dst)
    controlled(work, dst)
