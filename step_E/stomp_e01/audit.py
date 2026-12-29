"""Independent post-hoc analysis. No evaluator or native map enters the planner."""

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from alpasim_utils.artifact import Artifact
from alpasim_utils.geometry import pose_from_grpc, trajectory_from_grpc
from eval.data import RAABB, RenderableTrajectory
from eval.schema import MetricVehicleConfig
from eval.scorers.candidate_trajectory import CandidateWorldScorer
from scipy.spatial.transform import Rotation

from step_C.online_c02.local import config, layout, messages
from step_C.online_c02.navigation import polylines
from step_C.online_c02.validate import parsed

from .precheck import sha
from .replay import SCENES, check, rows, table


def first(a):
    return int(np.argmax(a) + 1) if np.any(a) else 0


def native(sc, vm, box, xyz, q):
    # Only traversed for spatial footprints. The ordinal never enters _offroad.
    path = RenderableTrajectory(np.arange(1, len(xyz) + 1, dtype=np.uint64), xyz, q, box)
    p = np.asarray([v.footprint for v in path.to_extruded_polygons()])
    return sc._offroad(vm, np.c_[xyz, Rotation.from_quat(q).as_euler("ZYX")[:, 0]], p)


def history(work, dst, label, job, box, sc, vm):
    rec, offset = parsed(job)
    frozen = {
        (s["session"], s["step"], s["k"]): s
        for s in rows(Path(os.environ["BP"]) / "return/scores.csv")
        if s["label"] == label
    }
    inputs = [r for r in rows(work / "input/inputs.csv") if r["label"] == label]
    res = []
    masks = []
    for r in inputs:
        s = rec[int(r["t0_us"])]
        est, _ = s["sensed"]
        true = pose_from_grpc(s["ctrl"].state.pose)
        k = int(r["k"])
        tr = (
            trajectory_from_grpc(s["response"].debug_info.sampled_trajectories[k])
            .transform(est.inverse())
            .transform(true)
            .transform(offset, is_relative=True)
        )
        flag = native(sc, vm, box, tr.positions[1:], tr.quaternions[1:])
        saved = frozen[r["session"], r["step"], r["k"]]
        check(
            len(flag) == 64 and r["t0_us"] == saved["t0_us"] and int(saved["issued"]) == 1,
            "sent parent binding",
        )
        with np.load(r["choice"]) as a:
            np.testing.assert_allclose(a["rig"], np.r_[true.vec3, true.quat], rtol=0, atol=1e-8)
            rot = Rotation.from_quat(true.quat)
            center = rot.apply(a["sdk_xyz"][k] + a["sdk_rot"][k] @ offset.vec3) + true.vec3
            q = rot * Rotation.from_matrix(a["sdk_rot"][k])
        res.append(
            {
                "label": label,
                "session": r["session"],
                "step": r["step"],
                "k": k,
                "t0_us": r["t0_us"],
                "stored": saved["native_offroad"],
                "observed": first(flag),
                "native_collision": saved["native_collision"],
                "off_count": int(flag.sum()),
                "max_xyz_m": np.linalg.norm(center - tr.positions[1:], axis=1).max(),
                "max_rot_rad": (q.inv() * Rotation.from_quat(tr.quaternions[1:])).magnitude().max(),
            }
        )
        masks.append(flag)
    table(dst / (label + ".csv"), res)
    np.savez_compressed(dst / (label + ".npz"), native=np.stack(masks))
    check(all(d["observed"] == int(d["stored"]) for d in res), label + " historical first mismatch")
    check(len(res) == SCENES[label[2:]], "coverage")
    print(label, len(res), "original native hits", sum(d["observed"] > 0 for d in res), flush=True)


def scene(args):
    run, mode, work, dst = args
    sessions = [s for s in rows(work / "input/sessions.csv") if s["label"][2:] == run]
    check(len(sessions) == 2, "bind two runs")
    asset = Path(os.environ["U"]) / sessions[0]["asset"]
    check({s["asset_sha"] for s in sessions} == {sha(asset)}, "asset")
    vm = Artifact(str(asset)).map
    edge, split = polylines([e.polyline for e in vm.road_edges])
    with np.load(Path(os.environ["F"]) / "cache" / (run + ".npz")) as z:
        np.testing.assert_array_equal(z["edge"], edge)
        np.testing.assert_array_equal(z["split"], split)
        np.testing.assert_array_equal(z["lane"], polylines([l.center for l in vm.lanes])[0])
        from .layers import Map

        mp = Map(edge, split, z["lane"], z["extent"])
    for session in sessions:
        label = session["label"]
        job = Path(session["job"])
        raw = layout(job / "native")
        meta = next(messages(raw["asl"])).rollout_metadata
        cfg = MetricVehicleConfig(**config(raw["config"])["vehicle"])
        (ego,) = [a for a in meta.actor_definitions.actor_aabb if a.actor_id == "EGO"]
        box = RAABB.from_grpc(ego.aabb, cfg)
        sc = CandidateWorldScorer.__new__(CandidateWorldScorer)
        sc._lane_unions = {}
        sc._lane_polygons = {}
        if mode == "history":
            history(work, dst, label, job, box, sc, vm)
        else:
            spatial(mode, work, dst, label, box, sc, vm, mp)


def run():
    mode = sys.argv[1]
    check(mode in ("history", "full", "sensitivity", "refine"), "mode")
    start = time.perf_counter()
    work = Path(os.environ["Z"])
    dst = work / ("audit_" + mode)
    dst.mkdir(exist_ok=False)
    if mode != "history":
        check((work / "audit_history/PASS").exists(), "first reproduce historical native masks")
        (dst / "paths").mkdir()
    with ProcessPoolExecutor(max_workers=5) as ex:
        list(
            ex.map(
                scene,
                [
                    (k, mode, work, dst)
                    for k in (["S5"] if mode in ("sensitivity", "refine") else SCENES)
                ],
            )
        )
    print(mode, "PASS", round(time.perf_counter() - start, 3), "s")
    (dst / "PASS").touch(exist_ok=False)


def measures(pre, data, arr):
    # Index zero is the anchor for the equally spaced grids, absent for paired 64.
    s, gap, grid, off = arr
    ds = np.diff(np.r_[0.0, s])
    m = int(np.argmin(gap))
    data.update(
        {
            pre + "_" + k: v
            for k, v in {
                "n": len(s),
                "max_ds": ds.max(),
                "min_m": gap[m],
                "worst_s": s[m],
                "depth_m": max(0.0, -gap[m]),
                "grid_min": grid.min(),
                "native_first": first(off),
            }.items()
        }
    )
    for k, v in [
        ("native", off),
        ("touch", gap <= 0),
        ("vector", gap <= 0.5),
        ("raw", grid <= 0),
        ("halo", grid <= 0.5),
    ]:
        key = pre + "_" + k
        data[key] = int(v.any())
        data[key + "_m"] = ds[v].sum()
        data[key + "_first_s"] = s[v.argmax()] if v.any() else ""
    data[pre + "_miss"] = int(grid.min() > 0.5 and gap.min() <= 0.5)


def window(z, mp, box, sc, vm, hist, more, spacing):
    from ..path_cost import Rejected
    from .layers import Scene
    from .vector_check import VectorCheck

    rig, dims, offset = z["rig"], z["dims"], z["offset"]
    u, at = z["u"], z["at"]
    uniq, ind = np.unique(at, return_index=True)
    height = np.r_[0.0, z["xyz"][:, 2]][ind]
    check(len(z["static"]) == 0, "independent real-batch audit requires empty static channel")
    env = Scene(mp, rig, dims, offset, z["static"], z["sizes"], parent_u=uniq, rear_z=height)
    rot = Rotation.from_quat(rig[3:])
    vector = VectorCheck(mp, rig, rot, dims)
    data = {}
    arr = {}
    fragments = []
    if not more:
        c = z["xyz"] + z["rot"] @ offset
        yaw = np.arctan2(z["rot"][:, 1, 0], z["rot"][:, 0, 0])
        body, gap, ids, mixed = vector.evaluate(c, yaw)
        check(mixed == 0, "raw height layer")
        data["raw_gap_err"] = np.max(np.abs(gap - z["source64_gap"]))
        data["raw_box_err"] = np.max(np.abs(np.maximum(gap, 0) - z["source64_box"]))
        check(data["raw_gap_err"] < 1.0e-7 and data["raw_box_err"] <= 1.0e-5, "raw rail difference")
        arr.update(
            raw64_body=body,
            raw64_gap=gap,
            raw64_native=hist,
            raw64_s=at[1:],
            raw64_center=c,
            raw64_yaw=yaw,
            raw64_grid=z["source64_grid"],
        )
        measures("raw64", data, (at[1:], gap, z["source64_grid"], hist))
        fragments.append(ids)
        data["merged"] = int(z["merged"])
        data["start_yaw"] = z["parent_yaw"][0]
        data["start_optimized_yaw"] = z["heading"][0]
        data["start_xy"] = np.linalg.norm(z["reference"][0])
        data["zero_end_err"] = np.linalg.norm(z["reference"][-1] - z["xyz"][-1, :2])
        data["zero_arc_err"] = np.max(abs(z["zero_s"] - u))
    data["end_shift_m"] = np.linalg.norm(z["reference"][-1] - z["rear"][-1])
    data["end_err_m"] = np.linalg.norm(z["xyz"][-1, :2] - z["rear"][-1])
    data["end_yaw_shift"] = abs(z["heading"][-1] - z["parent_yaw"][-1])
    data["end_yaw_err"] = abs(
        np.angle(
            np.exp(1j * (z["heading"][-1] - np.arctan2(z["rot"][-1, 1, 0], z["rot"][-1, 0, 0])))
        )
    )
    for stage in ["best"] if more else ["zero", "best"]:
        zero = stage == "zero"
        rear, yaw, s, k = (
            (z["reference"], z["parent_yaw"], z["zero_s"], z["parent_kappa"])
            if zero
            else (z["rear"], z["heading"], z["s"], z["kappa"])
        )
        data[stage + "_dk_max"] = np.max(abs(np.diff(k) / np.diff(s)))
        data[stage + "_dk_rms"] = np.mean((np.diff(k) / np.diff(s)) ** 2) ** 0.5
        data[stage + "_suspect"] = int(z[stage + "_suspect"].any())
        # Subdivide each emitted segment and keep the knots exactly.
        sub = np.maximum(5, np.ceil(np.diff(s) / spacing - 1.0e-10).astype(int))
        knots = np.r_[0, sub.cumsum()]
        dense = np.interp(np.arange(1 + knots[-1]), knots, u)
        t = np.r_[dense, at[1:]]
        xyh = np.column_stack([np.interp(t, u, x) for x in (*rear.T, np.unwrap(yaw))])
        angle = xyh[:, 2]
        r = Rotation.from_euler("z", angle[:, None])
        c = np.c_[xyh[:, :2], np.interp(t, uniq, height)] + r.apply(offset)
        ss = np.interp(t, u, s)
        body, gap, ids, mixed = vector.evaluate(c, angle)
        fragments.append(ids)
        off = native(sc, vm, box, rot.apply(c) + rig[:3], (rot * r).as_quat())
        data[stage + "_gap_err"] = np.max(abs(gap[knots] - z[stage + "_road_gap_m"]))
        data[stage + "_mixed"] = mixed
        check(data[stage + "_gap_err"] < 1.0e-7, "knot vector mismatch")
        for suffix, idx in [
            ("eq", knots),
            ("dense", slice(0, len(dense))),
            ("64", slice(-64, None)),
        ]:
            key = stage + suffix
            if suffix == "eq":
                grid = z[stage + "_road_grid_m"]
                suspect = z[stage + "_suspect"]
                check(
                    np.all(z[stage + "_road_valid"]) and np.all(z[stage + "_obstacle_valid"]),
                    "invalid knots",
                )
            else:
                try:
                    _, road = env.query(body[idx], c[idx, 2])
                except Rejected as exc:
                    data[key + "_invalid"] = str(exc)
                    continue
                grid = road.grid_m
                suspect = road.suspect_outside
                err = np.max(np.abs(road.gap_m - gap[idx]))
                data[key + "_gap_err"] = err
                check(err < 1e-7, "second geometry mismatch")
                if suffix == "dense":
                    np.testing.assert_allclose(
                        grid[knots], z[stage + "_road_grid_m"], rtol=0, atol=1e-10
                    )
            data[key + "_suspect_path"] = int(suspect.any())
            arr.update(
                {
                    key + "_" + n: a[idx]
                    for n, a in {
                        "u": t,
                        "s": ss,
                        "body": body,
                        "center": c,
                        "yaw": angle,
                        "gap": gap,
                        "native": off,
                        "rear": xyh[:, :2],
                    }.items()
                }
            )
            arr[key + "_grid"] = grid
            arr[key + "_suspect"] = suspect
            keep = slice(None) if suffix == "64" else slice(1, None)
            measures(key, data, [a[keep] for a in (ss[idx], gap[idx], grid, off[idx])])
            if suffix != "64":
                data[key + "_anchor_native"] = int(off[0])
                data[key + "_anchor_touch"] = int(gap[0] <= 0)
    ix = np.unique(np.concatenate(fragments))
    arr.update(local_edges=vector.xy[ix], world_edges=mp.edges[ix], edge_ids=ix)
    return data, arr


def spatial(mode, work, dst, label, box, sc, vm, mp):
    root = Path(os.environ["P"]) / ("full" if mode == "refine" else mode)
    masks = np.load(work / "audit_history" / (label + ".npz"))["native"]
    source = [r for r in rows(root / "decisions.csv") if r["label"] == label]
    result = []
    for row in source:
        if row["status"] != "ok":
            continue
        focus = (
            {18, 21, 42, 43, 44, 45, 53}
            if label[0] == "C"
            else {19, 22, 30, 31, 36, 37, 38, 39, *range(41, 53)}
        )
        if mode == "refine" and int(row["step"]) not in focus:
            continue
        name = row["artifact"]
        with np.load(root / "paths" / name, allow_pickle=False) as f:
            z = dict(f)
        data, arrays = window(
            z,
            mp,
            box,
            sc,
            vm,
            masks[int(row["step"])],
            mode == "sensitivity",
            0.005 if mode == "refine" else 0.05,
        )
        with (dst / "paths" / name).open("xb") as f:
            np.savez_compressed(f, **arrays)
        result.append(
            {k: row[k] for k in ("label", "session", "step", "replicate", "artifact")} | data
        )
        if len(result) % 100 == 0:
            print(label, "spatial", len(result), flush=True)
    table(dst / (label + ".csv"), result)
    print(label, len(result), "spatial audited", flush=True)


if __name__ == "__main__":
    run()
