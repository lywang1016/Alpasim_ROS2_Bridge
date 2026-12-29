"""Separate read-only evaluator, launched only on sealed paths. No selection here."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely as sh
from alpasim_utils.artifact import Artifact
from eval.data import RAABB, RenderableTrajectory
from eval.schema import MetricVehicleConfig
from eval.scorers.candidate_trajectory import CandidateWorldScorer
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline
from scipy.spatial.transform import Rotation

from step_C.online_c02.local import config, layout, messages
from step_C.online_c02.navigation import polylines

from ..stomp_e01.layers import Scene, library
from ..stomp_e01.replay import check, prepare_cache, rows, table, verify
from ..stomp_e01.vector_check import VectorCheck
from .prepare import rebuild, sha

ROOT = Path(os.environ["Z"])
OLD = Path(os.environ["OLD"])
MAPS = {}
VEH = {}
STATES = {}
INPUTS = {}
HISTORY = {}


def preload(labels):
    for row in rows(ROOT / "roster.csv"):
        INPUTS[row["name"]] = row
    for r in rows(ROOT / "input/sessions.csv"):
        label = r["label"]
        if label not in labels:
            continue
        run = label[2:]
        if run not in MAPS:
            f = Path(os.environ["U"]) / r["asset"]
            check(sha(f) == r["asset_sha"], "USDZ")
            vm = Artifact(str(f)).map
            mp = prepare_cache(Path(os.environ["BASE"]), "B", run)[0]
            edge, split = polylines([a.polyline for a in vm.road_edges])
            with np.load(Path(os.environ["F"]) / "cache" / (run + ".npz")) as z:
                np.testing.assert_array_equal(z["edge"], edge)
                np.testing.assert_array_equal(z["split"], split)
            sc = CandidateWorldScorer.__new__(CandidateWorldScorer)
            sc._lane_polygons = {}
            sc._lane_unions = {}
            MAPS[run] = mp, vm, sc, sh.STRtree(sh.linestrings(mp.edges[:, :, :2]))
        job = Path(r["job"])
        raw = layout(job / "native")
        m = next(messages(raw["asl"])).rollout_metadata
        cfg = MetricVehicleConfig(**config(raw["config"])["vehicle"])
        (ego,) = [a for a in m.actor_definitions.actor_aabb if a.actor_id == "EGO"]
        VEH[label] = RAABB.from_grpc(ego.aabb, cfg)
        with np.load(ROOT / "audit_history" / (label + ".npz")) as a:
            HISTORY[label] = a["native"]
        STATES[label] = {
            x["timestamp_us"]: (float(x["vx"]), float(x["front_steering_angle"]))
            for x in rows(next(job.glob("native/controller/alpasim_controller_*.csv")))
        }
    library()


def knots(L, near):
    if isinstance(near, (float, int)) and L > near * 9:
        interior = [near, near * 2, near * 3]
    elif isinstance(near, (tuple, list)):
        interior = list(near)
    else:
        interior = []
    last = interior[-1] if interior else 0.0
    t = (
        [0.0] * 4
        + interior
        + [
            last + (L - last) * i / (9 - len(interior))
            for i in range(1, 9 - len(interior))
        ]
        + [L] * 4
    )
    return np.array(t)


class Shape:
    def __init__(self, z, fit, c, near, raw):
        self.z = z
        self.p, self.base, self.arc, self.t = fit
        self.raw = raw
        self.rig = Rotation.from_quat(z["rig"][3:])
        self.station, self.ix = np.unique(self.p.at, return_index=True)
        self.heights = np.r_[0.0, z["xyz"][:, 2]][self.ix]
        self.L = self.p.u[-1]
        self.ctrl = np.asarray(c)
        self.knots = knots(self.L, near)
        self.b = BSpline(self.knots, np.r_[0.0, 0.0, 0.0, c, c[-1]], 3)
        self.rawxy = np.vstack(([0.0, 0.0], z["xyz"][:, :2]))
        self.rawang = np.unwrap(
            np.r_[0.0, np.arctan2(z["rot"][:, 1, 0], z["rot"][:, 0, 0])]
        )
        self.rawrot = Rotation.from_matrix(
            np.concatenate([np.eye(3)[None], z["rot"]])
        ).as_rotvec()
        self.turns = np.interp(self.base.x, self.t, self.arc)

    def evaluate(self, u):
        if self.raw:
            rear = np.stack([np.interp(u, self.p.at, v) for v in self.rawxy.T], axis=1)
            heading = np.interp(u, self.p.at, self.rawang)
            rot = Rotation.from_rotvec(
                np.stack([np.interp(u, self.p.at, v) for v in self.rawrot.T], axis=1)
            )
            grad = np.diff(self.rawang) / np.maximum(np.diff(self.p.at), 1.0e-7)
            k = grad[np.clip(np.searchsorted(self.p.at, u) - 1, 0, 63)]
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rear, axis=0), axis=1))]
        else:
            t = np.interp(u, self.arc, self.t)
            v, a, j = [self.base(t, i) for i in (1, 2, 3)]
            mag = np.linalg.norm(v, axis=1)
            angle = np.unwrap(np.angle(v[:, 0] + 1j * v[:, 1]))
            k0 = (v[:, 0] * a[:, 1] - a[:, 0] * v[:, 1]) / mag**3
            kd = (v[:, 0] * j[:, 1] - v[:, 1] * j[:, 0]) / mag**4 - 3 * k0 * np.sum(
                v * a, axis=1
            ) / mag**3
            d = self.b(u)
            dp = self.b.derivative()(u)
            dd = self.b.derivative(2)(u)
            rear = (
                self.base(t)
                + np.stack([-v[:, 1], v[:, 0]], axis=1) * (d / mag)[:, None]
            )
            tan = 1 - k0 * d
            heading = angle + np.arctan2(dp, tan)
            jac = np.hypot(tan, dp)
            k = (k0 + (tan * dd + dp * (kd * d + k0 * dp)) / jac**2) / jac
            s = cumulative_trapezoid(jac, u, initial=0.0)
            rot = Rotation.from_euler("z", heading[:, None])
        ctr = np.c_[rear, np.interp(u, self.station, self.heights)] + rot.apply(
            self.z["offset"]
        )
        world = self.rig.apply(ctr) + self.z["rig"][:3]
        q = (self.rig * rot).as_quat()
        return dict(u=u, s=s, rear=rear, yaw=heading, k=k, center=ctr, world=world, q=q)

    def points(self, spacing):
        k = np.r_[self.turns, self.knots]
        u = np.unique(
            np.r_[
                self.p.u,
                self.p.at,
                k,
                np.clip(k - 1.0e-7, 0, self.L),
                np.clip(k + 1.0e-7, 0, self.L),
                np.linspace(0, self.L, int(np.ceil(self.L / (0.94 * spacing))) + 1),
            ]
        )
        for _ in range(4):
            geom = self.evaluate(u)
            ids = np.flatnonzero(np.diff(geom["s"]) > spacing + 1.0e-10)
            if not len(ids):
                return geom
            u = np.unique(np.r_[u, (u[ids] + u[ids + 1]) / 2])
        raise ValueError("arc spacing")


def episodes(mask, s, prefix):
    first = np.flatnonzero(mask)
    gaps = np.diff(np.r_[False, mask, False].astype(int))
    starts = np.flatnonzero(gaps == 1)
    ends = np.flatnonzero(gaps == -1)
    recovery = ends[0] if len(ends) else 0
    seg = np.diff(s, prepend=0.0)
    return {
        prefix + k: v
        for k, v in dict(
            anchor=int(mask[0]),
            hit=int(mask[1:].any()),
            again=int(len(starts) > 1),
            count=len(starts),
            first=float(s[first[0]]) if len(first) else "",
            first_positive=float(s[first[1 if mask[0] else 0]])
            if mask[1:].any()
            else "",
            return_s=float(s[recovery]) if len(first) and recovery < len(s) else "",
            length=float(seg[mask].sum()),
            prefix_length=float(seg[:recovery][mask[:recovery]].sum()),
            intervals=json.dumps(
                [
                    [float(s[i]), float(s[j - 1])]
                    for i, j in zip(starts, ends, strict=True)
                ]
            ),
        ).items()
    }


def at_native(vm, sc, box, geom):
    xyz, q = geom["world"], geom["q"]
    body = RenderableTrajectory(np.arange(1, len(q) + 1, dtype=np.uint64), xyz, q, box)
    radius = box.corner_radius_m
    polygons = sh.polygons(body.corners)
    rounded = sh.buffer(
        sh.buffer(polygons, -radius, quad_segs=16), radius, quad_segs=16
    )
    if len(q):
        ii = np.unique([0, len(q) // 2, len(q) - 1])
        exact = RenderableTrajectory(
            np.arange(1, len(ii) + 1, dtype=np.uint64), xyz[ii], q[ii], box
        )
        check(
            sh.equals_exact(rounded[ii], exact.to_polygons(), tolerance=1.0e-10).all(),
            "native corners",
        )
    mask = sc._offroad(
        vm, np.c_[xyz, Rotation.from_quat(q).as_euler("ZYX")[:, 0]], rounded
    )
    return mask, rounded


def steering(g, v0, delta0):
    s, k = g["s"], g["k"]
    near = s <= 3.0
    target = np.arctan(2.85 * k)
    idx = np.flatnonzero(np.diff(s) > 1.0e-5)
    rate = np.abs(np.diff(target)[idx] / np.diff(s)[idx])
    v = max(v0, 0.0)
    must = (s >= 0.20) & (s <= v * v / 18)
    t = (v - np.sqrt(np.maximum(0, v * v - 18 * s[must]))) / 9.0
    remain = np.exp(-t / 0.1)
    err = np.abs(target[must] - delta0 * remain) - (1 - remain) * np.arctan(2.85 * 0.35)
    return dict(
        kmax_direct=float(abs(k).max()),
        near_k=float(abs(k[near]).max()),
        near_steer=float(abs(target[near]).max()),
        near_shift=float(abs(target[near] - delta0).max()),
        initial_k=float(k[0]),
        initial_steer=float(target[0]),
        state_steer=delta0,
        v0=v0,
        near_steer_rate=float(rate[s[idx] < 3].max(initial=0)),
        near_dk=float(
            abs(np.diff(k)[idx] / np.diff(s)[idx])[s[idx] < 3].max(initial=0)
        ),
        response_samples=int(len(t)),
        response_excess=float(err.max(initial=0)),
        response_flag=int(np.any(err > 1.0e-7)),
    )


def data_for(task):
    folder, row, dest = task
    key = row["name"]
    rec = INPUTS[key]
    label = rec["label"]
    zfile = ROOT / "snapshots" / (key + ".npz")
    verify(zfile, rec["source"])
    with np.load(zfile) as a:
        z = dict(a)
    fit, _ = rebuild(z["xyz"], z["rot"])
    typ = row["variant"]
    raw = typ == "original" or row.get("output_kind") == "original"
    near = None
    c = np.zeros(8)
    if typ == "e01":
        f = (
            OLD
            / ("full" if int(row["replicate"]) == 0 else "sensitivity")
            / "paths"
            / (key + "-r" + str(row["replicate"]) + ".npz")
        )
        with np.load(f) as a:
            c = a["controls"]
    elif typ not in ("original", "zero") and not raw:
        import ast

        c = np.array(ast.literal_eval(row["c"]))
        near = ast.literal_eval(row["near"]) if row["near"] else None
    shape = Shape(z, fit, c, near, raw)
    mp, vm, sc, tree = MAPS[label[2:]]
    env = Scene(
        mp,
        z["rig"],
        z["dims"],
        z["offset"],
        z["actors"],
        z["sizes"],
        parent_u=shape.station,
        rear_z=shape.heights,
    )
    vector = VectorCheck(mp, z["rig"], shape.rig, z["dims"])
    return rec, z, shape, env, vector, vm, sc, tree


def screen(task):
    folder, row, dest = task
    rec, z, shape, env, vector, vm, sc, tree = data_for(task)
    label = rec["label"]
    key = row["artifact"]
    p = shape.p
    base = shape.points(0.05)
    body, gap, edges, mixed = vector.evaluate(base["center"], base["yaw"])
    fine = gap.min() <= 0.55
    g = base
    if fine:
        hi = shape.points(0.005)
        g = shape.evaluate(np.unique(np.r_[base["u"], hi["u"]]))
        body, gap, edges, mixed = vector.evaluate(g["center"], g["yaw"])
    native, polys = at_native(vm, sc, VEH[label], g)
    u, s = g["u"], g["s"]
    ns = np.searchsorted(u, p.u)
    at = np.searchsorted(u, p.at[1:])
    co = np.searchsorted(u, base["u"])
    obs, road = env.query(body, g["center"][:, 2])
    error = np.max(abs(gap - road.gap_m))
    check(
        error < 1e-7 and not mixed and obs.valid.all() and road.valid.all(),
        "layer review",
    )
    if folder is not None:
        path = folder / "paths" / (key + ".npz")
        verify(path, row["path_sha"])
        with np.load(path) as a:
            np.testing.assert_allclose(a["rear"], g["rear"][ns], atol=1e-8, rtol=0)
            np.testing.assert_allclose(a["yaw"], g["yaw"][ns], atol=1e-8, rtol=0)
            np.testing.assert_allclose(a["gap"], gap[ns], atol=1e-7, rtol=0)
    geom = dict(
        **g,
        gap=gap,
        grid=road.grid_m,
        native=native,
        body=gap <= 0,
        idx64=at,
        nodes=ns,
        coarse=co,
        valid=road.valid & obs.valid,
        suspect=road.suspect_outside,
    )
    out = dict(
        artifact=key,
        name=rec["name"],
        variant=row["variant"],
        replicate=row["replicate"],
        n=len(s),
        max_ds=float(np.max(np.diff(s))),
        fine=int(fine),
        max_gap_error=error,
        mixed=mixed,
        suspect=int(road.suspect_outside.any()),
        static_hit=int(obs.gap_m.min() <= 0),
        gap_min=float(gap.min()),
        future_min=float(gap[1:].min()),
        worst_s=float(s[gap.argmin()]),
        depth=float(max(0.0, -gap.min())),
        arc=float(s[-1]),
        initial_gap=float(gap[0]),
        end_err=float(np.linalg.norm(g["rear"][-1] - z["xyz"][-1, :2])),
        **steering(g, *STATES[label][rec["t0_us"]]),
    )
    for nm, flag in [
        ("body", gap <= 0),
        ("native", native),
        ("margin", road.grid_m <= 0.5),
        ("vector", gap <= 0.5),
    ]:
        out.update(episodes(flag, s, nm + "_"))
        for suffix, ii in [("64", at), ("eq", ns[1:]), ("05", co[1:])]:
            out[nm + "_" + suffix] = int(flag[ii].any())
        if nm == "native" and row["variant"] == "original":
            out["sdk_mask_diff"] = int(
                np.sum(HISTORY[label][int(rec["step"])] != flag[at])
            )
    out["critical"] = int(native.any() or gap.min() < 0.1)
    if out["critical"]:
        _, dist = tree.query_nearest(polys, return_distance=True, all_matches=False)
        geom["rounded_gap"] = dist
        out["native_min_rail"] = float(dist.min())
    np.savez_compressed(dest / "paths" / (key + ".npz"), **geom)
    return out


def tasks(mode, dest):
    if mode in ("refs", "oldextra"):
        for r in INPUTS.values():
            s5 = r["label"].endswith("S5")
            if mode == "refs":
                variants = [("original", 0), ("zero", 0)] + (
                    [("e01", 0)] if not r["fit_fix"] else []
                )
            else:
                variants = [("e01", i) for i in range(1, 5)] if s5 else []
            for variant, i in variants:
                yield (
                    None,
                    dict(
                        variant=variant,
                        name=r["name"],
                        replicate=i,
                        artifact=r["name"] + "-" + variant + "-s" + str(i),
                    ),
                    dest,
                )
    else:
        folder = ROOT / mode
        verify(folder / "runs.csv", (folder / "SEALED").read_text())
        for r in rows(folder / "runs.csv"):
            yield folder, r, dest


def main(mode, dest, workers):
    dest.mkdir()
    (dest / "paths").mkdir()
    start = time.perf_counter()
    check((ROOT / "audit_history/PASS").exists(), "historical native gate")
    library()
    labels = (
        {r["label"] for r in rows(ROOT / "roster.csv")}
        if mode in ("refs", "smoke", "main")
        else {"C-S5", "B-S5"}
    )
    preload(labels)
    jobs = list(tasks(mode, dest))
    print("checking", len(jobs), flush=True)
    results = []
    with (
        ProcessPoolExecutor(max_workers=workers) as pool,
        (dest / "review.jsonl").open("x") as f,
    ):
        for r in pool.map(screen, jobs):
            results.append(r)
            f.write(json.dumps(r, allow_nan=False) + "\n")
            f.flush()
            if len(results) % 100 == 0:
                print(len(results), round(time.perf_counter() - start, 1), flush=True)
    table(dest / "review.csv", results)
    (dest / "SEALED").write_text(sha(dest / "review.csv"))
    print("reviewed", len(results), round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]))
