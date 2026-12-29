"""Frozen path parametrization and arbitrary-count queries of the C01 grid."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from common import xy_corners
from scipy.spatial.transform import Rotation

from step_E.path_cost.spatial import deform
from step_E.stomp_e01.layers import Map, Scene, close, f64
from step_E.stomp_r2.curve import actual, stations
from step_E.stomp_r2.seed_v2 import geometry_seed
from step_E.path_cost import Rejected


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(p):
    with np.load(p, allow_pickle=False) as a:
        return dict(a)


@lru_cache(5)
def map_for(path):
    z = read(path)
    return Map(z["edge"], z["split"], z["lane"], z["extent"]), z["dims"], z["offset"]


def matrices(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    r = np.zeros(yaw.shape + (3, 3))
    r[..., 0, 0] = r[..., 1, 1] = c
    r[..., 0, 1] = -s
    r[..., 1, 0] = s
    r[..., 2, 2] = 1.0
    return r


def angles(rot):
    return np.arctan2(rot[..., 1, 0], rot[..., 0, 0])


class Axis:
    def __init__(self, feed, c, near, archive=None):
        idx = int(feed["sent"])
        xyz = feed["xyz"][idx]
        self.fit, self.fix, xyz, _ = geometry_seed(
            xyz, feed["rot"][idx], feed.get("repair_seed", False)
        )
        p = self.fit[0]
        self.c = np.asarray(c, dtype=float)
        self.near = near
        self.st, self.ix = np.unique(p.at, return_index=True)
        self.heights = np.r_[0.0, xyz[:, 2]][self.ix]
        self.metrics = {}
        if archive is not None:
            old = deform(p.u, p.xy, p.heading, p.curvature, self.c, near=near)
            exact = actual(self.fit, self.c, near, p.u)
            for key, arr in dict(
                s=old.s,
                u=p.u,
                at=p.at,
                rear=old.rear,
                yaw=old.yaw,
                kappa=old.kappa,
                offset=old.offset,
            ).items():
                err = float(np.max(abs(archive[key] - arr)))
                require(err <= 1e-7, "archive " + key)
                self.metrics["arch_" + key] = err
            self.metrics["kappa_discrete_delta"] = float(
                abs(exact.kappa - old.kappa).max()
            )
        curved = np.max(abs(p.curvature)) > 0.05 or max(abs(self.c)) > 0.12
        h = 0.005 if curved else 0.025
        coarse = actual(self.fit, self.c, near, stations(self.fit, near, h))
        fine = actual(self.fit, self.c, near, stations(self.fit, near, h / 2))
        keep = np.r_[np.diff(fine.s) > 1e-12, True]
        self.u, self.s = fine.u[keep], fine.s[keep]
        self.u[0] = 0.0
        self.s[0] = 0.0
        self.yaw, self.k = fine.yaw[keep], fine.kappa[keep]
        self.offset = fine.offset[keep]
        self.L = self.s[-1]
        self.at = p.at
        self.ref = np.interp(p.at, self.u, self.s)
        self.metrics.update(
            length=self.L,
            step=h / 2,
            removed=int((~keep).sum()),
            length_delta=abs(self.L - coarse.s[-1]),
            half_delta=float(abs(np.interp(coarse.u, self.u, self.s) - coarse.s).max()),
            inverse_error=float(abs(np.interp(self.ref, self.s, self.u) - p.at).max()),
            end_error=abs(self.u[-1] - p.u[-1]),
            max_k=float(max(abs(self.k))),
            max_offset=float(max(abs(self.offset))),
        )
        self.metrics["seed_fix"] = self.fix
        if not (np.all(np.diff(self.s) > 0)
                and self.metrics["inverse_error"] < 1e-7
                and self.metrics["max_k"] <= 0.35000001):
            raise Rejected("invalid geometry before S-T search")

    def pose(self, s, at=None):
        s = np.asarray(s)
        require(s.min() >= -1e-9 and s.max() <= self.L + 1e-9, "path range")
        u = np.interp(s, self.s, self.u) if at is None else np.asarray(at)
        x, i = np.unique(u.ravel(), return_inverse=True)
        a = actual(self.fit, self.c, self.near, x)
        xyz = np.c_[a.rear, np.interp(x, self.st, self.heights)][i].reshape(
            s.shape + (3,)
        )
        return xyz, matrices(a.yaw[i].reshape(s.shape)), a.kappa[i].reshape(s.shape), u

    def pose_at(self, u):
        return self.pose(np.interp(u, self.u, self.s), u)


@lru_cache(1)
def kernel():
    lib = ct.CDLL(str(Path(os.environ["T"]) / "e02.so"))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.dynamic.argtypes = [ct.c_int, ptr, ptr, ct.c_double, ct.c_int, ptr, ptr, ptr]
    lib.dynamic.restype = None
    return lib


class World:
    def __init__(self, f, mp, dims, off):
        self.sc = Scene(mp, f["rig"], dims, off, np.empty((0, 7)), np.empty((0, 3)))
        self.dims = dims
        self.off = off
        require(
            np.array_equal(f["times"], int(f["t0"]) + np.arange(1, 65) * 100000),
            "times",
        )
        require(
            len(f["actors"]) == 64 and len(set(f["keys"])) == len(f["keys"]), "actors"
        )
        t, j = np.nonzero(np.isfinite(f["actors"][:, :, 0]))
        a = f["actors"][t, j]
        loc = (a[:, :3] - self.sc.rig[:3]) @ self.sc.rot
        rot = (
            self.sc.rot.T @ Rotation.from_quat(a[:, 3:]).as_matrix()
            if len(a)
            else np.empty((0, 3, 3))
        )
        self.objects = close(xy_corners(loc, angles(rot), f["sizes"][j]))
        self.meta = f64(np.c_[t, j, a[:, 2], f["sizes"][j, 2]])

    def body(self, x, r):
        center = (x + r @ self.off).reshape(-1, 3)
        rect = xy_corners(center, angles(r).ravel(), self.dims)
        return center, rect

    def roads(self, x, r):
        c, b = self.body(x, r)
        return self.road_boxes(c, b)

    def road_boxes(self, c, b):
        sc = self.sc
        world = f64(c @ sc.rot.T + sc.rig[:3])
        corners = (
            np.dstack((b, np.broadcast_to(c[:, None, 2:3], b.shape[:2] + (1,))))
            @ sc.rot.T
            + sc.rig[:3]
        )
        dist, ix = sc.map.tree.query(np.concatenate([world[:, None], corners], axis=1))
        good = (
            (dist <= 6) & (abs(sc.map.anchors[ix, 2] - world[:, None, 2]) <= 3)
        ).all(1)
        e = sc.map.extent
        interior = (
            (corners[:, :, :2] >= e[:2] + 2.25) & (corners[:, :, :2] < e[3:5] - 2.25)
        ).all((1, 2))
        out = np.empty((len(b), 7))
        sc.lib.spatial_layers(
            len(b),
            close(b),
            world,
            self.dims[2],
            len(sc.lines),
            sc.lines,
            sc.meta,
            0,
            sc.objects,
            sc.heights,
            out,
        )
        rm = np.where(~good, 6, np.where(~interior, 5, 0))
        rm = np.where(out[:, 5] > 0, out[:, 5], rm)
        rm[~(((b >= [-77.75, -77.75]) & (b < [237.75, 77.75])).all((1, 2)))] = 3
        return out[:, 2], out[:, 3], rm, dist.max(1)

    def dynamic(self, centers, b, ticks):
        world_z = centers @ self.sc.rot[2] + self.sc.rig[2]
        query = f64(np.c_[ticks, world_z])
        out = np.empty((len(b), 5))
        kernel().dynamic(
            len(b),
            close(b),
            query,
            self.dims[2],
            len(self.meta),
            self.objects,
            self.meta,
            out,
        )
        out[~((b >= [-69.75, -69.75]) & (b < [229.75, 69.75])).all((1, 2)), 4] = 3
        return out

    def query(self, x, r):
        require(x.shape[1:] == (64, 3), "horizon")
        c, b = self.body(x, r)
        raw, gap, rm, support = self.road_boxes(c, b)
        obs = self.dynamic(c, b, np.tile(np.arange(64), len(x)))
        return {
            k: a.reshape(-1, 64)
            for k, a in dict(
                obs=obs[:, 0],
                road=raw,
                box_o=obs[:, 1],
                box_r=gap,
                om=obs[:, 4],
                rm=rm,
                who=obs[:, 2],
                who_box=obs[:, 3],
                support=support,
            ).items()
        }


def original(z):
    x = z["xyz"][int(z["sent"])]
    r = z["rot"][int(z["sent"])]
    return x, r


def connect(x, r, step):
    pts = np.vstack([np.zeros(3), x])
    a = Rotation.from_matrix(np.concatenate([np.eye(3)[None], r])).as_rotvec()
    at = np.r_[0.0, np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1).cumsum()]
    s = np.unique(np.r_[at, np.linspace(0, at[-1], int(np.ceil(at[-1] / step)) + 1)])

    def pose(t):
        interp = lambda y: np.column_stack([np.interp(t, at, v) for v in y.T])
        return interp(pts), Rotation.from_rotvec(interp(a)).as_matrix()

    return at, s, pose


def road_profile(world, z, axis=None):
    # The whole spatial prefix is checked, independent of speed. Include every knot.
    if axis is None:
        _, s, pose = connect(*original(z), 0.046)
    else:
        s = np.unique(
            np.r_[
                axis.ref,
                axis.s[:: max(1, int(0.04 / axis.metrics["step"]))],
                np.linspace(0, axis.L, int(np.ceil(axis.L / 0.046)) + 1),
            ]
        )

        def pose(t):
            return axis.pose(t)[:2]

    def measure(v):
        _, gap, rm, _ = world.roads(*pose(v))
        return gap, rm

    gap, rm = measure(s)
    if gap.min() <= 0.55:
        s = np.unique(np.r_[s, np.linspace(0, s[-1], int(np.ceil(s[-1] / 0.005)) + 1)])
        gap, rm = measure(s)
        ids = np.where(abs(gap[:-1]) + abs(gap[1:]) <= 4 * np.diff(s) + 1e-8)[0]
        if len(ids):
            more = (
                s[ids, None] + np.diff(s)[ids, None] * np.arange(1, 65) / 65
            ).ravel()
            v, m = measure(more)
            order = np.argsort(np.r_[s, more])
            s = np.r_[s, more][order]
            gap = np.r_[gap, v][order]
            rm = np.r_[rm, m][order]
    return s, gap, rm


def legal_prefix(profile, endpoints):
    s, gap, rm = profile
    active = gap <= 0
    rises = (~active[:-1]) & active[1:]
    invalid = np.maximum.accumulate((rm > 0) | np.r_[False, rises])
    pos = np.searchsorted(s, endpoints, side="right") - 1
    return ~invalid[pos] & ~active[pos]


def space_time(world, axis):
    s = np.unique(
        np.r_[axis.ref, np.linspace(0, axis.L, int(np.ceil(axis.L / 0.25)) + 1)]
    )

    def layers(st):
        x, r, k, _ = axis.pose(st)
        c, b = world.body(x, r)
        road, margin, rm, _ = world.road_boxes(c, b)
        n = len(st)
        obs = world.dynamic(
            np.tile(c, (64, 1)), np.tile(b, (64, 1, 1)), np.repeat(np.arange(64), n)
        ).reshape(64, n, 5)
        return dict(
            st=st,
            xyz=x,
            k=k,
            obs=obs[:, :, 0],
            obj=obs[:, :, 1],
            who=obs[:, :, 2],
            road=road,
            body=margin,
            om=obs[:, :, 4],
            rm=rm,
        )

    a = layers(s)
    switch = (np.diff(a["obs"] <= 0.5, axis=1) | np.diff(a["obs"] <= 0, axis=1)).any(0)
    near = (np.abs(a["k"]) > 0.09) | (a["body"] < 0.65) | (a["obj"].min(0) < 0.8)
    idx = np.flatnonzero((switch | near[:-1] | near[1:]) & (np.diff(s) > 0.0625))
    if len(idx):
        finer = (s[idx, None] + np.diff(s)[idx, None] * np.arange(1, 4) / 4).ravel()
        b = layers(finer)
        order = np.argsort(np.r_[s, finer])
        for key in a:
            dim = int(key in ("obs", "obj", "who", "om"))
            a[key] = np.take(
                np.concatenate((a[key], b[key]), axis=dim), order, axis=dim
            )
    return a
