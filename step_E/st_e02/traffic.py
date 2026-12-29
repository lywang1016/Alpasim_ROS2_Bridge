"""World-frame rounded vehicle verification and same-ID intersample diagnostics."""

import os
from pathlib import Path

import numpy as np
import shapely as sh
from alpasim_utils.geometry import Trajectory, trajectory_from_grpc, trajectory_to_grpc
from eval.data import RAABB, RenderableTrajectory
from eval.schema import MetricVehicleConfig
from scipy.spatial.transform import Rotation

from ..stomp_r2.inspect import MAPS, VEH, at_native, config, layout, messages
from .dense import TIME
from .geometry import read, require

ACTORS = {}


def prepare(session):
    label = session["label"]
    scene = label[2:]
    raw = layout(Path(session["job"]) / "native")
    meta = next(messages(raw["asl"])).rollout_metadata
    cfg = MetricVehicleConfig(**config(raw["config"])["vehicle"])
    boxes = {
        a.actor_id: RAABB.from_grpc(a.aabb, cfg)
        for a in meta.actor_definitions.actor_aabb
    }
    if scene in ACTORS:
        require(
            all(boxes[k] == ACTORS[scene][0][k] for k in ACTORS[scene][1]),
            scene + " vehicle mismatch",
        )
        return
    feed = read(Path(os.environ["V"]) / "feed/E" / ("C-" + scene + "-000.npz"))
    keys = feed["keys"]
    with np.load(Path(os.environ["F"]) / "cache" / (scene + ".npz")) as f:
        ts = f["ts"]
        pose = f["actors"][: len(ts)]
        require(f["valid"][: len(ts)].all(), "traffic missing")
        sizes = f["sizes"]
    polys = np.empty(pose.shape[:2], object)
    height = np.zeros(len(keys))
    for j, k in enumerate(keys):
        idx = np.flatnonzero(np.isfinite(pose[:, j, 0]))
        height[j] = boxes[k].size_z
        if not len(idx):
            continue
        polys[idx, j] = RenderableTrajectory(
            ts[idx].astype(np.uint64), pose[idx, j, :3], pose[idx, j, 3:], boxes[k]
        ).to_polygons()
    ACTORS[scene] = boxes, keys, ts, pose, sizes, polys, height


def sdk(y, z):
    r = Rotation.from_matrix(np.concatenate((np.eye(3)[None], y["r"])))
    t = np.r_[z["t0"], z["times"]].astype(np.uint64)
    x = np.vstack((np.zeros(3), y["x"]))
    msg = trajectory_to_grpc(Trajectory(t, x, r.as_quat()))
    wire = msg.SerializeToString()
    back = trajectory_from_grpc(type(msg).FromString(wire))
    dp = np.linalg.norm(x - back.positions, axis=1).max()
    dr = (r.inv() * Rotation.from_quat(back.quaternions)).magnitude().max()
    require(
        np.array_equal(back.timestamps_us, t) and dp < 2e-5 and dr < 2e-6, "wire error"
    )
    return wire, dict(xyz_error=dp, angle_error=dr, bytes=len(wire))


def geom(y, z, off):
    rig = Rotation.from_quat(z["rig"][3:])
    r = Rotation.from_matrix(np.concatenate((np.eye(3)[None], y["r"])))
    c = np.vstack((np.zeros(3), y["x"])) + r.apply(np.broadcast_to(off, (65, 3)))
    err = np.max(np.abs(c[1:] - y["center"]))
    require(err < 2e-6, "center transform")
    return dict(
        center=c,
        world=z["rig"][:3] + rig.apply(c),
        q=(rig * r).as_quat(),
        yaw=r.as_euler("ZYX")[:, 0],
    ), err


def bearing(g, ti, actor):
    if actor is None:
        return "NA", None, None
    x, y, _ = Rotation.from_quat(g["q"][ti]).inv().apply(actor[:3] - g["world"][ti])
    return (
        ("front" if x >= 0 else "rear")
        if abs(x) >= abs(y)
        else ("left" if y > 0 else "right"),
        x,
        y,
    )


def native(label, g, z):
    scene = label[2:]
    _, keys, ts, pose, sizes, polys, height = ACTORS[scene]
    i = np.searchsorted(ts, z["t0"])
    require(
        np.array_equal(ts[i : i + 65], np.r_[z["t0"], z["times"]]), "traffic timestamp"
    )
    poses = pose[i : i + 65]
    targets = polys[i : i + 65]
    _, vm, sc, tree = MAPS[scene]
    box = VEH[label]
    offroad, ego = at_native(vm, sc, box, g)
    p = g["world"]
    ok = np.abs(p[:, None, 2] - poses[:, :, 2]) <= (box.size_z + height) * 0.5
    keep = (
        np.linalg.norm(p[:, None, :2] - poses[:, :, :2], axis=2)
        <= 10.0
        + np.hypot(box.size_x, box.size_y) / 2
        + np.linalg.norm(sizes[:, :2], axis=1) / 2
    )
    t, j = np.where(ok & keep)
    d = np.full(ok.shape, 10.0)
    d[t, j] = np.minimum(10.0, sh.distance(ego[t], targets[t, j]))
    it, ij = np.where(d == 0)
    require(sh.intersects(ego[it], targets[it, ij]).all(), "contact")
    ids = np.argmin(d, axis=1)
    gaps = d[np.arange(65), ids]
    hit = gaps == 0
    ids[gaps == 10] = -1
    road = np.full(65, 10.0)
    pair, dist = tree.query_nearest(ego, return_distance=True, all_matches=False)
    road[pair[0]] = dist
    depth = np.zeros(65)
    if len(it):
        # Largest inward offset of native ego still intersecting the actor.
        lo = np.zeros(len(it))
        hi = np.ones(len(it)) * box.size_y / 2
        for _ in range(17):
            m = (lo + hi) / 2
            yes = sh.intersects(sh.buffer(ego[it], -m), targets[it, ij])
            lo = np.where(yes, m, lo)
            hi = np.where(yes, hi, m)
        np.maximum.at(depth, it, lo)
    return (
        dict(
            native_road=offroad,
            native_hit=hit,
            native_gap=gaps,
            native_actor=ids,
            native_depth=depth,
            edge_distance=road,
        ),
        dict(
            contacts="|".join(sorted(set(keys[ij[it > 0]].tolist()))),
            contact_pairs="|".join(f"{t}@{keys[j]}" for t, j in zip(it, ij)),
        ),
        poses,
        sizes,
        keys,
    )


def xy_axes(q):
    yaw = Rotation.from_quat(q).as_euler("ZYX")[:, 0]
    return np.stack((np.cos(yaw), np.sin(yaw)), 1)


def intersample(y, z, axis, clock, poses, sizes, off, dims, keys):
    # Conservative broad phase on both segment starts with actual endpoint travel.
    tf = np.arange(641) * 0.01
    T = tf[1:].reshape(64, 10)[:, :9].ravel()
    if axis is None:
        local = np.column_stack(
            [np.interp(T, TIME, x) for x in np.vstack((np.zeros(3), y["x"])).T]
        )
        rv = Rotation.from_matrix(np.concatenate([np.eye(3)[None], y["r"]])).as_rotvec()
        rot = Rotation.from_rotvec(
            np.column_stack([np.interp(T, TIME, x) for x in rv.T])
        )
    else:
        s = clock.at(T)[0]
        local, r, *_ = axis.pose_at(np.interp(s, axis.s, axis.u))
        rot = Rotation.from_matrix(r)
    rig = Rotation.from_quat(z["rig"][3:])
    ctr = z["rig"][:3] + rig.apply(local + rot.apply(off))
    ego = (rig * rot).as_quat()
    valid = np.isfinite(poses[:, :, 0])
    lost = valid[1:] ^ valid[:-1]
    known = valid[1:] & valid[:-1]
    reach = np.linalg.norm(poses[1:, :, :2] - poses[:-1, :, :2], axis=-1)
    far = np.linalg.norm(ctr[::9, None, :2] - poses[:-1, :, :2], axis=-1)
    speed = np.linalg.norm(ctr.reshape(64, 9, 3) - ctr[::9, None, :], axis=-1).max(
        axis=1
    )
    ti, ji = np.where(
        known
        & (
            far
            <= reach
            + speed[:, None]
            + np.linalg.norm(dims[:2]) / 2
            + np.linalg.norm(sizes[:, :2], axis=1) / 2
            + 0.1
        )
    )
    ix = np.repeat(ti, 9)
    j = np.repeat(ji, 9)
    n = np.tile(np.arange(9), len(ti))
    f = (n + 1)[:, None] * 0.1
    a = poses[ix, j]
    b = poses[ix + 1, j]
    b[:, 3:] *= np.where(np.sum(b[:, 3:] * a[:, 3:], axis=1) < 0, -1, 1)[:, None]
    p = (1 - f) * a + f * b
    h = ix * 9 + n
    yes = abs(ctr[h, 2] - p[:, 2]) <= (dims[2] + sizes[j, 2]) / 2
    if len(h):
        u, v = xy_axes(ego[h]), xy_axes(p[:, 3:])
        dp = p[:, :2] - ctr[h, :2]
        for w in [u, v, np.c_[-u[:, 1], u[:, 0]], np.c_[-v[:, 1], v[:, 0]]]:

            def span(r, sz):
                return 0.5 * (
                    np.abs((w * r).sum(1)) * sz[..., 0]
                    + np.abs(w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0]) * sz[..., 1]
                )

            yes &= abs((dp * w).sum(1)) <= span(u, dims) + span(v, sizes[j])
    mask = np.zeros(len(T), bool)
    mask[h[yes]] = True
    return dict(sub_hit=mask.reshape(64, 9), sub_unknown=lost.sum(axis=1)), dict(
        interpolated_hit=int(yes.any()),
        interpolated_time=T[h[yes]].min() if yes.any() else None,
        interpolated_ids="|".join(sorted(set(keys[j[yes]].tolist()))),
        unknown_actor_intervals=int(lost.sum()),
    )
