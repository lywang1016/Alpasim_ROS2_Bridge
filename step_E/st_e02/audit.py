"""Post-seal process. Timing, SDK, recorded traffic and dense R2 road geometry."""

import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import shapely as sh
from scipy.spatial.transform import Rotation

from ..stomp_e01.replay import rows
from ..stomp_r2.inspect import MAPS, VEH, Shape, VectorCheck, preload
from ..stomp_r2.prepare import sha
from .dense import TIME, Clock, inspect
from .geometry import Axis, World, map_for, original, read, require
from .traffic import bearing, geom, intersample, native, prepare, sdk

ROOT = Path(os.environ["D"])
V = ROOT / "validation"
FINAL = ROOT / "final"
OUT = ROOT / "post"
MODES = ("P", "Z0", "G", "ZT", "T", "OUT")
EXTRA = ("G", "T", "OUT")


def events(m, t, discrete=False):
    starts = np.flatnonzero(np.diff(np.r_[False, m].astype(int)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[m, False].astype(int)) == -1) + 1
    first = np.flatnonzero(m[1:]) + 1
    intervals = [
        (float(t[i]), float(t[j]) if j < len(m) else None) for i, j in zip(starts, ends)
    ]
    triggered = int(bool(len(first)))
    return dict(
        t0=int(m[0]),
        hit=triggered,
        first=t[first[0]] if triggered else None,
        new=int(not m[0] and triggered),
        recovery=intervals[0][1] if intervals else None,
        again=int(len(intervals) > 1),
        duration=0.1 * m[1:].sum()
        if discrete
        else sum((b if b is not None else 6.4) - a for a, b in intervals),
        episodes=json.dumps(intervals),
        fail=int(
            (not m[0] and triggered)
            or (m[0] and intervals[0][1] is None)
            or len(intervals) > 1
        ),
    )


def named(prefix, m):
    return {prefix + "_" + k: v for k, v in m.items()}


def road_samples(art, name, group, which):
    key = (
        art
        if which == "G"
        else name + ("-zero-s0" if which == "Z0" else "-original-s0")
    )
    a = read(ROOT / "roads" / (key + "_review.npz"))
    extra = ROOT / "roads" / (key + "_sweep.npz")
    if extra.exists():
        b = read(extra)
        for k in ("u", "native", "gap"):
            a[k] = np.r_[a[k], b[k]]
    idx = np.argsort(a["u"])
    return {k: a[k][idx] for k in ("u", "native", "gap")}


def depth(z, axis, off, xyz, label, along, hit, mask):
    if not hit.any():
        return 0.0, 0
    _, vm, sc, tree = MAPS[label[2:]]
    # Reconstitute the dense poses of official road hits with the independent R2 lift.
    x, r = original(z)
    shape = Shape(
        dict(xyz=x, rot=r, rig=z["rig"], offset=off),
        axis.fit,
        axis.c,
        axis.near,
        mask == "P",
    )
    locations = shape.evaluate(along[hit])
    from eval.data import RenderableTrajectory

    box = VEH[label]
    body = RenderableTrajectory(
        np.arange(1, len(locations["u"]) + 1, dtype=np.uint64),
        locations["world"],
        locations["q"],
        box,
    )
    radius = box.corner_radius_m
    poly = sh.buffer(
        sh.buffer(sh.polygons(body.corners), -radius, quad_segs=16),
        radius,
        quad_segs=16,
    )
    i, j = tree.query(poly, predicate="intersects")
    if not len(i):
        return 0.0, len(poly)
    a = poly[i]
    b = tree.geometries[j]

    def peak(a, b):
        lo = 0.0
        hi = 2.0
        for _ in range(20):
            m = (lo + hi) / 2
            if sh.intersects(sh.buffer(a, -m), b).any():
                lo = m
            else:
                hi = m
        return lo

    stride = max(1, len(i) // 64)
    base = peak(a[::stride], b[::stride])
    ok = sh.intersects(sh.buffer(a, -base), b)
    return max(base, peak(a[ok], b[ok])), len(poly)


def road_check(g, geom, y, axis, which, z, clock, vec, off, label, tickmask):
    _, gap, _, mixed = vec.evaluate(geom["center"], geom["yaw"])
    require(not mixed, "ambiguous layer")
    err = abs(gap[1:] - y["box_r"]).max()
    require(err < 1e-6, "geometry delta " + str(err))
    raw = which == "P"
    ux = axis.at if raw else np.r_[0.0, y["u"]]
    keep = g["u"] <= ux[-1]
    u = g["u"][keep]
    pos = np.interp(u, axis.at, clock.s) if raw else np.interp(u, axis.u, axis.s)
    # Invert only the transitions. Waiting occupies physical time.
    dense_times = np.interp(pos, clock.s, TIME)
    ufull = np.r_[u, ux]
    order = np.argsort(np.r_[dense_times, TIME], kind="stable")
    if raw:
        sorted_s = np.r_[pos, clock.s][order]
    else:
        sorted_s = np.r_[pos, clock.s][order]
    t = np.r_[dense_times, TIME][order]
    merged_gap = np.r_[g["gap"][keep], gap][order]
    body = merged_gap <= 0
    native = np.r_[g["native"][keep], tickmask][order]
    if clock.commanded:
        indices = np.flatnonzero((body[1:] != body[:-1]) | (native[1:] != native[:-1]))
        if len(indices) or np.any(np.diff(clock.s) < 1e-8):
            # Uniform fine time inverse, exact transition times including standstill.
            tg = np.linspace(0, 6.4, 64001)
            t = np.interp(sorted_s, clock.at(tg)[0], tg)
            t[order >= len(u)] = TIME[order[order >= len(u)] - len(u)]
            t = np.maximum.accumulate(t)
            t[0] = 0.0
    a = events(body, t)
    b = events(native, t)
    peak, count = depth(z, axis, off, geom, label, ufull[order], native, which)
    return dict(body_gap=gap), dict(
        **named("body", a),
        **named("native", b),
        body_min=merged_gap.min(),
        body_max_depth=max(0.0, -merged_gap.min()),
        body_t0_depth=max(0.0, -gap[0]),
        native_max_depth=peak,
        n_depth=count,
        dense_stations=len(t),
        body_delta=err,
        native_road_fail=b["fail"],
        body_road_fail=a["fail"],
    )


def series(x, prefix):
    return {k[len(prefix) + 1 :]: v for k, v in x.items() if k.startswith(prefix + "_")}


def audit(path):
    label = path.name.rsplit("-", 3)[0]
    run = path.parent.name
    dest = OUT / run / path.name
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "rows.json").exists():
        return 1
    try:
        start = time.perf_counter()
        doc = json.loads((path / "record.json").read_text())
        name = doc["input"]["name"]
        scene = label[2:]
        folder = V / "feed" / run[0]
        z = read(folder / (name + ".npz"))
        static = map_for(folder / (scene + ".npz"))
        dims, off = static[1:]
        w = World(z, *static)
        zero = np.zeros((1, 3))
        eye = np.eye(3)[None]
        rg, bg, rm, ds = w.roads(zero, eye)
        w0 = World(
            dict(z, actors=np.broadcast_to(z["now"], z["actors"].shape)), *static
        )
        d0 = w0.dynamic(*w.body(zero, eye), np.zeros(1))[0]
        base = dict(
            t0_obs=d0[0],
            t0_box=d0[1],
            t0_om=d0[4],
            t0_road=rg[0],
            t0_margin=bg[0],
            t0_rm=rm[0],
            t0_anchor=ds[0],
        )
        require(not d0[4] and not rm[0], "invalid now")
        vec = VectorCheck(
            MAPS[scene][0], z["rig"], Rotation.from_quat(z["rig"][3:]), dims
        )
        plans = read(path / "plans.npz")
        axes = {}
        samples = {}
        found = {}
        columns = {}
        dense = {}
        report = {}
        for mode in EXTRA if len(run) > 1 else MODES:
            meta = doc["results"][mode]
            if not meta:
                continue
            key = meta["plan_hash"]
            if key in found:
                report[mode] = dict(report[found[key]], alias=found[key], audit_ms=0.0)
                continue
            found[key] = mode
            begin = time.perf_counter()
            y = series(plans, mode)
            which = (
                "P"
                if meta["key"] == "P"
                else "Z0"
                if meta["key"].startswith("Z")
                else "G"
            )
            pathkey = "G" if which == "G" else "Z0"
            if pathkey not in axes:
                c = json.loads(doc["input"]["c"]) if pathkey == "G" else np.zeros(8)
                axes[pathkey] = Axis(z, c, float(doc["input"]["near"]))
            axis = axes[pathkey]
            if which not in samples:
                samples[which] = road_samples(path.name, name, run, which)
            clock = Clock(y, z)
            curve = None if which == "P" else axis
            sdk_start = time.perf_counter()
            wire, errors = sdk(y, z)
            columns[mode + "_wire"] = np.frombuffer(wire, dtype=np.uint8)
            wire_ms = (time.perf_counter() - sdk_start) * 1000
            geometry, delta = geom(y, z, off)
            marks, contact, poses, sizes, keys = native(label, geometry, z)
            s = events(marks["native_hit"], TIME, True)
            target = None
            if s["hit"]:
                ti = np.flatnonzero(marks["native_hit"][1:])[0] + 1
                j = marks["native_actor"][ti]
                target = keys[j]
                side, dx, dy = bearing(geometry, ti, poses[ti, j])
            else:
                side, dx, dy = "NA", None, None
            extra, rmotion = road_check(
                samples[which],
                geometry,
                y,
                axis,
                which,
                z,
                clock,
                vec,
                off,
                label,
                marks["native_road"],
            )
            mot, hist = inspect(y, z, curve, clock)
            dense[mode] = hist
            mid, midmeta = intersample(
                y, z, curve, clock, poses, sizes, off, dims, keys
            )
            traf = z["actors"]
            planning = {}
            for tag, dist in (("halo", 0.5), ("raw", 0)):
                tick = np.where(y["obs"] <= dist)[0]
                obj = None
                direction = None
                if len(tick):
                    jj = int(y["who"][tick[0]])
                    obj = z["keys"][jj]
                    direction = bearing(geometry, tick[0] + 1, traf[tick[0], jj])[0]
                planning.update(
                    named(
                        tag, dict(target=obj, side=direction, duration=0.1 * len(tick))
                    )
                )
            extra.update(marks)
            extra.update(mid)
            columns.update(named(mode, extra))
            report[mode] = dict(
                **base,
                **contact,
                **planning,
                **named("col", s),
                target=target,
                side=side,
                dx=dx,
                dy=dy,
                native_collision=s["hit"],
                min_native=marks["native_gap"][1:].min(),
                native_road_dist=marks["edge_distance"].min(),
                native_10Hz=int(marks["native_road"][1:].any()),
                max_penetration=marks["native_depth"][1:].max(),
                **midmeta,
                **rmotion,
                dense=mot,
                sdk=errors,
                center_error=delta,
                prep_sdk_ms=wire_ms,
                audit_ms=1000 * (time.perf_counter() - begin),
                alias=mode,
            )
        np.savez(dest / "frames.npz", **columns)
        np.savez(dest / "dense.npz", **dense)
        report["elapsed"] = 1000 * (time.perf_counter() - start)
        (dest / "rows.json").write_text(
            json.dumps(report, default=lambda x: x.item(), allow_nan=False)
        )
        return 1
    except Exception:
        (dest / "failure.log").write_text(traceback.format_exc())
        return 0


def main():
    require((FINAL / "SEALED").read_text() == sha(FINAL / "manifest.csv"), "seal")
    sessions = rows(Path(os.environ["Z"]) / "input/sessions.csv")
    short = len(sys.argv) > 1 and sys.argv[1] == "test"
    active = [s for s in sessions if not short or s["label"][2:] in ("S4", "S5")]
    preload({s["label"] for s in active})
    for s in active:
        prepare(s)
    print("ready", len(active), flush=True)
    for branch in ["E", "D", "Ex", "Dx"]:
        tasks = sorted((FINAL / branch).glob("*-r8-*"))
        if short:
            tasks = [
                f
                for f in tasks
                if f.name.split("-")[1] in ("S4", "S5")
                and f.name.split("-")[2] in ("041", "042", "045", "048", "060")
                and f.name[-1] in ("0", "1")
            ]
        t = time.perf_counter()
        ok = 0
        with ProcessPoolExecutor(10) as pool:
            for i, x in enumerate(pool.map(audit, tasks), 1):
                ok += x
                if i % 50 == 0 or i == len(tasks):
                    print(branch, i, ok, time.perf_counter() - t, flush=True)


if __name__ == "__main__":
    main()
