"""Post-hoc native rounded/shrunk geometry. Never imported by the runtime."""

import sys

import shapely as sh
from alpasim_utils.geometry import trajectory_from_grpc
from eval.data import RAABB, RenderableTrajectory
from eval.schema import MetricVehicleConfig
from eval.scorers.candidate_trajectory import CandidateWorldScorer
from scipy.spatial.transform import Rotation

from .local import (
    DT_US,
    F,
    Path,
    a_job,
    config,
    get_source,
    layout,
    load,
    messages,
    meta_for,
    np,
    os,
    pose_from_grpc,
    require,
    rows,
    write,
)
from .validate import job_for, parsed


def trees(env, boxes):
    x = env.world._series
    targets = [[] for _ in x]
    ts = env.clock.first + (1 + np.arange(len(x), dtype=np.uint64)) * DT_US
    for j, key in enumerate(env.world.keys):
        on = np.flatnonzero(np.isfinite(x[:, j, 0]))
        if not len(on):
            continue
        pos = x[on, j]
        vols = RenderableTrajectory(ts[on], pos[:, :3], pos[:, 3:], boxes[key]).to_extruded_polygons()
        for idx, z in zip(on, vols, strict=True):
            targets[idx].append((key, z))
    return [(row, sh.STRtree([v.footprint for k, v in row])) for row in targets]


def first(v):
    return int(v.argmax() + 1) if v.any() else 0


def run(label):
    mode, r = label.split("-")
    job = a_job(r) if mode == "A" else job_for(label)
    raw = layout(job / "native")
    clock, objects, vm, info = get_source(r)
    env = meta_for(job, clock, objects, vm, info)
    meta = next(messages(raw["asl"])).rollout_metadata
    cfg = MetricVehicleConfig(**config(raw["config"])["vehicle"])
    boxes = {a.actor_id: RAABB.from_grpc(a.aabb, cfg) for a in meta.actor_definitions.actor_aabb}
    index = trees(env, boxes)
    rec, offset = parsed(job)
    sc = CandidateWorldScorer.__new__(CandidateWorldScorer)
    sc._lane_polygons = {}
    sc._lane_unions = {}
    saved = [x for x in rows(F / "result/vector_check.csv") if x["run"] == r]
    old = load(F / "cache/layers.npz") if mode == "A" else None
    if mode == "A":
        indices = np.flatnonzero(load(F / "result/inputs.npz")["run"] == r)
    table = []
    for i in range(clock.nodes):
        t = clock.first + i * DT_US
        s = rec[t]
        if mode == "A":
            z = {k: x[indices[i]] for k, x in old.items()}
        else:
            z = load(job / "live" / f"choice_{i:03d}.npz")
        est, _ = s["sensed"]
        if "ctrl" in s:
            true = pose_from_grpc(s["ctrl"].state.pose)
        else:
            require(i == clock.intervals, "missing nonterminal request")
            # Same timestamped rig was sealed before the terminal stop.
            from alpasim_utils.geometry import Pose

            true = Pose(z["rig"][:3], z["rig"][3:])
        plans = []
        xyz = []
        q = []
        for msg in s["response"].debug_info.sampled_trajectories:
            tr = (
                trajectory_from_grpc(msg)
                .transform(est.inverse())
                .transform(true)
                .transform(offset, is_relative=True)
            )
            path = RenderableTrajectory(
                tr.timestamps_us[1:], tr.positions[1:], tr.quaternions[1:], boxes["EGO"]
            )
            plans.extend(path.to_extruded_polygons())
            xyz.extend(path.positions)
            q.extend(path.quaternions)
        p = np.asarray([u.footprint for u in plans])
        poses = np.c_[xyz, Rotation.from_quat(q).as_euler("ZYX")[:, 0]]
        off = sc._offroad(vm, poses, p).reshape(6, 64)
        hit = np.zeros((6, 64), bool)
        ids = [set() for _ in range(6)]
        for j, (vols, tree) in enumerate(index[i : i + 64]):
            pairs = tree.query(p[j::64], predicate="intersects")
            for k, h in zip(*pairs):
                actor, target = vols[h]
                if plans[k * 64 + j].intersects(target):
                    hit[k, j] = True
                    ids[k].add(actor)
        for k in range(6):
            row = dict(
                group=mode,
                run=r,
                session=env.scope.session,
                step=i,
                t0_us=t,
                k=k,
                native_collision=first(hit[k]),
                native_offroad=first(off[k]),
                actors="|".join(sorted(ids[k])) or "-",
            )
            if mode == "A":
                row["c01_diff"] = int(
                    (saved[i]["hist_v"][k] == "H") != hit[k].any()
                    or (saved[i]["hist_road"][k] == "H") != off[k].any()
                )
            for field, box, native in [("obs", "box_o", hit), ("road", "box_r", off)]:
                raw_hit = z[field][k] == 0
                rect = z[box][k] == 0
                row.update(
                    {
                        field + "_grid_first": first(raw_hit),
                        field + "_buffer_first": first(z[field][k] <= 0.5),
                        field + "_rect_first": first(rect),
                        field + "_grid_vs_rect_ticks": int((raw_hit != rect).sum()),
                        field + "_rect_vs_native_ticks": int((rect != native[k]).sum()),
                        field + "_grid_vs_native_ticks": int((raw_hit != native[k]).sum()),
                    }
                )
            table.append(row)
    dest = Path(os.environ["X"]) / "geom"
    dest.mkdir(exist_ok=True)
    write(dest / (label + ".csv"), table)
    print(
        label,
        len(table),
        sum(q["native_collision"] > 0 for q in table),
        sum(q["native_offroad"] > 0 for q in table),
        sum(q.get("c01_diff", 0) for q in table),
        flush=True,
    )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        run(label)
