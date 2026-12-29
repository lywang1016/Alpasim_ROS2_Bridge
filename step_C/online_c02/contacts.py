"""Whole common window contact episodes and relative motion. Never used in planning."""

import sys

from eval.schema import EvalConfig
from eval.scorers.offroad import _closest_road_edge_distance_2d
from omegaconf import OmegaConf

from .evaluate import reconstruct
from .local import Path, a_job, get_source, layout, np, os, require, rows, save, write
from .validate import job_for


def measure(label):
    mode, r = label.split("-")
    job = a_job(r) if mode == "A" else job_for(label)
    raw = layout(job / "native")
    clock, _, vm, _ = get_source(r)
    output = Path(os.environ["X"]) / "tables" / label
    cfg = OmegaConf.merge(EvalConfig, OmegaConf.load(raw["config"]))
    _, _, _, sim = reconstruct(raw, job, vm, cfg, clock.last)
    return details(label, sim, vm, rows(output / "events.csv"), output)


def details(label, sim, vm, events, dest):
    times = []
    episodes = []
    open_ids = {}
    last_pos = {}
    for i, r in enumerate(events):
        t = int(r["ts"])
        layer = sim.actor_polygons.get_polygons_at_time(t)
        ego = layer.boxes[layer.get_idx_for_agent("EGO")]
        yaw = layer.get_yaw_for_agent("EGO")
        here = np.array(ego.footprint.centroid.coords[0])
        height = (ego.top_z + ego.bottom_z) * 0.5
        dist = _closest_road_edge_distance_2d(vm, np.r_[here, height, yaw], ego.footprint)
        front = layer.get_front_bumper_line_for_agent("EGO")
        rear = layer.get_rear_bumper_line_for_agent("EGO")
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        left = np.array([-axis[1], axis[0]])
        live = {}
        hit = set()
        active = []
        near = []
        for j, other in enumerate(layer.boxes):
            key = layer.agent_ids[j]
            p = np.array(other.footprint.centroid.coords[0])
            live[key] = p
            if key == "EGO" or not ego.overlaps_height(other):
                continue
            gap = other.footprint.distance(ego.footprint)
            dx = float((p - here) @ axis)
            dy = float((p - here) @ left)
            speed = float((p - last_pos[key]) @ axis * 10) if key in last_pos else None
            near.append((gap, key, dx, dy, speed))
            if not ego.intersects(other):
                continue
            kind = (
                "front"
                if other.footprint.intersects(front)
                else ("rear" if other.footprint.intersects(rear) else "lateral")
            )
            hit.add(kind)
            active.append(key)
            if key not in open_ids:
                ev = dict(
                    label=label,
                    session=r["session"],
                    actor=key,
                    start_us=t,
                    first_step=i,
                    first_kind=kind,
                    dx0_m=dx,
                    dy0_m=dy,
                    obj_projected_mps=speed,
                    first_fault_us=None,
                    samples=0,
                    front=0,
                    rear=0,
                    lateral=0,
                )
                episodes.append(ev)
                open_ids[key] = ev
            ev = open_ids[key]
            ev["samples"] += 1
            ev[kind] += 1
            ev["last_us"] = t
            if kind != "rear" and ev["first_fault_us"] is None:
                ev["first_fault_us"] = t
        require(
            hit == {k for k in ("front", "rear", "lateral") if float(r["collision_" + k]) > 0},
            "actor/official disagreement",
        )
        open_ids = {k: open_ids[k] for k in active}
        z = dict(
            label=label,
            session=r["session"],
            step=i,
            t0_us=t,
            offroad=r["offroad"],
            raw_edge_m=dist,
            contact_ids="|".join(active) or "-",
            contact_flags="|".join(sorted(hit)) or "-",
        )
        if i:
            z["body_speed_mps"] = float((here - last_pos["EGO"]) @ axis * 10)
        for field, items in [
            ("nearest", near),
            ("ahead", [v for v in near if v[2] > 0 and abs(v[3]) <= 2.5]),
            ("behind", [v for v in near if v[2] < 0 and abs(v[3]) <= 2.5]),
        ]:
            if items:
                z.update(
                    {
                        field + "_" + k: v
                        for k, v in zip(("gap_m", "id", "dx_m", "dy_m", "projected_mps"), min(items))
                    }
                )
        times.append(z)
        last_pos = live
    save(dest / "episodes.json", episodes)
    write(dest / "motion.csv", times)
    print(
        label,
        "actor contacts",
        [(z["actor"], z["first_step"], z["first_kind"], z["samples"]) for z in episodes],
        flush=True,
    )


if __name__ == "__main__":
    for label in sys.argv[1:]:
        measure(label)
