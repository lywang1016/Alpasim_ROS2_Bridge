"""Reconstruct each candidate's raw zone occupancies for boundary inspection."""

from pathlib import Path

import numpy as np
from a_pilot.common import readj, require
from a_pilot.native import layout
from a_pilot.qc_restore import read_asl
from shapely import box

from scene_checks import crossing_zones


def inspect(job, result):
    review = result / readj(result / "qc/gate.json")["report"]
    files = layout(job / "native")
    asset = Path(readj(review / "sources.json")["asset"]["path"])
    sim = read_asl(files, asset, review)[0]
    actors = readj(review / "actor-index.json")
    results = []
    with np.load(review / "aligned.npz", allow_pickle=False) as z:
        t = z["t_us"]
        frames = [sim.actor_polygons.get_polygons_at_time(int(ts)) for ts in t]
        for method, k in (("executed", "box"), ("reference", "gt")):
            candidates = readj(result / "qc" / f"pet-{method}.json")
            for item in candidates:
                key = actors[item["actor_index"]]["id"]
                tr = sim.actor_trajectories[key]
                keep = (tr.timestamps_us >= t[0]) & (tr.timestamps_us <= t[-1])
                (p,) = (
                    a
                    for a, angle, dz in crossing_zones(z[k], np.asarray(tr.positions)[keep])
                    if abs(angle - item["angle_deg"]) < 1.0e-6
                    and abs(dz - item["height_gap_m"]) < 1.0e-6
                )
                zone = box(p.x - 0.5, p.y - 0.5, p.x + 0.5, p.y + 0.5)
                r = {
                    "screen": method,
                    "ordinal": item["pair"],
                    "status": item["status"],
                }
                for who, actor in (("ego", "EGO"), ("other", key)):
                    times = []
                    visible = []
                    for i, f in enumerate(frames):
                        if actor not in f.agent_ids:
                            continue
                        visible.append(i)
                        if not f.get_polygon_for_agent(actor).disjoint(zone):
                            times.append(i)
                    require(len(times) == item[who + "_samples"], "Occupancy count")
                    r[who + "_occupied_indices"] = times
                    r[who + "_bounds"] = [visible[0], visible[-1]] if visible else []
                results.append(r)
    return results
