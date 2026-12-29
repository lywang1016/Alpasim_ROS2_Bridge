"""Match one physical actor throughout S4, even when the nearest rear vehicle changes."""

import numpy as np
from eval.schema import EvalConfig
from omegaconf import OmegaConf
from step_C.online_c02.evaluate import reconstruct
from step_C.online_c02.local import get_source, read, rows, require, layout, write, sha
from step_C.online_c02.validate import job_for


def measure(root):
    clock, _, vm, _ = get_source("S4")
    out = []
    for group in "BCDE":
        label = group + "-S4"
        folder = root / "closed_loop" / label
        proof = read(folder / "gate.json")
        if proof["status"] != "PASS":
            continue
        job = job_for(label)
        require(sha(job / "sealed.json") == proof["seal"], "S4 seal")
        raw = layout(job / "native")
        cfg = OmegaConf.merge(EvalConfig, OmegaConf.load(raw["config"]))
        _, _, _, sim = reconstruct(raw, job, vm, cfg, clock.last)
        previous = None
        for r in rows(folder / "motion.csv"):
            t = int(r["t0_us"])
            frame = sim.actor_polygons.get_polygons_at_time(t)
            a = frame.boxes[frame.get_idx_for_agent("EGO")]
            b = frame.boxes[frame.get_idx_for_agent("11")]
            require(a.overlaps_height(b), "different decks")
            heading = frame.get_yaw_for_agent("EGO")
            axis = np.array([np.cos(heading), np.sin(heading)])
            delta = np.array(b.footprint.centroid.coords[0]) - np.array(
                a.footprint.centroid.coords[0]
            )
            gap = a.footprint.distance(b.footprint)
            hit = int(a.intersects(b))
            require(hit == int("11" in r["contact_ids"].split("|")), "S4 identity")
            if r["nearest_id"] == "11":
                require(abs(gap - float(r["nearest_gap_m"])) < 1.0e-9, "S4 crosscheck")
            out.append(
                dict(
                    label=label,
                    session=proof["session"],
                    step=r["step"],
                    t0_us=t,
                    actor=11,
                    signed_dx_m=delta @ axis,
                    dy_m=delta @ [-axis[1], axis[0]],
                    gap_m=gap,
                    contact=hit,
                    closing_mps=None if previous is None else (previous - gap) * 10,
                )
            )
            previous = gap
    write(root / "tables/S4_actor11.csv", out)


if __name__ == "__main__":
    from step_C.online_c02.local import O

    measure(O)
