"""ASL prefixes only. No recording query, C payload or online scene driver."""

import json
import os
from pathlib import Path

import numpy as np
import yaml
from alpasim_utils.artifact import Artifact
from assets import CAMERAS
from step_B.cv_b01.a01r_io import RUNS, metadata, plans, frames_from_asl, read, write
from step_B.cv_b01.checks.replay import check_seal
from step_B.cv_b01.planner import Planner
from step_C.online_c02.world import RearAxle
from step_C.online_c02.clock import DT_US
from .binding import manifest, clock_for, require
from .session import Session


def audit(w, f, assets, b01, gate):
    src = check_seal(b01)
    jobs = {r["run"]: w / "raw" / r["job_dir"] for r in read(w / "raw/jobs.csv")}
    rows = []
    for run in RUNS:
        scope, clock, tracks, edge = metadata(run)
        job = jobs[run]
        cfg = yaml.safe_load((job / "native/generated-user-config-0.yaml").read_text())
        sim = cfg["simulation_config"]
        require(
            sim["physics_update_mode"] == "EGO_ONLY"
            and sim["route_generator_type"] == "RECORDED"
            and cfg["endpoints"]["trafficsim"]["skip"]
            and cfg["smooth_trajectories"]
            and sim["skip_driver_during_force_gt"]
            and sim["planner_delay_us"] == 0
            and [c["logical_id"] for c in sim["cameras"]] == CAMERAS,
            run,
        )
        art = Artifact(str(assets / scope.scene), _smooth_trajectories=True)
        rig = art.rig
        render = int(rig.first_camera_frame_end_us(CAMERAS))
        end = int(rig.trajectory.time_range_us.stop) - 1
        steps = min((end - render) // DT_US, sim["n_sim_steps"])
        require(
            clock
            == clock_for(
                render, render, end, sim["force_gt_duration_us"], sim["control_timestep_us"], steps
            ),
            "clock does not match source",
        )
        info = manifest(clock) | dict(
            scene=scope.scene,
            asset_sha=scope.source_revision,
            render=render,
            run=run,
            recording_last=end,
            requested=sim["n_sim_steps"],
            available=steps,
            forced=sim["force_gt_duration_us"],
        )
        (gate / f"{run}.json").write_text(json.dumps(info, indent=2))
        d = plans(f, run, scope, clock)
        engine = Session(
            Planner.from_map(
                scope,
                clock,
                edge=d["edge"],
                split=d["split"],
                lane=d["lane"],
                extent=d["extent"],
                vehicle_size=d["dims"],
                rig_to_box=np.r_[d["offset"], 0.0, 0.0, 0.0, 1.0],
            ),
            "B",
        )
        for frame in frames_from_asl(w, run, scope, clock, tracks):
            engine.observe(frame)
            if frame.t_us < clock.first:
                continue
            i = clock.index(frame.t_us)
            q = engine.choose(
                RearAxle(scope, frame.t_us, d["rig"][i]),
                d["xyz"][i],
                d["rot"][i],
                edge[i],
                *d["control"][i],
                d["route"][i],
            )
            b = q.decision
            fc = b.forecast
            with np.load(src / run / f"{i:03d}.npz", allow_pickle=False) as z:
                require(
                    q.step == i
                    and b.winner == int(z["winner"])
                    and q.intended == (None if i == clock.intervals else b.winner),
                    "intent",
                )
                for k, v in dict(
                    poses=fc.snapshot.poses,
                    counts=fc.observations,
                    vel=fc.velocity_xy,
                    s=b.scores.s,
                    q=b.scores.q,
                    times=fc.snapshot.times,
                    key=np.array(fc.snapshot.keys, dtype=str),
                    **{k: b.query["layers"][k] for k in ("obs", "road", "om", "rm")},
                ).items():
                    np.testing.assert_array_equal(z[k], v)
                rows.append(
                    dict(
                        run=run,
                        step=i,
                        t0_us=frame.t_us,
                        edge=q.edge,
                        winner=b.winner,
                        intended=q.intended,
                        agree=1,
                        frames=fc.frames_available,
                    )
                )
        engine.verify_complete()
        print(run, clock.nodes, "prefix inputs and saved B01 output agree", flush=True)
    require(len(rows) == 678, "historical coverage")
    write(gate / "session.csv", rows)
    (gate / "PASS.json").write_text(json.dumps({"scored": len(rows)}))


if __name__ == "__main__":
    audit(
        *[Path(os.environ[k]) for k in ("W", "F", "U", "BOUT")], Path(os.environ["G"]) / "history"
    )
