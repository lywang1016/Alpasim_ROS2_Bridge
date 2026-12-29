"""One-step controller-only counterfactual; no contact with the live service."""

import sys
from copy import deepcopy

from alpasim_controller.system import ControllerConfig, create_system
from alpasim_utils.geometry import trajectory_from_grpc, trajectory_to_grpc
from omegaconf import OmegaConf

from .local import DT_US, P, Path, np, os, pose_from_grpc, read, require, rows, save
from .validate import job_for, parsed, ref_errors


def run(label):
    gate = read(P / "reviews" / label / "gate.json")
    require(gate["status"] == "PASS", "only after full readback")
    step = gate["first_switch"]
    if step is None:
        return
    job = job_for(label)
    cfg = OmegaConf.to_object(
        OmegaConf.merge(ControllerConfig, OmegaConf.load(job / "native/controller-config.yaml"))
    )
    dest = Path(os.environ["X"]) / "fork" / label
    dest.mkdir(parents=True, exist_ok=True)
    rec, _ = parsed(job)
    choice = rows(P / "reviews" / label / "choices.csv")[step]
    t = int(choice["t0_us"])
    rq = rec[t]["ctrl"]
    edge = int(choice["edge"])
    win = int(choice["winner"])
    r = rec[t]
    est, v = r["sensed"]
    true = pose_from_grpc(rq.state.pose)

    def ref(k):
        tr = trajectory_from_grpc(r["response"].debug_info.sampled_trajectories[k])
        return tr.transform(est.inverse()).transform(true).transform(true.inverse())

    match = ref(int(choice["sent"]))
    from scipy.spatial.transform import Rotation

    actual = trajectory_from_grpc(rq.planned_trajectory_in_rig)
    gap, angle = ref_errors(
        match.positions, match.quaternions, actual.positions, Rotation.from_quat(actual.quaternions)
    )
    require(max(gap, angle) < 0.001, "actual wire reconstruction")
    cmds = {}
    prefix = []
    ledger = rows(next((job / "native/controller").glob("alpasim_controller_*.csv")))
    recorded = {
        int(row["timestamp_us"]): np.array(
            [float(row["u_steering_angle"]), float(row["u_longitudinal_actuation"])]
        )
        for row in ledger
    }
    first = min(k for k in rec if "ctrl" in rec[k])
    for k in [edge, win]:
        system = create_system(str(dest / f"config_{k}.csv"), rec[first]["ctrl"].state, cfg)
        for u in range(first, t + 1, DT_US):
            q = deepcopy(rec[u]["ctrl"])
            if u == t and k != int(choice["sent"]):
                q.planned_trajectory_in_rig.CopyFrom(trajectory_to_grpc(ref(k)))
            system.run_controller_and_vehicle_model(q)
            cmd = system.current_control_input
            if u < t or k == int(choice["sent"]):
                prefix.append(float(np.max(np.abs(cmd - recorded[u + DT_US]))))
        cmds[k] = cmd
        system._log_file_handle.close()
    d = cmds[win] - cmds[edge]
    data = dict(
        label=label,
        session=gate["session"],
        step=step,
        t0_us=t,
        edge=edge,
        winner=win,
        issued=int(choice["sent"]),
        obs_steer=recorded[t + DT_US][0],
        obs_act=recorded[t + DT_US][1],
        prefix_requests=(t - first) // DT_US,
        edge_steer=cmds[edge][0],
        edge_act=cmds[edge][1],
        winner_steer=cmds[win][0],
        winner_act=cmds[win][1],
        steer_C_minus_Edge=d[0],
        act_C_minus_Edge=d[1],
        actual_replay_err=max(prefix),
        status="verified" if max(prefix) < 1e-6 else "review",
        reconstruct_ref_m=gap,
        reconstruct_ref_rad=angle,
    )
    save(dest / "difference.json", data)
    print(data, flush=True)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        run(label)
