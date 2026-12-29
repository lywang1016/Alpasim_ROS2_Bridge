"""Additional A pilot diagnostics at the common endpoint. Read-only, after each seal."""

import sys
from collections import defaultdict

import numpy as np
from a_pilot import event_qc, geometry, metrics
from alpasim_utils.geometry import pose_from_grpc, trajectory_from_grpc
from eval.schema import EvalConfig
from omegaconf import OmegaConf

from step_C.online_c02.datasets import X
from step_C.online_c02.evaluate import reconstruct
from step_C.online_c02.local import (
    O,
    P,
    R,
    get_source,
    layout,
    messages,
    read,
    require,
    rows,
    save,
    write,
)
from step_C.online_c02.validate import parsed

from .assemble import OLD, job_path


def inspect(label):
    group, r = label.split("-")
    job = job_path(group, r)
    if group in ("shadow", "B"):
        require(read(P / "reviews" / label / "gate.json")["status"] == "PASS", label)
        origin = X / "tables" / label

        def records(name):
            return rows(origin / (name + ".csv"))
    else:

        def records(name):
            return [
                x for x in rows(OLD / "return" / (name + ".csv")) if x["session"] == sid
            ]

    raw = layout(job / "native")
    sid = raw["asl"].parent.name
    key = dict(label=label, group=group, run=r, session=sid)
    clock, objects, vm, _ = get_source(r)
    cfg = OmegaConf.merge(EvalConfig, OmegaConf.load(raw["config"]))
    _, _, _, sim = reconstruct(raw, job, vm, cfg, clock.last)
    events = records("events")
    seq = records("choices")
    target = []
    for ev in events:
        t = int(ev["ts"])
        target.append(
            dict(
                ts=t,
                t_s=(t - clock.first) / 1e6,
                **{
                    f: float(ev[f])
                    for f in (
                        "collision_any",
                        "collision_front",
                        "collision_rear",
                        "collision_lateral",
                        "fault",
                        "offroad",
                    )
                },
            )
        )
    stamps = np.array([v["ts"] for v in target], dtype=np.int64)
    require(
        stamps.size == clock.nodes
        and stamps[-1] == clock.last
        and np.all(np.diff(stamps) == 100000),
        "common clock",
    )
    protocol = read(R / "step_A/protocol.json")
    actor = [
        dict(id=k, static=bool(a.is_static), label=str(a.label_class))
        for k, a in objects.items()
    ]
    snapshots = []
    diagnostic, near, _, _ = geometry.measure(
        sim, target, actor, protocol, snapshots=snapshots
    )
    require(
        diagnostic["object_frame_mismatches"]
        == diagnostic["direction_mismatches"]
        == 0,
        "contact geometry",
    )
    meta = next(messages(raw["asl"])).rollout_metadata
    off = pose_from_grpc(meta.transform_ego_coords_rig_to_aabb)
    ego = sim.actor_trajectories["EGO"]
    gt = sim.ego_recorded_ground_truth_trajectory
    box = ego.interpolate_to_timestamps(stamps.astype(np.uint64))
    rear = ego.transform(off.inverse(), is_relative=True).interpolate_to_timestamps(
        stamps.astype(np.uint64)
    )
    ref = gt.interpolate_to_timestamps(stamps.astype(np.uint64))
    x = dict(
        t_us=stamps,
        rig=rear.positions,
        rig_q=rear.quaternions,
        box=box.positions,
        gt=ref.positions,
        gt_q=ref.quaternions,
        gt_line=gt.positions,
        origin_us=stamps[:-1],
        grid_us=stamps[:-1, None] + np.arange(65) * 100000,
    )
    mot, trace = metrics.motion(x, protocol)
    result, _ = event_qc.analyze(
        target,
        snapshots,
        near,
        mot["travel_m"] / 1000,
        diagnostic["threshold_s"],
        diagnostic["ttc_cap_s"],
        complete=True,
    )
    rec, _ = parsed(job)
    # A pilot scores ground-truth-corrected box-centre plans. Downstream controls
    # may use a different index from the raw Edge return in C and B.
    selected = []
    candidates = []
    gap = 0.0
    for i, row in enumerate(seq[:-1]):
        now = int(row["t0_us"])
        step = rec[now]
        active = step["ctrl"]
        est = step["sensed"][0]
        actual = pose_from_grpc(active.state.pose)
        ctrl = (
            trajectory_from_grpc(active.planned_trajectory_in_rig)
            .transform(actual)
            .transform(off, is_relative=True)
        )
        cand = []
        for msg in step["response"].debug_info.sampled_trajectories:
            tr = (
                trajectory_from_grpc(msg)
                .transform(est.inverse())
                .transform(actual)
                .transform(off, is_relative=True)
            )
            np.testing.assert_array_equal(tr.timestamps_us, x["grid_us"][i])
            cand.append(tr.positions)
        gap = max(
            gap,
            float(
                np.linalg.norm(cand[int(row["sent"])] - ctrl.positions, axis=1).max()
            ),
        )
        selected.append(ctrl)
        candidates.append(cand)
    require(gap < 0.001, "MPC and candidate box frame")
    x.update(
        a=np.stack([z.positions for z in selected]),
        a_q=np.stack([z.quaternions for z in selected]),
        plans=np.asarray(candidates),
    )
    plans, plan_steps = metrics.plans(x)
    dest = X / "additional" / label
    dest.mkdir(parents=True, exist_ok=True)
    data = []
    for i, (e, p, m) in enumerate(zip(events, near, trace, strict=True)):
        u = dict(step=i, t0_us=e["ts"], in_score=e["in_score"])
        data.append(key | u | p | m)
    write(dest / "proximity.csv", data)
    write(
        dest / "ttc.csv",
        [
            key
            | dict(stage=k, cap_s=result["cap_s"], threshold_s=result["threshold_s"])
            | v
            for k, v in result["ttc"].items()
        ],
    )
    write(dest / "matched_windows.csv", [key | z for z in plans["matched_windows"]])
    write(
        dest / "plan_errors.csv",
        [
            key | dict(step=i, t0_us=s["t_us"], sent=seq[i]["sent"]) | s
            for i, s in enumerate(plan_steps)
        ],
    )
    info = (
        key
        | result["rollout"]
        | dict(
            contact_episodes=result["pair_episodes"]["total"],
            fault_at_onset=result["pair_episodes"]["at_onset"],
            fault_ever=result["pair_episodes"]["ever"],
            any_or_off_blocks=result["collision_or_offroad_time_blocks"]["total"],
            fault_or_off_blocks=result["collision_or_offroad_time_blocks"]["ever"],
            plan_mpc_max_m=gap,
            pet="NA_no_verified_zone",
            light_and_stop_rules="NA_no_verified_binding",
        )
    )
    info.update(
        {k: v for k, v in diagnostic.items() if not isinstance(v, (dict, list))}
    )
    info.update({k: v for k, v in mot.items() if not isinstance(v, (dict, list))})
    write(dest / "exposure.csv", [info])
    save(
        dest / "additional.json",
        dict(geometry=diagnostic, motion=mot, plan=plans, events=result),
    )
    print(
        label,
        "contact/ever",
        info["contact_episodes"],
        info["fault_ever"],
        "TTC",
        info["min_ttc_xy_s"],
        "matched",
        plans["matched_windows"][0]["matched_n"],
    )


def combine():
    data = defaultdict(list)
    for sess in rows(O / "clocks.csv"):
        lab = sess["label"]
        dest = X / "additional" / lab
        plans = rows(dest / "plan_errors.csv")
        for window in rows(dest / "matched_windows.csv"):
            h = round(float(window["horizon_s"]) * 10)
            for stat in ("ADE", "FDE"):
                for sample in ("all", "matched"):
                    n = int(window[sample + "_n"])
                    values = [row[f"{stat}_m_{h}"] for row in plans[:n]]
                    # A's per-decision errors and mean reductions are float32.
                    mean = np.asarray(values, dtype=np.float32).mean()
                    require(
                        float(mean) == float(window[f"{sample}_{stat}_m"]),
                        (lab, sample, stat, h),
                    )
        for p in dest.glob("*.csv"):
            data[p.stem].extend(rows(p))
        out = O / "tests" / lab
        out.mkdir(parents=True, exist_ok=True)
        save(out / "additional.json", read(dest / "additional.json"))
    require(
        len(data["ttc"]) == len(data["matched_windows"]) == 64, "additional diagnostics"
    )
    for name, table in data.items():
        write(O / (name + ".csv"), table)


if __name__ == "__main__":
    if sys.argv[1:] == ["combine"]:
        combine()
    else:
        for label in sys.argv[1:]:
            inspect(label)
