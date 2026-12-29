"""Join independently replayed episodes. No outcome-dependent censoring or scene replacement."""

import sys

from scipy.spatial.transform import Rotation

from .local import (
    DT_US,
    RUNS,
    F,
    G,
    P,
    Path,
    a_job,
    config,
    layout,
    load,
    np,
    os,
    read,
    require,
    rows,
    save,
    sha,
    write,
)
from .validate import (
    digest,
    indexed,
    job_for,
    lines,
    parsed,
    ref_errors,
    trajectory_from_grpc,
)

X = Path(os.environ["X"])
ALL = ["A-" + r for r in (*RUNS, "R1")] + ["shadow-S2"] + ["C-" + r for r in RUNS]
ROLES = {
    "S1c": "ordinary",
    "S2": "lead slowdown",
    "R1": "S2 repeat",
    "S3": "ordinary",
    "S4": "rear approach",
    "S5": "near road boundary",
}
SESSIONS = (
    "asset_sha256",
    "model_revision",
    "model",
    "image_id",
    "container_images",
    "driver_config",
    "traffic_mode",
    "active_source",
    "log_clip_id",
    "seed_policy",
    "control_model",
    "driver_instrumentation",
    "versions",
    "sensor_config",
    "ego_aabb",
    "rig_to_box",
    "asset_version",
    "clock",
)


def ledger(job):
    (p,) = (job / "native/controller").glob("alpasim_controller_*.csv")
    return {int(z["timestamp_us"]): z for z in rows(p)}


def stream(job, stem):
    (path,) = (job / "trace").glob(stem + "-*.jsonl")
    return indexed(lines(path))


def peak_stats(cost, name, values):
    ms = np.asarray(values, dtype=float)
    require(np.isfinite(ms).all() and len(ms) > 0, name)
    for q in (50, 95):
        cost[f"{name}_p{q}_ms"] = float(np.percentile(ms, q))
    cost[f"{name}_sum_s"] = float(ms.sum() / 1000)
    cost[f"{name}_over_100ms"] = int((ms > 100).sum())


def costs(data, job, choices, controls, raw, models, driver, rpc):
    n = len(choices) - 1
    a = data["group"] == "A"
    t = int(choices[0]["t0_us"])
    end = int(choices[-1]["t0_us"])
    stamps = list(range(t, end, DT_US))
    require(
        n == len(stamps)
        and models.keys() == driver.keys()
        and all(
            not z["timeout"] and not z["error"] and not z["fallback"]
            for z in [*driver.values(), *rpc.values()]
        ),
        "RPC",
    )
    gpu = np.loadtxt(job / "gpu.csv", delimiter=",")
    logs = rows(job / "occupancy.csv")
    ev = read(job / "trace/evidence.json")
    row = dict(
        label=data["label"],
        run=data["run"],
        group=data["group"],
        session=data["session"],
        intervals=n,
        raw_calls=len(driver),
        raw_ctrl_calls=len(rpc),
        warmup_controls=sum(k < t for k in rpc),
        compose_s=ev["compose_wall_s"],
        launcher_s=read(job / "finished.json")["wall_s"] if not a else None,
        native_dir_MB=sum(
            f.stat().st_size for f in (job / "native").rglob("*") if f.is_file() and not f.is_symlink()
        )
        / 1e6,
        job_MB=sum(f.stat().st_size for f in job.rglob("*") if f.is_file() and not f.is_symlink())
        / 1e6,
        gpu=ev["gpu"]["name"],
        gpu_samples=len(gpu),
        gpu_used_peak_MiB=gpu[:, 0].max(),
        gpu_busy_mean_pct=gpu[:, 1].mean(),
        gpu_external_max_MiB=max(float(z["external_mib"]) for z in logs),
        gpu_unresolved=max(int(z["unresolved"]) for z in logs),
        driver_peak_MiB=max(z["peak_bytes"] for z in models.values()) / 2**20,
        terminal_driver_ms=driver[end]["ms"],
        all_driver_s=sum(z["ms"] for z in driver.values()) / 1e3,
        all_ctrl_s=sum(z["ms"] for z in rpc.values()) / 1e3,
        warmup_ctrl_s=sum(z["ms"] for k, z in rpc.items() if k < t) / 1e3,
    )
    peak_stats(row, "model", [models[k]["model_ms"] for k in stamps])
    peak_stats(row, "driver", [driver[k]["ms"] for k in stamps])
    peak_stats(row, "ctrl_rpc", [rpc[k]["ms"] for k in stamps])
    peak_stats(
        row, "request_to_cmd", [(rpc[k]["end_ns"] - driver[k]["start_ns"]) / 1e6 for k in stamps]
    )
    peak_stats(
        row,
        "drive_cycle",
        [(driver[k + DT_US]["start_ns"] - driver[k]["start_ns"]) / 1e6 for k in stamps],
    )
    if not a:
        setup = read(job / "live/start.json")
        row.update(
            setup_ms=setup["setup_ns"] / 1e6,
            runtime_peak_at_decision_MiB=max(float(x["rss_kib"]) for x in choices) / 1024,
            terminal_select_ms=choices[-1]["query_score_ms"],
            terminal_hook_ms=choices[-1]["hook_ms"],
        )
        for field in ("query_score", "hook"):
            peak_stats(row, field, [x[field + "_ms"] for x in choices[:-1]])
        for field in ("issue", "solve", "controller"):
            peak_stats(row, field, [x[field + "_ms"] for x in controls[:-1]])
    return row


def historical(r, job, session, n):
    ref = load(F / "cache" / (r + ".npz"))
    d = F / "result"
    idx = np.flatnonzero(load(d / "inputs.npz")["run"] == r)
    layers = load(F / "cache/layers.npz")
    state = ledger(job)
    rec, _ = parsed(job)
    decisions = rows(d / "replay/decisions.csv")
    candidates = rows(d / "replay/candidates.csv")
    signals = rows(d / "states_routes.csv")
    choices = []
    controls = []
    scores = []
    for i, j in enumerate(idx[:n]):
        row = decisions[j]
        w = signals[j]
        t = int(row["t0_us"])
        key = dict(group="A", run=r, session=session, step=i, t0_us=t)
        last = i == n - 1
        require(
            row["run"] == r == w["run"]
            and i == int(w["step"]) == int(row["step"])
            and t == ref["ts"][i]
            and row["scored"] == "1",
            "historical key",
        )
        edge = int(row["edge_idx"])
        winner = int(row["winner"])
        cand = candidates[6 * j : 6 * j + 6]
        pred = rec[t]["response"]
        require(pred.debug_info.sampled_trajectories[edge] == pred.trajectory, "historical edge")
        for k, c in enumerate(cand):
            require(k == int(c["idx"]) and int(c["t0_us"]) == t, "score join")
            z = key | dict(
                k=k,
                edge=int(k == edge),
                win=int(k == winner),
                issued=int(k == edge and not last),
                S=c["S"],
                Q=c["Q"],
                F=bool(int(c["F"])),
                V=c["V"],
                safety=c["safety"],
                progress=c["progress_term"],
                comfort=c["comfort"],
                advance=c["advance"],
                first_c=c["first_c"],
                first_r=c["first_r"],
                outside_proxy=int(layers["suspect_outside"][j, k].any()),
            )
            for field in ("obs", "road", "box_o", "box_r"):
                minimum = layers[field][j, k].min()
                z[field + "_min"] = minimum
                z[field + "_raw"] = int(minimum == 0)
                if field in ("obs", "road"):
                    z[field + "_halo"] = int(minimum <= 0.5)
            scores.append(z)
        picks = scores[-6:]
        rig = ref["rig"][i]
        choices.append(
            key
            | dict(
                terminal=last,
                edge=edge,
                winner=winner,
                sent=None if last else edge,
                first=t + DT_US,
                last=t + 64 * DT_US,
                progress_ok=bool(int(row["prog_ok"])),
                p_ref=row["p_ref"] or None,
                edge_hash=digest(pred.trajectory),
                proposal_hash=digest(pred.trajectory),
                v0=w["velocity"],
                delta0=w["delta"],
                a0=w["ax"],
                route_n=w["finite_waypoints"],
                issues=w["individual_issues"],
                x=rig[0],
                y=rig[1],
                z=rig[2],
                qx=rig[3],
                qy=rig[4],
                qz=rig[5],
                qw=rig[6],
                all_risky=int(all(v["obs_halo"] or v["road_halo"] for v in picks)),
                **{f"S{k}": picks[k]["S"] for k in range(6)},
            )
        )
        if last:
            controls.append(key | dict(terminal=True))
            continue
        c = rec[t]["ctrl"]
        tr = trajectory_from_grpc(c.planned_trajectory_in_rig)
        pos = ref["xyz"][i, edge]
        rot = ref["rot"][i, edge]
        err, ang = ref_errors(tr.positions[1:], tr.quaternions[1:], pos, Rotation.from_matrix(rot))
        require(
            max(err, ang) < 0.001 and np.array_equal(tr.timestamps_us, t + DT_US * np.arange(65)),
            "A actual physical reference",
        )
        b = state[t + DT_US]
        nxt = ref["rig"][i + 1]
        delta = Rotation.from_quat(rig[3:]).inv().apply(nxt[:3] - rig[:3]) - pos[0]
        controls.append(
            key
            | dict(
                terminal=False,
                sent=edge,
                reference_hash=digest(c.planned_trajectory_in_rig),
                req_vs_sdk_m=err,
                req_vs_sdk_rad=ang,
                steer=b["u_steering_angle"],
                act=b["u_longitudinal_actuation"],
                steer_state=b["front_steering_angle"],
                acceleration=b["acceleration"],
                next_vx=b["vx"],
                next_x=nxt[0],
                next_y=nxt[1],
                next_z=nxt[2],
                failed=rec[t + DT_US]["end"].solver_stats.failed_solve_count,
                first_track_xy_m=np.linalg.norm(delta[:2]),
            )
        )
    return choices, controls, scores


def driving(ctrl, q):
    v = np.array([float(z["next_vx"]) for z in ctrl])
    accel = np.array([float(z["acceleration"]) for z in ctrl])
    steer = np.array([float(z["steer_state"]) for z in ctrl])
    track = np.array([float(z["first_track_xy_m"]) for z in ctrl])
    xyz = np.array([[z[k] for k in ("x", "y", "z")] for z in q], float)
    return dict(
        driven_xy_m=np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1).sum(),
        v_mean_mps=v.mean(),
        v_last_mps=v[-1],
        a_rms_mps2=np.sqrt(np.mean(accel**2)),
        a_absmax_mps2=np.max(abs(accel)),
        jerk_rms_mps3=np.sqrt(np.mean((np.diff(accel) * 10) ** 2)),
        steer_rate_rms_rad_s=np.sqrt(np.mean((np.diff(steer) * 10) ** 2)),
        tracking_rmse_m=np.sqrt((track**2).mean()),
        tracking_p95_m=np.percentile(track, 95),
        mpc_failed=sum(int(z["failed"]) for z in ctrl),
    )


def readback(label):
    mode, r = label.split("-")
    a = mode == "A"
    job = a_job(r) if a else job_for(label)
    d = X / "eval" / label
    result = read(d / "result.json")
    raw = layout(job / "native")
    s = read(G / "history" / (r + ".json"))
    sess = result["session"]
    require(
        result["first_eval_us"] == s["first"]
        and result["evaluation_end_us"] == s["last"]
        and result["eval_nodes"] == s["nodes"],
        "evaluation clock",
    )
    if a:
        q, ctrl, scores = historical(r, job, sess, s["nodes"])
    else:
        path = P / "reviews" / label
        gate = read(path / "gate.json")
        require(
            gate["status"] == "PASS" and gate["session"] == sess and gate["nodes"] == s["nodes"],
            "live gate",
        )
        q, ctrl, scores = [rows(path / (file + ".csv")) for file in ["choices", "controls", "scores"]]
    models, driver, rpc = [stream(job, name) for name in ("model", "driver_rpc", "controller_rpc")]
    evidence = read(job / "trace/evidence.json")
    old = read(a_job(r) / "trace/evidence.json")
    diff = [k for k in SESSIONS if old[k] != evidence[k]]
    require(not diff, ("A/native evidence", diff))
    require(evidence["asl_sha256"] == sha(raw["asl"]), "signed source")
    old_cfg = config(a_job(r) / "native/generated-user-config-0.yaml")
    new_cfg = config(job / "native/generated-user-config-0.yaml")
    allowed = {"max_rollout_retries"}
    require(
        {k: v for k, v in new_cfg.items() if k not in allowed}
        == {k: v for k, v in old_cfg.items() if k not in allowed},
        "simulation config",
    )
    geom = rows(X / "geom" / (label + ".csv"))
    n = len(q)
    require(n == s["nodes"] == len(ctrl) and 6 * n == len(scores) == len(geom), "row counts")
    for v, z in zip(scores, geom, strict=True):
        require(
            all(str(v[k]) == z[k] for k in ("session", "run", "step", "group", "t0_us", "k")),
            "native geometry join",
        )
        v.update(native_collision=z["native_collision"], native_offroad=z["native_offroad"])
    for i, (x, y) in enumerate(zip(q, ctrl, strict=True)):
        t = int(x["t0_us"])
        m = models[t]
        terminal = i == n - 1
        require(
            s["first"] + DT_US * i == t == int(y["t0_us"])
            and int(m["index"]) == int(x["edge"])
            and not m["fallback"],
            "clock",
        )
        require(m["seed"] == evidence["seed_policy"]["random_seed"] + i, "inference seed")
        x.update(
            model_end_ns=m["model_end_ns"],
            model_ms=m["model_ms"],
            gpu_ms=m["gpu_ms"],
            driver_start_ns=driver[t]["start_ns"],
            driver_end_ns=driver[t]["end_ns"],
            driver_ms=driver[t]["ms"],
            seed=m["seed"],
            sdk_sha256=sha(job / "trace" / f"sdk_{t}.npz"),
        )
        if not terminal:
            y.update(
                rpc_start_ns=rpc[t]["start_ns"], rpc_end_ns=rpc[t]["end_ns"], ctrl_rpc_ms=rpc[t]["ms"]
            )
            if not a:
                require(
                    m["model_end_ns"]
                    <= driver[t]["end_ns"]
                    <= int(x["input_ns"])
                    <= int(x["frozen_ns"])
                    <= int(y["send_ns"])
                    <= int(y["enter_ns"]),
                    "causal evidence",
                )
    cost = costs(result, job, q, ctrl, raw, models, driver, rpc)
    result.update(driving(ctrl[:-1], q))
    result.update(
        proposed_switch=sum(int(z["edge"]) != int(z["winner"]) for z in q[:-1]),
        issued_switch=sum(int(z["edge"]) != int(z["sent"]) for z in q[:-1]),
        progress_na_controls=sum(str(z["progress_ok"]) == "False" for z in q[:-1]),
        progress_na_nodes=sum(str(z["progress_ok"]) == "False" for z in q),
        all_risky=sum(int(z["all_risky"]) for z in q[:-1]),
    )
    if not a:
        result.update(max_rig_A_m=gate["max_rig_A_m"], first_switch=gate["first_switch"])
    ident = dict(label=label, group=mode, run=r, session=sess)
    clock = ident | {
        k: s[k]
        for k in [
            "scene",
            "asset_sha",
            "clip",
            "scene_first",
            "render",
            "recording_last",
            "requested",
            "available",
            "forced",
            "first",
            "planned_last",
            "source_last",
            "last",
            "dt",
            "nodes",
            "intervals",
            "tail",
            "world_sha",
            "map_source",
            "surface",
            "objects",
            "static",
        ]
    }
    clock.update(
        planned_nodes=s["nodes"] + s["tail"],
        actual_requests=len(driver),
        actual_traffic_frames=len(driver) + int(a),
        actual_last_us=result["old_end_us"],
        queried_to_us=s["last"] + 64 * DT_US,
        evaluation_end_us=result["evaluation_end_us"],
        requested_seed=read(a_job(r) / "attempt.json")["task"]["requested_seed"],
        actual_seed=evidence["seed_policy"]["random_seed"],
        paired_seed=evidence["seed_policy"] == old["seed_policy"],
    )
    cover = ident | {
        k: clock[k]
        for k in (
            "scene",
            "nodes",
            "intervals",
            "tail",
            "actual_requests",
            "actual_traffic_frames",
            "actual_last_us",
            "evaluation_end_us",
        )
    }
    cover.update(
        in_primary=int(r != "R1" and mode != "shadow"),
        executed_s=(s["last"] - s["first"]) / 1e6,
        actual_tail_nodes=len(driver) - s["nodes"],
        scores=len(scores),
        effective_intervals=n - 1,
        internal_score_nodes=result["internal_nodes"],
        first_scoring_stop=result["score_end_us"],
        any_collision_us=result["collision_any_us"],
        first_offroad_us=result["offroad_us"],
        first_corridor_us=result["left_corridor_laterally_us"],
        technical_missing=0,
        no_horizon=0,
        zero_driving=0,
        map_unknown_nodes=0,
        navigation_insufficient_nodes=result["progress_na_nodes"],
        all_risk_intervals=result["all_risky"],
        solver_failures=result["mpc_failed"],
        outcome="event"
        if result["collision_any"] or result["offroad"] or result["left_corridor_laterally"]
        else "completed",
    )
    dest = X / "tables" / label
    dest.mkdir(parents=True, exist_ok=True)
    for name, rs in [
        ("choices", q),
        ("controls", ctrl),
        ("scores", scores),
        ("diagnostics", geom),
        ("events", [ident | z for z in rows(d / "times.csv")]),
    ]:
        write(dest / (name + ".csv"), rs)
    save(dest / "summary.json", dict(cost=cost, result=result, clock=clock, coverage=cover))
    print(label, cover["outcome"], n, result["issued_switch"], flush=True)


if __name__ == "__main__":
    for label in sys.argv[1:]:
        readback(label)
