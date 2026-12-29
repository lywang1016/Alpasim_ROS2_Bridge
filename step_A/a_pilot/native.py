"""Thin adapter for the audited O checkout. Imports native packages only on demand."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from .common import one, require, savej, table
from .score import evaluate_official


def messages(path):
    from alpasim_grpc.v0.logging_pb2 import LogEntry
    with Path(path).open("rb") as f:
        while tag := f.read(4):
            require(len(tag) == 4, "Short ASL length prefix")
            n, = struct.unpack(">L", tag)
            require(0 < n <= 512*1024*1024, "Unexpected ASL record size")
            blob = f.read(n)
            require(len(blob) == n, "Short ASL message")
            yield LogEntry.FromString(blob)


def layout(run):
    root = Path(run).resolve(strict=True)
    def check(p):
        require(p.is_file() and p.stat().st_size, f"Missing or empty: {p}")
        return p
    asl = one(root.glob("rollouts/*/*/rollout.asl"), "rollout.asl")
    return {k:check(p) for k,p in dict(asl=asl, parquet=asl.with_name("metrics.parquet"),
           summary=root/"aggregate/results-summary.json", config=root/"eval-config.yaml",
           manifest=root/"scene-manifest.yaml", controller=root/"controller-config.yaml",
           driver=root/"driver-config.yaml").items()}


def official(files, out, expected, **deps):
    import yaml
    summary = json.loads(files["summary"].read_text())
    # Keep the untouched native summary (including all native fields) in the private output.
    import shutil
    shutil.copyfile(files["summary"], out/"official-original.json")
    cfg = yaml.safe_load(files["config"].read_text())
    if "read_rows" in deps:
        stream = deps["read_rows"](files["parquet"])
    else:
        import polars as pl
        stream = pl.read_parquet(files["parquet"]).iter_rows(named=True)
    report, rows = evaluate_official(stream, summary, cfg, expected)
    table(out/"windows.csv", rows)
    savej(out/"official-check.json", report)
    return report, rows


def lookup_indices(raw):
    return [i for i,c in enumerate(raw.debug_info.sampled_trajectories) if c == raw.trajectory]


def payload_hash(m):
    return hashlib.sha256(m.SerializeToString(deterministic=True)).hexdigest()


def plan_signals(pos,quat):
    from .metrics import yaw
    dx=np.gradient(pos[...,:2],.1,axis=-2,edge_order=2)
    v=np.linalg.norm(dx,axis=-1)
    a=np.gradient(v,.1,axis=-1,edge_order=2)
    psi=np.unwrap(yaw(quat),axis=-1)
    omega=np.gradient(psi,.1,axis=-1,edge_order=2)
    k=np.divide(omega,v,out=np.full_like(omega,np.nan),where=v>.5)
    return v,a,k


def resolve_index(matches, recorded):
    """A repeated published candidate needs the measured SDK index to break the tie."""
    if recorded is not None:
        require(recorded in matches, "Recorded SDK index differs from published plan")
        return recorded
    return matches[0] if len(matches)==1 else -1


def read_world(files, asset, out, indices=None, *, terminal_us=None):
    from alpasim_utils.artifact import Artifact
    from eval.schema import EvalConfig
    from omegaconf import OmegaConf
    from eval.accumulator import EvalDataAccumulator
    from eval.data import SimulationResult
    from alpasim_utils.geometry import pose_from_grpc, trajectory_from_grpc, dynamic_state_to_array
    cfg = OmegaConf.merge(OmegaConf.structured(EvalConfig), OmegaConf.load(files["config"]))
    cfg.parse_unstructured_debug_info = False
    acc = EvalDataAccumulator(cfg=cfg)
    keep = {"driver_return","driver_request","controller_request","controller_return",
            "rollout_metadata","driver_session_request","driver_ego_trajectory"}
    logs = defaultdict(list)
    cam, cal, counts = [], set(), Counter()
    for msg in messages(files["asl"]):
        kind = msg.WhichOneof("log_entry")
        counts[kind] += 1
        if kind == "driver_camera_image":
            im = msg.driver_camera_image.camera_image
            cam.append(dict(camera_id=str(im.logical_id), start_us=int(im.frame_start_us),
                            end_us=int(im.frame_end_us), size_bytes=len(im.image_bytes)))
            continue
        if kind == "available_cameras_return":
            for c in msg.available_cameras_return.available_cameras:
                if {"intrinsics","rig_to_camera"}.issubset({k.name for k,_ in c.ListFields()}):
                    cal.add(str(c.logical_id))
        acc.handle_message(msg)
        if kind in keep:
            logs[kind].append(getattr(msg, kind))
    table(out/"camera-times.csv", cam, ["camera_id","start_us","end_us","size_bytes"])
    obj = Artifact(str(asset))
    inp = acc.build_scenario_eval_input(run_uuid="A_pilot", run_name="A_pilot", vec_map=obj.map)
    s = SimulationResult.from_scenario_input(inp,cfg)
    ego = s.actor_trajectories["EGO"]
    gt = s.ego_recorded_ground_truth_trajectory
    decisions = list(s.driver_responses.per_timestep_driver_responses)
    raw = logs["driver_return"]
    require(len(raw) == len(decisions) and len(raw) > 0, "ASL decision/return mismatch")
    if terminal_us is not None:
        require(decisions[-1].now_time_us == terminal_us == s.timestamps_us[-1],
                "Missing terminal diagnostic")
        decisions, raw = decisions[:-1], raw[:-1]
    t = np.asarray([p.now_time_us for p in decisions],dtype=np.int64)
    require(np.all(np.diff(t)>0), "Out-of-order driver decisions")
    req, ret = logs["controller_request"], logs["controller_return"]
    require(len(req) == len(ret), "Controller request/return count mismatch")
    from google.protobuf.json_format import MessageToDict
    controls, ctrl_idx = [], {}
    for i,(a,b) in enumerate(zip(req,ret)):
        old, end = int(a.state.timestamp_us), int(a.future_time_us)
        require(old not in ctrl_idx and end > old and int(b.states[-1].timestamp_us) == end,
                "Ambiguous controller request state or response clock")
        ctrl_idx[old] = i
        d = dynamic_state_to_array(b.states[-1].dynamic_state)
        dynamic=MessageToDict(b.states[-1].dynamic_state,preserving_proto_field_name=True)
        require(b.HasField("solver_stats"),"Missing solver telemetry")
        controls.append(dict(control_id=i, state_us=old, future_us=end,
              solve_count=int(b.solver_stats.solve_count),
              state_fields=json.dumps(dynamic,separators=(",",":")),
              coerced=int(a.coerce_dynamic_state), failed_solve_count=int(b.solver_stats.failed_solve_count),
              state_vector=json.dumps(np.asarray(d).reshape(-1).tolist())))
    from .controls import attach
    command_stats=attach(Path(files["config"]).parent,controls,t)
    table(out/"controls.csv", controls)
    b = inp.ego_coords_rig_to_aabb_center
    details, plans, quats, sel, selq, times, ids = [], [], [], [], [], [], []
    wire_rig,wire_q,wire_a,wire_a_q = [],[],[],[]
    issued, issued_q = [], []
    est = {int(p.timestamp_us):pose_from_grpc(p.pose) for h in logs["driver_ego_trajectory"]
           for p in h.trajectory.poses}
    for j,(d,dr) in enumerate(zip(decisions,raw)):
        now = int(t[j])
        require(now in ctrl_idx, "Missing controller request at decision")
        candidates = list(d.sampled_trajectories)
        original = dr.debug_info.sampled_trajectories
        require(len(candidates) == len(original) == 6, f"Unexpected K at {j}")
        active = d.selected_trajectory
        ctrl = req[ctrl_idx[now]]
        raw_a = trajectory_from_grpc(dr.trajectory)
        controller_plan = trajectory_from_grpc(ctrl.planned_trajectory_in_rig)
        expected = now + np.arange(65,dtype=np.int64)*100000
        for tr in [active,raw_a,controller_plan]+candidates:
            require(np.array_equal(tr.timestamps_us, expected), f"Plan time grid mismatch at {j}")
        match = lookup_indices(dr)
        idx = resolve_index(match,(indices or {}).get(now))
        ids.append(idx)
        if idx >= 0:
            require(np.allclose(candidates[idx].positions,active.positions,atol=1e-4,rtol=0),
                    "Raw and converted candidate order disagree")
        ref = est.get(now)
        inverse=(ref if ref is not None else raw_a.get_pose(0)).inverse()
        published=[trajectory_from_grpc(tr).transform(inverse) for tr in original]
        wire_rig.append([tr.positions[1:] for tr in published])
        wire_q.append([tr.quaternions[1:] for tr in published])
        wire_a.append(raw_a.positions[1:])
        wire_a_q.append(raw_a.quaternions[1:])
        err = None if ref is None else float(np.linalg.norm(
              raw_a.transform(ref.inverse()).positions-controller_plan.positions,axis=1).max())
        true = pose_from_grpc(ctrl.state.pose)
        control_box = controller_plan.transform(true).transform(b,is_relative=True)
        if terminal_us is not None:
            issued.append(control_box.positions)
            issued_q.append(control_box.quaternions)
        box_err = float(np.linalg.norm(control_box.positions-active.positions,axis=1).max())
        hashes = [payload_hash(x) for x in original]
        details.append(dict(decision=j,now_us=now,control_id=ctrl_idx[now],selected_index=idx,
              matches=len(match),a_hash=payload_hash(dr.trajectory),
              set_hash=hashlib.sha256("".join(hashes).encode()).hexdigest(),k_hashes="|".join(hashes),
              rig_max_error_m=err,box_max_error_m=box_err,query_us=int(d.time_query_us)))
        times.append(expected)
        plans.append([c.positions for c in candidates])
        quats.append([c.quaternions for c in candidates])
        sel.append(active.positions)
        selq.append(active.quaternions)
    table(out/"decisions.csv",details)
    ts=np.asarray(s.timestamps_us,dtype=np.int64)
    ts=ts[ts>=t[0]]
    def sample(tr, stamps):
        orig=np.asarray(tr.timestamps_us,dtype=np.int64)
        good=(stamps>=orig[0])&(stamps<=orig[-1])
        pos=np.full((len(stamps),3),np.nan)
        quat=np.full((len(stamps),4),np.nan)
        if np.any(good):
            sub=tr.interpolate_to_timestamps(stamps[good].astype(np.uint64))
            pos[good],quat[good]=sub.positions,sub.quaternions
        return pos,quat
    box,box_q = sample(ego,ts)
    rig,rig_q = sample(ego.transform(b.inverse(),is_relative=True),ts)
    gt_pos,gt_q = sample(gt,ts)
    data=dict(t_us=ts,origin_us=t,grid_us=np.asarray(times),plans=np.asarray(plans),
        plans_q=np.asarray(quats),a=np.asarray(sel),a_q=np.asarray(selq),a_idx=np.asarray(ids),
        wire_rig=np.asarray(wire_rig),wire_q=np.asarray(wire_q),wire_a=np.asarray(wire_a),
        wire_a_q=np.asarray(wire_a_q),box=box,box_q=box_q,rig=rig,rig_q=rig_q,gt=gt_pos,gt_q=gt_q,
        gt_line=np.asarray(gt.positions),gt_line_t=np.asarray(gt.timestamps_us,dtype=np.int64))
    if terminal_us is not None:
        require(t[-1] + 100000 == terminal_us and len(req) == ctrl_idx[int(t[0])] + len(t),
                "Unexpected final control")
        data.update(issued=np.asarray(issued), issued_q=np.asarray(issued_q))
    for key in ("box","box_q","rig","rig_q","plans","plans_q","a","a_q"):
        require(np.isfinite(data[key]).all(), f"Non-finite {key}")
    data["stored_world_mask"]=(data["grid_us"]>data["origin_us"][:,None]) & (data["grid_us"]<=ts[-1])
    data["plan_speed"],data["plan_accel"],data["plan_curvature"]=plan_signals(data["plans"],data["plans_q"])
    np.savez_compressed(out/"aligned.npz",**data)
    with np.load(out/"aligned.npz",allow_pickle=False) as f:
        require(all(np.array_equal(f[k],v,equal_nan=True) for k,v in data.items()), "NPZ readback failed")
    actors = {str(k):v for k,v in s.actor_trajectories.items() if k!="EGO"}
    offsets, pos, quat, times_actor, info = [0], [], [], [], []
    meta=one(logs["rollout_metadata"],"rollout metadata")
    step=int(meta.session_metadata.control_timestep_us)
    forced=int(meta.force_gt_duration)
    require(step==100000 and forced%step==0,"Unsupported native grid")
    dims={str(z.actor_id):[z.aabb.size_x,z.aabb.size_y,z.aabb.size_z]
          for z in meta.actor_definitions.actor_aabb}
    assets = obj.traffic_objects
    for name,tr in actors.items():
        times_actor.extend(tr.timestamps_us)
        pos.extend(tr.positions)
        quat.extend(tr.quaternions)
        offsets.append(len(pos))
        rec = assets.get(name)
        info.append(dict(id=name,aabb=dims.get(name),label=str(getattr(rec,"label_class","unknown")),
                         static=getattr(rec,"is_static",None),start=offsets[-2],stop=offsets[-1]))
    savej(out/"actor-index.json",info)
    np.savez_compressed(out/"actors.npz",t_us=np.asarray(times_actor,dtype=np.int64),
                        positions=np.asarray(pos,dtype=float).reshape(-1,3),
                        quaternions=np.asarray(quat,dtype=float).reshape(-1,4), offsets=offsets)
    cameras=Counter(x["camera_id"] for x in cam)
    times_cam={c:[m["start_us"] for m in cam if m["camera_id"]==c] for c in cameras}
    cam_ok=(len(cameras)==6 and set(cameras)==cal and len(set(cameras.values()))==1
        and all(m["size_bytes"]>0 and m["end_us"]>=m["start_us"] for m in cam)
        and all(x[0]<=t[0]-1900000 and x[-1]>=t[-1]-100000 and
                np.all(np.diff(x)==100000) for x in times_cam.values()))
    savej(out/"run-native.json",dict(versions={k.name:str(v.version_id) for k,v in meta.version_ids.ListFields()},
            dt_us=step,forced_us=forced,counts=dict(counts),camera_counts=dict(cameras),calibrated=sorted(cal),
            ego_dims=[inp.ego_aabb_x_m,inp.ego_aabb_y_m,inp.ego_aabb_z_m],
            rig_to_box=b.vec3,seed=str(logs["driver_session_request"][0].random_seed)))
    qc=dict(decisions=len(t),k=6,h=64,unique_matches=sum(r["matches"]==1 for r in details),
            selected_confirmed=sum(i>=0 for i in ids),measured_tie_breaks=sum(
                r["matches"]>1 and r["selected_index"]>=0 for r in details),
            selection_histogram=[ids.count(i) for i in range(6)],
            aabb_mapped=sum(x["aabb"] is not None for x in info),
            static_actors=sum(x["static"] is True for x in info),
            dynamic_actors=sum(x["static"] is False for x in info),
            unknown_actor_classes=sum(x["label"]=="unknown" for x in info),
            estimation_samples=len(est),command_stats=command_stats,
            max_rig_error_m=max((r["rig_max_error_m"] for r in details if r["rig_max_error_m"] is not None),default=None),
            max_box_error_m=max(r["box_max_error_m"] for r in details),
            coerced_prefix_and_handoff=[r["coerced"] for r in controls]==
                [int(r["state_us"]<=int(t[0])) for r in controls],
            expected_prefix=forced//step,prefix_controls=int(ctrl_idx[int(t[0])]),coerced_steps=sum(row["coerced"] for row in controls),
            calibrated_exposures=sum(r["camera_id"] in cal for r in cam),
            cameras=len(cameras),
            calibration_count=len(cal),camera_frames=len(cam),controls=len(controls),actors=len(actors),
            alignment_ok=all(x["rig_max_error_m"] is not None and
                         max(x["rig_max_error_m"],x["box_max_error_m"])<=1e-4 for x in details),
            camera_checks=bool(cam_ok),solver_failure_steps=sum(c["failed_solve_count"]>0 for c in controls),
            same_decision_grid=np.array_equal(t,ts[:-1]),gt_present=np.isfinite(gt_pos).all())
    return data,qc,s,cfg,info
