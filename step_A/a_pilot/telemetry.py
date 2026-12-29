"""Reconcile each side channel against the published poses and the ASL clock."""
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .common import readj, require, table


def latency(values):
    q=np.asarray([v for v in values if v is not None],float)
    require(np.isfinite(q).all() and (q>=0).all(),"Invalid latency")
    if not len(q):
        return dict(n=0,p50=None,p95=None,p99=None)
    p=np.percentile(q,[50,95,99])
    return dict(n=len(q),p50=p[0],p95=p[1],p99=p[2],mean=q.mean(),max=q.max(),sum=q.sum())


def records(folder,kind):
    result={}
    for p in (sorted(Path(folder).glob(kind+"-*.jsonl")) if folder else []):
        for line in p.read_text().splitlines():
            r=json.loads(line)
            t=int(r["t0_us"])
            require(t not in result,"Duplicate attempts at one time. Inspect retries.")
            result[t]=r
    return result


def quat_error(a,b):
    """Maximum angular error, treating quaternion sign as immaterial."""
    a,b=np.asarray(a,float),np.asarray(b,float)
    require(a.shape==b.shape and a.shape[-1]==4,"Rotation array mismatch")
    for x in (a,b):
        require(np.all(np.abs(np.linalg.norm(x,axis=-1)-1)<.005),"Bad rotation norm")
    unit=lambda x:x/np.linalg.norm(x,axis=-1,keepdims=True)
    dot=np.sum(unit(a)*unit(b),axis=-1)
    return float(np.max(2*np.arccos(np.clip(abs(dot),0,1))))


def rotation_error(rot,wire):
    from alpasim_utils.geometry import Pose
    # Reproduce the original float32 matrix -> native quaternion conversion.
    se3=np.tile(np.eye(4,dtype=np.float32),(6*64,1,1))
    se3[:,:3,:3]=rot.reshape(-1,3,3)
    q=np.asarray([Pose.from_se3(m).quat for m in se3]).reshape(6,64,4)
    return quat_error(q,wire)


def expected_images(t,ends):
    # Audited Edge CAMERA_NAME_TO_INDEX order with rear_tele (index 4) removed.
    names=("camera_cross_left_120fov","camera_front_wide_120fov","camera_cross_right_120fov",
           "camera_rear_left_70fov","camera_rear_right_70fov","camera_front_tele_30fov")
    frames=[]
    for camera in names:
        times=ends[camera]
        offsets=(-20,-10,-5,-1,0) if camera.startswith("camera_front_") else (-10,-1,0)
        for step in offsets:
            target=t+100000*step
            i=bisect_right(times,target)-1
            require(i>=0 and target-times[i]<=100000,"Missing eligible exposure")
            frames.append((camera,times[i]))
    return frames


def trace_summary(folder,x,available,outdir=None, *, terminal_us=None):
    all_t=set(map(int,x["origin_us"]))
    out={"n_decisions":len(all_t),"sidecar_present":bool(folder)}
    samples={}
    warm={}
    for kind in ("model","driver_rpc","driver_service","controller_rpc"):
        series=records(folder,kind)
        if terminal_us is not None and kind != "controller_rpc":
            require(terminal_us in series, "Missing terminal telemetry")
            del series[terminal_us]
        if kind=="controller_rpc":
            warm={k:v for k,v in series.items() if k<min(all_t)}
            series={k:v for k,v in series.items() if k>=min(all_t)}
        require(set(series)<=all_t,"Unexpected telemetry clock")
        samples[kind]=series
        times=[z["model_ms" if kind=="model" else "ms"] for z in series.values()]
        out[kind+"_ms"]=latency(times)
        if kind!="model":
            out[kind+"_timeouts"]=sum(bool(z["timeout"]) for z in series.values()) if series else None
            out[kind+"_fallbacks"]=sum(bool(z["fallback"]) for z in series.values()) if series else None
            out[kind+"_errors"]=sum(bool(z.get("error")) for z in series.values()) if series else None
            out[kind+"_over100_share"]=sum(t>100 for t in times)/len(times) if times else None
    out["warmup_controller_ms"]=latency(z["ms"] for z in warm.values())
    out["warmup_controller_failures"]=sum(bool(z["timeout"] or z["fallback"] or z["error"])
                                            for z in warm.values()) if warm else None
    generated=samples["model"]
    out["gpu_ms"]=latency(v["gpu_ms"] for v in generated.values())
    out["sdk_write_ms"]=latency(v["save_ms"] for v in generated.values())
    out["peak_allocated_gib"]=max((v["peak_bytes"]/2**30 for v in generated.values()
                                   if v["peak_bytes"] is not None),default=None)
    out["same_stream_calls"]=sum(r.get("stream_same") is True for r in generated.values())
    out["default_stream_calls"]=sum(r.get("stream_id")==0 for r in generated.values())
    out["output_dtypes"]=sorted({"/".join(v["original_dtypes"]) for v in generated.values()})
    out["gpu_wall_abs_delta_ms"]=latency(abs(v["gpu_ms"]-v["model_ms"]) for v in generated.values()
                                        if v["gpu_ms"] is not None)
    ends=defaultdict(list)
    stamps={}
    for row in available:
        key=(str(row["camera_id"]),int(row["end_us"]))
        require(key not in stamps,"Ambiguous exposure")
        stamps[key]=int(row["start_us"])
        ends[key[0]].append(key[1])
    for seq in ends.values():
        seq.sort()
    checked=0
    images=[]
    compare=[]
    detailed="wire_q" in x and outdir is not None
    if detailed:
        native=readj(outdir/"run-native.json")
        seed=int(native["seed"])
    rng_count=0
    for i,time_us in enumerate(x["origin_us"]):
        t=int(time_us)
        if t not in generated:
            continue
        rec=generated[t]
        require(rec["index"]==x["a_idx"][i] and 0<=rec["index"]<6,"SDK selected index mismatch")
        with np.load(Path(folder)/f"sdk_{t}.npz",allow_pickle=False) as f:
            require(f["xyz"].shape==(6,64,3) and f["rot"].shape==(6,64,3,3),"SDK readback shape")
            require(np.isfinite(f["xyz"]).all() and np.isfinite(f["rot"]).all(),"Corrupt SDK sample")
            require(f["image_us"].shape==f["camera_ids"].shape==(22,),"Wrong camera history count")
            pairs=[(str(a),int(b)) for a,b in zip(f["camera_ids"],f["image_us"])]
            require(all(pair in stamps and pair[1]<=t for pair in pairs),
                    "SDK input not a completed ASL exposure")
            if "wire_rig" in x:
                errors=np.linalg.norm(f["xyz"]-x["wire_rig"][i],axis=-1)
                require(errors.max()<1e-3,"SDK to ASL candidate order/coordinate mismatch")
            if detailed:
                require(pairs==expected_images(t,ends),"Unexpected SDK image order or frame")
                images.extend(dict(decision=i,t_us=t,slot=j,camera_id=c,start_us=stamps[c,e],end_us=e)
                              for j,(c,e) in enumerate(pairs))
                require(rec["inference_count"]==i and rec["seed"]==seed+i and
                        rec["deterministic"] is False and rec["fallback"] is False,
                        "Unexpected seed policy, count or fallback")
                require(all(f[k].size and f[k].dtype==np.uint8 for k in ("cpu_rng","cuda_rng")),
                        "Missing RNG snapshot")
                rng_count+=1
                require(rec["previous_id"]==(int(x["origin_us"][i-1]) if i else None),
                        "Wrong previous plan link")
                previous_error=previous_angle=None
                if i:
                    require(np.array_equal(f["previous_t"],x["grid_us"][i-1,1:]),"Previous plan times")
                    previous_error=np.max(np.linalg.norm(f["previous_xyz"]-x["wire_a"][i-1],axis=-1))
                    previous_angle=quat_error(f["previous_q"],x["wire_a_q"][i-1])
                    require(previous_error<1e-3 and previous_angle<1e-3,"Previous published plan changed")
                else:
                    require("previous_t" not in f,"Unexpected plan before handover")
                angle=rotation_error(f["rot"],x["wire_q"][i])
                require(angle<1e-3,"SDK rotation differs from ASL")
                compare.append(dict(decision=i,t_us=t,index=rec["index"],max_position_m=errors.max(),
                    max_rotation_rad=angle,selected_position_m=errors[rec["index"]].max(),
                    previous_position_m=previous_error,previous_angle_rad=previous_angle))
        checked+=1
    out["sdk_readbacks"]=checked
    out["rng_snapshots"]=rng_count
    out["matched_exposures"]=len(images)
    out["previous_plans_checked"]=max(len(compare)-1,0)
    if compare:
        table(outdir/"sdk-inputs.csv",images)
        table(outdir/"sdk-published.csv",compare)
        for key in ("max_position_m","max_rotation_rad","selected_position_m",
                    "previous_position_m","previous_angle_rad"):
            out["sdk_"+key]=max((r[key] for r in compare if r[key] is not None),default=None)
    out["instrumented"]=all(set(q)==all_t for q in samples.values()) and (
          out["gpu_ms"]["n"]==len(all_t) and out["peak_allocated_gib"] is not None
          and checked==len(all_t) and "wire_rig" in x)
    if detailed:
        model_pids={p.stem.split("-")[-1] for p in Path(folder).glob("model-*.jsonl")} if folder else set()
        driver_pids={p.stem.split("-")[-1] for p in Path(folder).glob("driver_service-*.jsonl")} if folder else set()
        out["model_clock_nested_in_service"]=bool(
            model_pids==driver_pids and len(model_pids)==1 and set(generated)==all_t and
            set(samples["driver_service"])==all_t and all(
                samples["driver_service"][t]["start_ns"]<=r["model_start_ns"]<
                r["model_end_ns"]<=samples["driver_service"][t]["end_ns"]
                for t,r in generated.items()))
        out["warmup_clock_ok"]=sorted(warm)==list(range(min(all_t)-native["forced_us"],min(all_t),native["dt_us"]))
        out["instrumented"] &= (out["warmup_clock_ok"] and out["model_clock_nested_in_service"] and rng_count==len(all_t) and
            out["same_stream_calls"]==len(all_t) and len(images)==22*len(all_t) and
            all(not row["error"] and not row["timeout"] and row["end_ns"]>=row["start_ns"]
                for k,v in samples.items() if k!="model" for row in v.values()))
    return out
