import csv
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile
import numpy as np
from . import __version__, native
from .common import savej, readj, table, digest, require, safe
from . import cache, metrics, geometry, telemetry, supplement, event_qc

VERSION = "0fceec9ebc917a7f910811b677739ddebbabba51"
PUBLIC_FILES=("review.md","summary.json","coverage.csv","checks.json","protocol.json")


def _git(repo, *args):
    r=subprocess.run(["git","--no-optional-locks","-C",str(repo),*args],
                     capture_output=True,text=True)
    return r.stdout.strip() if r.returncode==0 else "unknown"


def launch(manifest, root, adapter, parent, expected, code_root):
    """Local adapter receives manifest, asset path, target run, shared trace directory."""
    original=cache.ensure(manifest,root)
    require(expected>0, "Expected count excludes warm-up")
    adapter=Path(adapter).resolve(strict=True)
    require(adapter.is_file() and os.access(adapter,os.X_OK),"Native adapter required")
    parent=Path(parent).resolve()
    parent.mkdir(parents=True,exist_ok=False)
    trace=parent/"trace"
    trace.mkdir()
    run=parent/"native"
    env=os.environ.copy()
    env.update(A_TRACE_DIR=str(trace),A_USDZ_CACHE=str(Path(root).resolve()),
               A_EXPECTED_STEPS=str(expected),A_PILOT_CODE=str(code_root))
    start=time.perf_counter_ns()
    with (parent/"launch.log").open("xb") as f:
        code=subprocess.call([str(adapter), str(Path(manifest).resolve()), original["path"],
                    str(run),str(trace)],env=env,stdout=f,stderr=subprocess.STDOUT)
    savej(parent/"launch.json",dict(exit_code=code,wall_s=(time.perf_counter_ns()-start)/1e9,
          expected_driven_steps=expected,manifest_sha256=digest(manifest),adapter_sha256=digest(adapter),
          asset=original))
    require(code==0,"Native one-scene adapter failed. Inspect private launch.log")
    verified=native.layout(run)
    require(cache.manifest_id(verified["manifest"])==original["asset"],"Adapter chose another asset")
    require(digest(original["path"])==original["sha256"],"USDZ changed during run")
    return run,trace


def summarize(data, qc, rows, score, geo, pet, motion, plans, side, conditions, protocol,
              version_ok, new_run, run_verified, diagnostics):
    checks=dict(**score["checks"],native_version_matching=version_ok,
           alignment=qc["alignment_ok"],selected_proven=qc.get("selected_confirmed",qc["unique_matches"])==qc["decisions"],
           clock_matches=qc["same_decision_grid"],cameras=qc["camera_checks"],
           actual_gt_available=qc["gt_present"],actor_contacts_match=geo["object_frame_mismatches"]==0,
           actor_directions_match=geo["direction_mismatches"]==0,
           shape_data_available=not geo["shape_adaptation_needed"],
           ttc_exposure=geo["ttc_valid_s"]>0 and geo["min_clearance_xy_m"] is not None,
           live_instrumentation=side["instrumented"],fresh_launch=new_run,
           native_run_evidence=run_verified)
    if "command_stats" in qc:
        commands=qc["command_stats"]
        checks["control_prefix"]=(qc["prefix_controls"]==qc["expected_prefix"] and qc["controls"]==qc["expected_prefix"]+qc["decisions"] and
                                  qc["coerced_prefix_and_handoff"])
        checks["solver_coverage"]=commands.get("solve_count")==qc["controls"]
        checks["command_alignment"]=commands["command_rows"]==qc["controls"]
        checks["actor_aabb"]=qc["aabb_mapped"]==qc["actors"]
    n=qc["decisions"]
    exposure=diagnostics["exposure"]
    state="REVIEW" if all(checks.values()) else "INCOMPLETE"
    cov=[]
    def record(metric,ok,evidence,issue="MISSING"):
        cov.append(dict(metric=metric,status="OK" if ok else issue,evidence=evidence))
    record("Native summary + unmodified metric sources",True,"official-original.json | sources.json")
    record("U and all six score fields",checks["score_exact"],"official-check.json")
    record("Uncut post-handover coverage",all(checks[k] for k in ("clock_10hz","planned_duration","mask_continuous")),
           "windows.csv | checks.json")
    record("Any, fault, rear, front, side, offroad, corridor",True,"summary.json | windows.csv")
    record("Actor contact reconciliation",checks["actor_contacts_match"] and checks["actor_directions_match"],"contacts.csv | proximity.csv")
    record("Observed contact severity",geo["contact_onsets"]>0 and geo["contact_speed_known"]==geo["contact_onsets"] and checks["actor_contacts_match"],
           "contacts.csv","REVIEW_OR_NO_EVENT")
    record("Minimum XY clearance + TTC",checks["ttc_exposure"] and checks["shape_data_available"],
           "proximity.csv")
    md=conditions.get("map_diagnostics",{})
    pet_issue="NOT_EVALUABLE"
    if not pet and md.get("centerline_crossings",0)==md.get("crossings_with_observed_overlap",-1)>0:
        pet_issue="OVERLAP_NO_SEPARATED_PASSAGES"
    record("PET on verified conflict zones",any(v.get("pet_s") is not None for v in pet),
           "pet.json | path-relations.csv" if md else "pet.json",pet_issue)
    record("Distance, reference projection, stop, braking and comfort",True,"motion.csv | summary.json")
    record("First-step tracking, continuity, ADE/FDE",plans["executed_first_step"]["n"]==n,
           "plan-metrics.csv | summary.json")
    record("K=6, selected A and controller transform",checks["selected_proven"] and checks["alignment"],
           "decisions.csv | aligned.npz")
    record("Full 6.4s GT windows available for at least one root",
           plans["6.4s"]["valid"]>0,"plan-metrics.csv","NO_LONG_WINDOW")
    record("6-camera exposures and calibration metadata",checks["cameras"],"camera-times.csv | ASL")
    record("Actor replay and recorded reference",checks["actual_gt_available"] and qc["actors"]>0,
           "actors.npz | actor-index.json | aligned.npz","REVIEW")
    record("Model time and GPU, driver and controller RPC, SDK samples",checks["live_instrumentation"],
           "trace/ | summary.json")
    record("Native run manifest, model, assets and actual configuration",run_verified,"evidence.json")
    if "command_stats" in qc:
        record("Warm-up and controller command alignment",checks["control_prefix"] and checks["command_alignment"],
               "controls.csv | summary.json")
        record("Solver statistics available",checks["solver_coverage"],"controls.csv")
        record("All actor AABBs mapped",checks["actor_aabb"],"actor-index.json")
        record("SDK exposure times, orientations, previous plans and RNG",side["matched_exposures"]==22*n
                and side["rng_snapshots"]==n and side["previous_plans_checked"]==n-1,
                "sdk-inputs.csv | sdk-published.csv | trace/")
    record("Signed drivable margin",conditions["road_margin_m"]["n"]==len(rows),
           "conditions.json","NO_VERIFIED_SURFACE")
    record("Legal route progress","legal_progress_m" in conditions,"conditions.json","NO_LEGAL_REFERENCE")
    if "map_diagnostics" in conditions:
        m=conditions["map_diagnostics"]
        record("Lane boundary and unsigned local road-edge distances",
               m["lane_boundary_native_m"]["n"]==len(rows),"map-check.csv | windows.csv")
        record("Static actor mapping and observed XY separation",geo["static_frames"]>0,
               "actor-index.json | proximity.csv")
        record("Screen for intersecting dynamic paths",m["dynamic_paths"]>0,"path-relations.csv")
    record("Speed limits",conditions["known_limit_s"]>0,"conditions.json","NO_VERIFIED_LIMIT")
    reasons={"unnecessary_stop":"NO_STOP_OBSERVED" if not motion["stop_episodes"] else "NO_NECESSITY_LABEL",
             "red_light":"NO_SIGNAL_TIMELINE" if md.get("light_timeline_available") is False else "NO_VERIFIED_OPPORTUNITY",
             "yield":"NO_VERIFIED_PRIORITY", "lane_crossing":"NO_BOUNDARY_RULE_LABEL",
             "lane_keep":"NO_LANE_ASSIGNMENT", "task":"NO_TASK_LABEL"}
    for k,v in conditions["opportunities"].items():
        record("Verified opportunity "+k,v["scored"]>0,"conditions.json",reasons.get(k,"NO_VERIFIED_OPPORTUNITY"))
    record("PDMS-style, local diagnostic only",conditions["pdms_style_local"]["value"] is not None,
          "conditions.json","INCOMPLETE")
    record("Protocol frozen for population use",protocol.get("locked_for_batch") is True,
           "protocol.json","DRAFT")
    report=dict(package=__version__,stage="A_SINGLE_SCENE",state=state,batch_authorized=False,
        score=score,execution=qc,exposure=exposure,events=diagnostics,
        geometry=geo,pet_counts=dict(total=len(pet),measured=sum(u["pet_s"] is not None for u in pet)),
        motion=motion,plan=plans,timing=side,conditions=conditions)
    return safe(report),safe(checks),cov


def overview(result,checks):
    s=result["score"]
    e=s["after_handover"]
    d=result["execution"]
    g=result["geometry"]
    def val(n):
        if n is None:
            return "NA"
        return str(round(n,6)) if isinstance(n,float) else str(n)
    lines=["# A 组单场景验收","",
           "**"+result["state"]+"**　仅供单场景开发检查，不授权批量执行。","",
           "| 项目 | 数值 |","|---|---:|"]
    entries=[
        ("官方 Scene Score",s["official_U"]),("独立复算",s["recomputed_U"]),("绝对误差",s["absolute_delta"]),
        ("官方计分截止 / s",s["official_end_s"]),("接管后完整记录 / s",s["recorded_end_s"]),
        ("计分窗内任意接触",s["in_score"]["collision_any"]["any"]),
        ("完整记录任意接触",e["collision_any"]["any"]),("有责接触",e["fault"]["any"]),
        ("后部接触",e["collision_rear"]["any"]),("驶出道路",e["offroad"]["any"]),
        ("任意接触首次出现 / s",e["collision_any"]["first_s"]),
        ("决策数",d["decisions"]),("唯一匹配 A 的次数",d["unique_matches"]),
        ("执行里程 / m",result["motion"]["travel_m"]),("记录折线净进度 / m",result["motion"]["along_recorded_net_m"]),
        ("最小平面净距 / m",g["min_clearance_xy_m"]),("最小平面 TTC / s",g["min_ttc_xy_s"]),
        ("TTC 有效观测 / s",g["ttc_valid_s"]),("PET 有效对数",result["pet_counts"]["measured"]),
        ("模型调用 P50 / ms",result["timing"]["model_ms"]["p50"]),
        ("驾驶请求 P95 / ms",result["timing"]["driver_rpc_ms"]["p95"]),
        ("进程峰值显存 / GiB",result["timing"]["peak_allocated_gib"]),
        ("PDMS-style 本地辅助分",result["conditions"]["pdms_style_local"]["value"])]
    lines += [f"| {k} | {val(v)} |" for k,v in entries]
    lines += ["","## 需要核查",""]+["- "+k for k,v in checks.items() if not v]
    if all(checks.values()):
        lines+=["基础检查全部通过。规则、地图与辅助分的适用性见验收说明。"]
    lines+=["","缺项详见 coverage.csv。TTC 未命中预测上限时无有限读数，需结合删失帧数和有效时长。"
            "官方与全窗结果分别报告。辅助分缺项时保留 NA。"]
    return "\n".join(lines)+"\n"


def evaluate(run, root, out, expected, protocol_path, trace=None, annotation=None, repo=None,
             new_run=False, hooks=None):
    files=native.layout(run)
    asset=cache.ensure(files["manifest"],root)
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=False)
    protocol=readj(protocol_path)
    shutil.copyfile(protocol_path,out/"protocol.json")
    sources={k:dict(file=str(p),sha256=digest(p)) for k,p in files.items()}
    for p in sorted(Path(run).resolve().rglob("*")):
        if (p.is_file() and (p.suffix in (".yaml",".yml") or p.name in
             ("metrics_unprocessed.parquet","run_metadata.yaml","completed.json","command.txt")
             or (p.suffix==".csv" and "controller" in p.parts))):
            sources["run_file/"+str(p.relative_to(Path(run).resolve()))]=dict(file=str(p),sha256=digest(p))
    sources["asset"]=asset
    sources["trace"]=str(Path(trace).resolve()) if trace else None
    if trace and Path(trace).is_dir():
        sources["trace_sha256"]={f.name:digest(f) for f in Path(trace).iterdir()
            if f.is_file() and f.suffix in (".json",".jsonl",".npz")}
    if annotation:
        sources["annotation"]=dict(file=str(Path(annotation).resolve()),sha256=digest(annotation))
    if repo:
        sources["HEAD"]=_git(repo,"rev-parse","HEAD")
        sources["worktree"]=_git(repo,"-c",f"lfs.storage={out.parent}/lfs","status","--short","--untracked-files=no")
    if trace and Path(trace).resolve().parent == Path(run).resolve().parent:
        launch_file=Path(run).resolve().parent/"launch.json"
        if launch_file.is_file() and Path(run).resolve().name=="native":
            evidence=readj(launch_file)
            sources["launch"]=evidence
            new_run=(evidence["exit_code"]==0 and evidence["expected_driven_steps"]==expected
                      and evidence["asset"]["sha256"]==asset["sha256"])
    version_ok=sources.get("HEAD")==VERSION and sources.get("worktree")==""
    deps=hooks or {}
    s,rows=native.official(files,out,expected,**deps)
    if "reader" in deps:
        x,q,sim,cfg,info=deps["reader"](files,asset["path"],out)
    else:
        indices={t:v["index"] for t,v in telemetry.records(trace,"model").items()}
        x,q,sim,cfg,info=native.read_world(files,asset["path"],out,indices)
    require(np.array_equal(x["t_us"],[r["ts"] for r in rows]), "Official and ASL execution clocks disagree")
    ann=readj(annotation) if annotation else {}
    if ann:
        require(ann.get("asl_sha256")==sources["asl"]["sha256"] and ann.get("evidence"),
                "Missing annotation evidence or wrong ASL")
    mot,mt=metrics.motion(x,protocol)
    table(out/"motion.csv",mt)
    from . import e4_map
    if not hooks and asset["sha256"]==e4_map.E4_SHA:
        measured=e4_map.collect(sim,rows,mt,x,info,sources["asl"]["sha256"],asset["sha256"],protocol,out)
        savej(out/"annotations-e4.json",measured)
        if not ann:
            ann=measured
        elif ann.get("evidence")==measured["evidence"]:
            require(safe(measured)==ann,"The E4 annotation does not reproduce on this ASL")
        sources["map_annotation_sha256"]=digest(out/"annotations-e4.json")
    pl,pt=metrics.plans(x)
    table(out/"plan-metrics.csv",pt)
    table(out/"matched_windows.csv",pl["matched_windows"])
    snapshots=[]
    g,gt,ev,pet=deps.get("geometry",geometry.measure)(
        sim,rows,info,protocol,ann.get("zones",[]),snapshots=snapshots)
    complete=all(s["checks"][k] for k in ("clock_10hz","planned_duration","mask_continuous"))
    diagnostics,pairs=event_qc.analyze(rows,snapshots,gt,mot["travel_m"]/1000,
        g["threshold_s"],g["ttc_cap_s"],complete=complete and q["same_decision_grid"])
    table(out/"pairs.csv",pairs,event_qc.PAIR_COLUMNS)
    savej(out/"diagnostics.json",diagnostics)
    table(out/"proximity.csv",gt)
    table(out/"contacts.csv",ev,["other_id","t_s","label","static","relative_mps","radial_closing_mps",
                              "object_direction","ego_last_interval_mps","other_last_interval_mps",
                              "frame_front","frame_lateral","frame_rear"])
    savej(out/"pet.json",pet)
    with (out/"camera-times.csv").open() as f:
        cam=list(csv.DictReader(f))
    if not hooks and q["command_stats"]["command_rows"]:
        from .controls import contact_intervals
        q["contact_intervals"]=contact_intervals(out,ev,int(x["origin_us"][0]))
    side=telemetry.trace_summary(trace,x,cam,out)
    side["launcher_wall_s"]=sources.get("launch",{}).get("wall_s")
    sub=supplement.summarize(ann,rows,mt,g,protocol)
    if not hooks and asset["sha256"]==e4_map.E4_SHA:
        sub["map_diagnostics"]=measured["diagnostics"]
    savej(out/"conditions.json",sub)
    provenance=Path(trace)/"evidence.json" if trace else None
    proven=False
    if provenance and provenance.is_file():
        v=readj(provenance)
        proven=(v.get("asset_sha256")==asset["sha256"] and
                all(v.get(k) for k in ("model_revision","image_id","driver_config","traffic_mode",
                 "active_source","seed_policy","control_model","log_clip_id","driver_instrumentation")))
        if not hooks:
            import yaml
            spec=yaml.safe_load((Path(run)/"generated-user-config-0.yaml").read_text())["simulation_config"]
            proven = (proven and v["active_source"]==sources["HEAD"]
                      and v["asl_sha256"]==sources["asl"]["sha256"]
                      and v["driver_config"]==yaml.safe_load(files["driver"].read_text())
                      and v["control_model"]==yaml.safe_load(files["controller"].read_text())
                      and v["seed_policy"]["random_seed"]==int(readj(out/"run-native.json")["seed"])
                      and all(digest(Path(run)/k)==h for k,h in v["setup"]["configs"].items())
                      and v["clock"]["steps"]==q["controls"]
                      and v["clock"]["dt_us"]==spec["control_timestep_us"] and v["clock"]["forced_us"]==spec["force_gt_duration_us"])
            v["effective_windows"]={key:s[key] for key in ("official_end_s","recorded_end_s","score_frames","full_frames")}
            side["compose_wall_s"]=v["compose_wall_s"]
        savej(out/"evidence.json",v)
    report,checks,coverage=summarize(x,q,rows,s,g,pet,mot,pl,side,sub,protocol,version_ok,new_run,proven,diagnostics)
    table(out/"coverage.csv",coverage)
    savej(out/"sources.json",sources)
    savej(out/"checks.json",checks)
    savej(out/"summary.json",report)
    (out/"review.md").write_text(overview(report,checks),encoding="utf-8")
    return report["state"]


def pack(output,path):
    base=Path(output).resolve()
    require(readj(base/"summary.json")["stage"]=="A_SINGLE_SCENE","Not an A report")
    names=list(PUBLIC_FILES)
    if (base/"LOCAL_NOTES.md").exists():
        names.append("LOCAL_NOTES.md")
    import re
    data={}
    for name in names:
        p=base/name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size<2_000_000,"Review return file "+name)
        b=p.read_bytes()
        txt=b.decode("utf-8")
        require(not re.search(r"(/home/|/Users/|hf_[A-Za-z0-9]{10,}|-----BEGIN .*PRIVATE KEY|Bearer\s+|https?://|sk-[A-Za-z0-9]{20,})",txt,re.I),
                "Review sensitive content in "+name)
        data[name]=b
    with zipfile.ZipFile(path,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for k,v in data.items():
            z.writestr(k,v)
    return list(data)
