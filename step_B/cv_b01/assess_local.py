"""Stage 2. Only a fully sealed run may be compared to recorded non-ego traffic."""
import argparse
import json
from pathlib import Path

import numpy as np
from step_C.online_c02.clock import N, DT_US
from step_C.online_c02.world import RearAxle, Snapshot, LOW, HIGH, RES
from .a01r_io import RUNS, check, digest, load_fields, metadata, read, write
from .cv import HISTORY
from .sample_check import HORIZONS


def pixels(snap, cells):
    """Raw BEV union, all semantic classes and heights. Planner still filters z."""
    dims = np.rint((HIGH-LOW)/RES).astype(int)
    pieces = []
    for box in snap.projected_boxes()["corners"]:
        if np.any(box.max(0)<LOW) or np.any(box.min(0)>=HIGH):
            continue
        hit = cells(np.vstack([box,box[0]]))
        if len(hit):
            check(((hit>=0)&(hit<dims)).all(), "kernel did not clip to ROI")
            pieces.append(hit[:,0]*dims[1]+hit[:,1])
    return np.unique(np.concatenate(pieces)) if pieces else np.empty(0,dtype=np.int64)


def overlap(a,b):
    a,b = np.asarray(a,dtype=bool),np.asarray(b,dtype=bool)
    return (int((a&b).sum()),int((a&~b).sum()),int((~a&b).sum()))


def ratio(a,b):
    return a/b if b else "NA"


def metrics(run, tick, bucket):
    p = np.asarray(bucket["xy"])
    tp,fp,fn = bucket["pixel"]
    h,g,m = bucket["cand"]
    return dict(run=run,seconds=tick/10,windows=bucket["n"],matched=len(p),
                predicted_only=bucket["gone"],recorded_only=bucket["new"],
                mean_xy_m=p.mean() if p.size else "NA",median_xy_m=np.median(p) if p.size else "NA",
                p90_xy_m=np.quantile(p,.9) if p.size else "NA",
                occ_tp=tp,occ_fp=fp,occ_fn=fn,raw_iou=ratio(tp,tp+fp+fn),
                raw_precision=ratio(tp,tp+fp),raw_recall=ratio(tp,tp+fn),
                candidate_tp=h,candidate_fp=g,candidate_fn=m,
                candidate_precision=ratio(h,h+g),candidate_recall=ratio(h,h+m))


def bucket():
    return dict(n=0,xy=[],gone=0,new=0,pixel=np.zeros(3,np.int64),cand=np.zeros(3,np.int64))


def verify_prefix(z, frame, table, i):
    """Cross-check the mean velocity using differences, independent of the predictor."""
    cols = np.flatnonzero(np.isfinite(frame[i,:,0]))
    j = np.array([table[k] for k in z["key"]],dtype=int)
    np.testing.assert_array_equal(np.sort(j),cols)
    np.testing.assert_allclose(z["now"],frame[i,j],rtol=0,atol=1e-6)
    if i>=HISTORY:
        past = frame[i-HISTORY:i+1,j,:2]
        alive = np.isfinite(past[:,:,0])
        counts = np.cumprod(alive[::-1],axis=0).sum(0)
        np.testing.assert_array_equal(z["counts"],counts)
        for k,n in enumerate(counts):
            vel = np.diff(past[-n:,k],axis=0).mean(0)*10 if n>1 else np.zeros(2)
            np.testing.assert_allclose(z["vel"][k],vel,rtol=0,atol=2e-5)
    future = np.tile(z["now"],(N,1,1))
    future[:,:,:2] += z["vel"] * (np.arange(1,N+1)[:,None,None]/10.)
    np.testing.assert_allclose(z["poses"],future,rtol=0,atol=1e-9)
    return j


def update(row, snap, gt, z, reference, j, future, k, cells):
    t = k-1
    live = np.isfinite(future[:,0])
    match = live[j]
    row["n"] += 1
    row["xy"].extend(np.linalg.norm(z["poses"][t,match,:2]-future[j[match],:2],axis=1))
    row["new"] += int(live.sum()-match.sum())
    row["gone"] += int((~match).sum())
    x,y = pixels(snap,cells),pixels(gt,cells)
    common = len(np.intersect1d(x,y,assume_unique=True))
    row["pixel"] += [common,len(x)-common,len(y)-common]
    row["cand"] += overlap(z["obs"][:,t]<=.5,reference[:,t]<=.5)


def audit(c01,src,dest):
    import grid
    import scoring
    from dynamics import Initial
    from step_C.online_c02.navigation import route_progress
    from step_C.online_c02.bridge import candidate_geometry
    from dynamics import sdk_to_rig
    seal = json.loads((src/"sealed.json").read_text())
    wanted = {f"{r}/{i:03d}.npz" for r in RUNS for i in range(metadata(r)[1].nodes)}
    check(set(seal)==wanted|{"decisions.csv","prefix_checks.csv"}, "incomplete B")
    for path, h in seal.items():
        check(digest(src/path)==h, "B output changed before assessment")
    check(not dest.exists(), "use fresh assessment directory")
    base = c01/"result"
    lock = json.loads((base/"lock.json").read_text())["files"]
    for path in ("inputs.npz","replay/decisions.csv"):
        check(digest(base/path)==lock[path],"C01 seal mismatch")
    all_c = read(base/"replay/decisions.csv")
    oracle = load_fields(base/"inputs.npz","run t0_us edge_idx obs road")
    horizon_rows, nodes, candidates = [],[],[]
    for run in RUNS:
        scope,clock,tracks,edges = metadata(run)
        ids = tuple(tracks)
        index = {key:i for i,key in enumerate(ids)}
        ds = load_fields(c01/"cache"/f"{run}.npz",
                         "actors valid rig sizes channel xyz rot route control offset")
        check(len(ds["actors"])==clock.nodes+N and np.all(ds["valid"]),"incomplete truth")
        np.testing.assert_allclose(ds["sizes"],[v[1] for v in tracks.values()],atol=1e-4,rtol=0)
        np.testing.assert_array_equal(ds["channel"],[v[0] for v in tracks.values()])
        check(np.all(np.isfinite(ds["actors"]).all(-1) | np.isnan(ds["actors"]).all(-1)),
              "partial truth pose")
        indices = np.flatnonzero(oracle["run"]==run)
        check(len(indices)==clock.nodes+clock.tail,"reference count")
        stats = {h:bucket() for h in HORIZONS}
        for i,ci in enumerate(indices[:clock.nodes]):
            t = clock.first+i*DT_US
            z = load_fields(src/run/f"{i:03d}.npz",
                "scope t_us edge winner key now vel counts size ch s q times poses obs road om rm")
            old = all_c[ci]
            edge,win,c = edges[i],int(z["winner"]),int(old["winner"])
            check(z["scope"].tolist()==[scope.scene,scope.session,scope.source_revision] and
                  old["run"]==run and int(old["step"])==i and
                  t==z["t_us"]==oracle["t0_us"][ci]==int(old["t0_us"]) and
                  edge==z["edge"]==oracle["edge_idx"][ci]==int(old["edge_idx"]), "binding mismatch")
            np.testing.assert_array_equal(z["times"],list(clock.ticks(t)))
            check(not z["om"].any() and not z["rm"].any(),"unknown B")
            j = verify_prefix(z,ds["actors"],index,i)
            np.testing.assert_allclose(z["size"],ds["sizes"][j],atol=1e-4,rtol=0)
            np.testing.assert_array_equal(z["ch"],ds["channel"][j])
            truth, road = oracle["obs"][ci], oracle["road"][ci]
            np.testing.assert_allclose(z["road"],road,atol=1e-8,rtol=0)
            poses,centers = candidate_geometry(ds["xyz"][i],ds["rot"][i],ds["offset"],sdk_to_rig)
            prog = route_progress(ds["route"][i],ds["offset"],centers)
            initial = Initial(*ds["control"][i])
            bs = scoring.score(poses,initial,z["obs"],road,prog)
            cs = scoring.score(poses,initial,truth,road,prog)
            np.testing.assert_allclose(bs.s,z["s"],rtol=0,atol=1e-8)
            np.testing.assert_allclose(bs.q,z["q"],rtol=0,atol=1e-8)
            check(scoring.choose(bs,edge)==win and scoring.choose(cs,edge)==c,"winner mismatch")
            key = dict(run=run,session=scope.session,step=i,t0_us=t,terminal=int(t==clock.last))
            b_hit = np.any(z["obs"]<=.5,axis=1)
            gt_hit = np.any(truth<=.5,axis=1)
            gt_raw = np.any(truth<=0,axis=1)
            gt_road = np.any(road<=.5,axis=1)
            nodes.append(dict(**key,edge=edge,b=win,c=c,changed_vs_edge=int(win!=edge),
                same_as_c=int(win==c),b_expects_hit=int(b_hit[win]),
                **{name+"_"+metric:int(hits[k]) for name,k in (("edge",edge),("b",win),("c",c))
                   for metric,hits in (("ref_hit",gt_hit),("ref_raw",gt_raw),("road",gt_road))}))
            for k in range(6):
                candidates.append(dict(**key,idx=k,b_score=bs.s[k],c_score=cs.s[k],
                    forecast_first=int(bs.first_collision_tick[k]),recorded_first=int(cs.first_collision_tick[k]),
                    b_min_m=float(z["obs"][k].min()),ref_min_m=float(truth[k].min()),
                    road_min_m=float(road[k].min()),fp=int(b_hit[k] and not gt_hit[k]),
                    fn=int(gt_hit[k] and not b_hit[k])))
            rig = RearAxle(scope,t,ds["rig"][i])
            for h in HORIZONS:
                ts = z["times"][h-1:h]
                now = Snapshot(rig,ts,tuple(z["key"]),z["poses"][h-1:h],z["size"],z["ch"])
                fut = ds["actors"][i+h]
                ref = Snapshot(rig,ts,ids,fut[None],ds["sizes"],ds["channel"])
                update(stats[h],now,ref,z,truth,j,fut,h,grid.cells)
        horizon_rows.extend(metrics(run,h,stats[h]) for h in HORIZONS)
        print(run,"paired",clock.nodes,flush=True)
    check(len(nodes)==len(wanted) and len(candidates)==6*len(wanted),"comparison rows")
    dest.mkdir(parents=True)
    write(dest/"horizons.csv",horizon_rows)
    write(dest/"paired.csv",nodes)
    write(dest/"candidates.csv",candidates)
    report = []
    for label in (*RUNS,"FIRST5"):
        subset = [r for r in nodes if (r["run"]!="R1" if label=="FIRST5" else r["run"]==label)]
        report.append(dict(run=label,n=len(subset),nonterminal=sum(1-r["terminal"] for r in subset),
            **{k:sum(r[k] for r in subset) for k in ("changed_vs_edge","same_as_c","b_expects_hit",
               "edge_ref_hit","b_ref_hit","c_ref_hit","edge_ref_raw","b_ref_raw","c_ref_raw",
               "edge_road","b_road","c_road")}))
    write(dest/"summary.csv",report)
    print("Paired diagnostic on original A states. R1 separate. No closed-loop performance estimates.")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("c01","sealed_b","new_dir"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    audit(a.c01,a.sealed_b,a.new_dir)
