"""Offline stage 1. Run B from observed ASL prefixes and the original six A plans.

No oracle queries. Outputs are sealed before assessment. Does not publish controls.
"""
import argparse
import json
from itertools import islice
from pathlib import Path
from time import perf_counter_ns
import numpy as np

from step_C.online_c02.clock import DT_US
from step_C.online_c02.world import RearAxle
from .cv import HISTORY
from .planner import Planner
from .a01r_io import RUNS, check, digest, frames_from_asl, metadata, plans, write


def replay(scope,clock,edge_idx,d,observations):
    planner = Planner.from_map(scope,clock,edge=d["edge"],split=d["split"],lane=d["lane"],
                               extent=d["extent"],vehicle_size=d["dims"],
                               rig_to_box=np.r_[d["offset"],0.,0.,0.,1.])
    it = iter(observations)
    stream = next(it,None)
    check(stream is not None, "no ASL traffic observation")
    while stream.t_us < clock.first:
        planner.observe(stream)
        stream = next(it,None)
        check(stream is not None, "observations stop in preheat")
    for i in range(clock.nodes):
        t = clock.first+i*DT_US
        if i:
            stream = next(it,None)
        check(stream is not None and stream.t_us==t, f"missing or misaligned ASL frame {i}")
        current = RearAxle(scope,t,d["rig"][i])
        begin = perf_counter_ns()
        planner.observe(stream)
        q = planner.choose(current,d["xyz"][i],d["rot"][i],edge_idx[i],
                           *d["control"][i],d["route"][i])
        elapsed = (perf_counter_ns()-begin)/1e6
        check(q.forecast.issue_control == (t < clock.last), "terminal flag")
        yield i,t,stream,q,elapsed


def compare_prefix(records, i, scope, clock, edge, inputs, out, run):
    """Rerun a fresh history without yielding a single observation after cutoff."""
    tmax = clock.first + i*DT_US

    def until():
        for x in records:
            check(x.t_us <= tmax, "prefix attempted to read future traffic")
            yield x
            if x.t_us == tmax:
                return

    # Remove future SDK rows as well as future scene observations.
    data = dict(inputs)
    for name in ("ts","rot","xyz","control","rig","route"):
        data[name] = inputs[name][:i+1]
    reader = replay(scope,clock,edge[:i+1],data,until())
    j,t,_,b,_ = next(islice(reader,i,i+1))
    check((j,t)==(i,tmax),"prefix length")
    with np.load(out/run/f"{i:03d}.npz",allow_pickle=False) as ref:
        check(int(ref["winner"])==b.winner,"prefix winner")
        shot = b.forecast.snapshot
        np.testing.assert_array_equal(ref["key"],np.asarray(shot.keys,dtype=str))
        for name,val in (("poses",shot.poses),("vel",b.forecast.velocity_xy),
                         ("s",b.scores.s),("q",b.scores.q),
                         ("obs",b.query["layers"]["obs"]),("road",b.query["layers"]["road"])):
            np.testing.assert_array_equal(ref[name],val,err_msg="prefix "+name)
    return dict(run=run,session=scope.session,step=i,t0_us=t,latest_allowed_us=tmax,
                winner=b.winner,objects=len(shot.keys),agree=1)


def predict(w,f,out):
    out.mkdir(parents=True,exist_ok=False)
    manifest = {}
    windows = []
    prefixes = []
    for run in RUNS:
        scope,clock,tracks,edge = metadata(run)
        data = plans(f,run,scope,clock)
        inputs = frames_from_asl(w,run,scope,clock,tracks)
        folder = out/run
        folder.mkdir()
        for i,t,frame,b,elapsed in replay(scope,clock,edge,data,inputs):
            fc = b.forecast
            x = fc.snapshot
            obs = np.asarray([r.pose for r in frame.boxes],float).reshape(-1,7)
            check(tuple(r.key for r in frame.boxes)==x.keys,"current identity changed")
            layer = b.query["layers"]
            file = folder/f"{i:03d}.npz"
            np.savez_compressed(file,scope=np.array([scope.scene,scope.session,scope.source_revision]),
                t_us=t,edge=edge[i],winner=b.winner,key=np.asarray(x.keys,dtype=str),now=obs,
                vel=fc.velocity_xy,counts=fc.observations,size=x.sizes,ch=x.channels,
                s=b.scores.s,q=b.scores.q,times=x.times,poses=x.poses,
                **{k:layer[k] for k in ("obs","road","om","rm")})
            manifest[str(file.relative_to(out))] = digest(file)
            windows.append(dict(run=run,session=scope.session,step=i,t0_us=t,
                diagnostic_only=int(not fc.issue_control),edge=edge[i],b=b.winner,
                frames=fc.frames_available,objects=len(x.keys),single=int((fc.observations==1).sum()),
                full=int((fc.observations==HISTORY+1).sum()),changed=int(b.winner!=edge[i]),
                all_risky=int(np.all((b.scores.first_collision_tick>0)|(b.scores.first_road_tick>0))),
                obs_risk=int(b.scores.first_collision_tick[b.winner]>0),
                road_risk=int(b.scores.first_road_tick[b.winner]>0),query_and_score_ms=elapsed))
        for idx in sorted({0,clock.nodes//2,clock.nodes-1}):
            src = frames_from_asl(w,run,scope,clock,tracks)
            prefixes.append(compare_prefix(src,idx,scope,clock,edge,data,out,run))
        print(run,clock.nodes,"decisions,",clock.tail,"tail, first history frames:",
              windows[-clock.nodes]["frames"],flush=True)
    check(len(windows)==sum(metadata(r)[1].nodes for r in RUNS),"coverage")
    write(out/"decisions.csv",windows)
    write(out/"prefix_checks.csv",prefixes)
    for filename in ("decisions.csv","prefix_checks.csv"):
        manifest[filename] = digest(out/filename)
    (out/"sealed.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print("Sealed all requested sessions. Offline decisions only. No oracle labels read.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("a01r","c01","new_output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    predict(a.a01r,a.c01,a.new_output)
