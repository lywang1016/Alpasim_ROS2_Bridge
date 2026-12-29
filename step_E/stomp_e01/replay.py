"""Read-only C02/B02 adapter for the archived runs. Does not launch the simulator."""
from pathlib import Path
import csv, argparse, json, time
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import numpy as np
from .layers import Scene, Map, rect, library
from .parent import fit
from .search import optimize,Config,seed_for
from ..path_cost import Rejected,path_cost

ROOT=Path(__file__).resolve().parent
LOCK=json.loads((ROOT/'bindings.json').read_text())
SCENES={'S2':112,'S4':113,'S5':112,'S1c':111,'S3':112}
RUNS={'B':'B02_20261227_094233','C':'C02_20261226_192709'}
CACHE='C01_20261226_175154'


def check(test,msg):
    if not test:
        raise ValueError(msg)


def verify(p,digest):
    check(p.is_file() and sha256(p.read_bytes()).hexdigest()==digest,'missing or changed: '+str(p))


def rows(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def table(path,records):
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader();writer.writerows(records)


def index(base):
    ret=base/RUNS['B']/'return'
    for name,digest in LOCK['files'].items():
        verify(ret/name,digest)
    clocks={r['label']:r for r in rows(ret/'clocks.csv') if r['group'] in RUNS}
    ctl={(r['session'],int(r['step'])):r for r in rows(ret/'controls.csv') if r['group'] in RUNS}
    obs={(r['session'],int(r['step'])):r for r in rows(ret/'observations.csv') if r['group']=='B'}
    jobs={r['label']:Path(r['job']).name for r in rows(ret/'attempts.csv') if r['counted']=='1'}
    groups={g+'-'+s:[] for g in RUNS for s in SCENES}
    for r in rows(ret/'choices.csv'):
        if r['group'] in RUNS:
            groups[r['label']].append(r)
    for name,q in groups.items():
        q.sort(key=lambda r:int(r['step']))
        g,s=name.split('-'); clock=clocks[name];n=SCENES[s]
        check(len(q)==n+1 and n==int(clock['intervals']),'incomplete '+name)
        for i,row in enumerate(q):
            key=(row['session'],i);t=int(row['t0_us']);ctrl=ctl[key]
            check(int(row['step'])==i and row['session']==clock['session'] and
                  t==int(clock['first'])+i*100000==int(ctrl['t0_us']),'bad clock')
            check((row['terminal']=='True')==(i==n),'terminal')
            if i==n: continue
            check(int(row['sent'])==int(row['winner'])==int(ctrl['sent']) and int(ctrl['failed'])==0,
                  'inconsistent parent')
            if g=='B':
                check(t==int(obs[key]['t_us'])==int(obs[key]['observed_through_us']),'B current frame')
                row['frame_hash']=obs[key]['sha256']
        check(int(q[-1]['t0_us'])==int(clock['last']),'terminal clock')
    return groups,clocks,jobs


def locate(base,name,sequence,clock,jobs):
    folder=base/RUNS[name[0]]/'runs'/name
    matches=[]
    for f in folder.glob('*/finished.json'):
        head=json.loads((f.parent/'live/start.json').read_text())
        if head['scope']['session']==clock['session']:
            matches.append((f.parent,head))
    check(len(matches)==1,'unique completed session required: '+name)
    job,h=matches[0]
    check(h['mode']==name[0] and h['scope']['scene']==clock['scene'],'scene identity')
    if name[0]=='B':check(job.name==jobs[name],'unaccepted run')
    if name[0]=='C':check(h['world_sha']==clock['world_sha'],'recording mismatch')
    log=lines(job/'live/choices.jsonl')
    check(len(log)==len(sequence),'node count')
    for r,q in zip(sequence,log):
        check(q['session']==r['session'] and q['step']==int(r['step']) and q['t0_us']==int(r['t0_us'])
              and q['sha256']==r['sha256'] and q['winner']==int(r['winner']),'live log binding')
        if not q['terminal']:check(q['sent']==int(r['sent']),'actual parent')
    return job/'live',h


def current_B(live,row):
    frame=live/('frame_%03d.npz'%int(row['step']))
    verify(frame,row['frame_hash'])
    with np.load(frame,allow_pickle=False) as z:
        check(int(z['t_us'])==int(row['t0_us']),'wrong observation')
        mask=z['channels']==3
        return z['poses'][mask],z['sizes'][mask]


def prepare_cache(base,group,run):
    file=base/CACHE/'cache'/(run+'.npz')
    verify(file,LOCK['maps'][run])
    with np.load(file,allow_pickle=False) as z:
        mp=Map(z['edge'],z['split'],z['lane'],z['extent'])
        size=z['dims'];off=z['offset']
        # B never requests the historical actors from the cache. For C, the
        # original C02 checker verified bitwise agreement with same-clock ASL.
        traffic=None
        if group=='C':
            active=z['channel']==3
            traffic=z['ts'],z['valid'],z['actors'][:,active],z['sizes'][active]
    return mp,size,off,traffic


def metrics(layer,road):
    d={}
    for n,l in [('obs',layer),('road',road)]:
        d[n+'_min_m']=float(np.min(l.gap_m[1:]))
        d[n+'_raw']=int(np.min(l.grid_m[1:])<=0)
        d[n+'_halo']=int(np.min(l.grid_m[1:])<=.5)
        d[n+'_exposed_fraction']=float(np.mean(l.grid_m[1:]<=.5))
        d[n+'_vector_touch']=int(np.min(l.gap_m[1:])<=0)
    return d


def summarize(tr):
    return dict(**tr.score,**metrics(*tr.layers),peak_k=float(abs(tr.path.kappa).max()),
                arc_m=float(tr.path.s[-1]),max_abs_d=float(abs(tr.path.offset).max()))


def evaluate(live,mp,size,off,traffic,r,rep,folder,cfg=Config(),*,phases=None):
    start=time.perf_counter()
    timing={} if phases is None else phases
    def finish(name):
        nonlocal start
        now=time.perf_counter()
        timing[name+'_ms']=(now-start)*1000
        start=now
    group=r['group']; step=int(r['step']);k=int(r['sent']);t=int(r['t0_us'])
    check(group in RUNS and r['terminal']=='False' and k==int(r['winner']) and 0<=k<6,'not a parent')
    file=live/('choice_%03d.npz'%step)
    verify(file,r['sha256'])
    with np.load(file,allow_pickle=False) as z:
        # Deliberately do not access B's forecast arrays nor any ground-truth score.
        xyz,rot,rig=z['sdk_xyz'].astype(float),z['sdk_rot'].astype(float),z['rig'].astype(float)
        check(xyz.shape==(6,64,3) and rot.shape==(6,64,3,3) and np.isfinite(xyz).all()
              and np.isfinite(rot).all() and np.min(np.linalg.det(rot))>.97
              and np.max(abs(rot.swapaxes(-1,-2)@rot-np.eye(3)))<=.03,'SDK')
        road,br=z['road'][k],z['box_r'][k]
        check(not np.any(z['rm'][k]) and not np.any(z['om'][k]),'parent masks')
        sc=z['S'];q=z['Q'];edge=int(r['edge'])
        check(max(range(6),key=lambda j:(sc[j],q[j],j==edge,-j))==k,'S/Q binding')
    if group=='B':
        check(traffic is None,'no recorded traffic in B')
        actor,sizes=current_B(live,r)
    else:
        times,known,tracks,dims=traffic
        check(int(times[step])==t and known[step],'C traffic unavailable')
        mask=np.isfinite(tracks[step,:,0])
        actor,sizes=tracks[step,mask],dims[mask]
    finish('read_bind')
    a=xyz[k];b=rot[k];yaw=np.arctan2(b[:,1,0],b[:,0,0])
    poses=np.c_[a[:,:2],yaw]
    p=fit(poses)
    u,ind=np.unique(p.at,return_index=True)
    zcoord=np.r_[0.,a[:,2]][ind]
    finish('fit')
    env=Scene(mp,rig,size,off,actor,sizes,parent_u=u,rear_z=zcoord)
    finish('scene')
    # Check the raster and vector road distances at the original 64 poses
    # before using the reparameterized path. This data never scores a trial.
    center=a+b@off
    body=rect(center[:,:2],yaw,np.tile(size,(64,1)))
    rawobs,raw=env.query(body,center[:,2])
    np.testing.assert_allclose(raw.grid_m,road,atol=1e-7,rtol=0,err_msg='original road raster')
    np.testing.assert_allclose(np.maximum(raw.gap_m,0.),br,atol=1e-5,rtol=0,err_msg='original road gap')
    finish('original_check')
    timing['max_grid_diff_m']=float(np.max(np.abs(raw.grid_m-road)))
    timing['max_box_diff_m']=float(np.max(np.abs(np.maximum(raw.gap_m,0.)-br)))
    result=optimize(p,env,seed_for(r['run'],step,rep),cfg)
    finish('optimizer')
    zero,best=result.zero,result.best
    again=path_cost(best.path,*env(best.path))
    check(again==best.score and best.J<=zero.J,'recheck cost or regression')
    finish('recheck')
    trace=folder/f'{group}-{r["run"]}-{step:03d}-r{rep}.npz'
    with trace.open('xb') as f:
        np.savez_compressed(f,xyz=a,rot=b,rig=rig,offset=off,dims=size,at=p.at,u=p.u,reference=p.xy,
          parent_yaw=p.heading,parent_kappa=p.curvature,rear=best.path.rear,heading=best.path.yaw,
          s=best.path.s,kappa=best.path.kappa,d=best.path.offset,controls=best.c,
          static=actor,sizes=sizes,seed=np.uint64(result.seed),
          source64_road=road,source64_box=br,source64_gap=raw.gap_m,
          source64_grid=raw.grid_m,merged=p.merged,
          zero_s=zero.path.s,zero_controls=zero.c,
          **{name+'_'+typ+'_'+var:getattr(l,var) for name,tr in [('zero',zero),('best',best)]
             for typ,l in zip(('obstacle','road'),tr.layers) for var in ('valid',)},
          zero_suspect=zero.layers[1].suspect_outside,best_suspect=best.layers[1].suspect_outside,
          history=json.dumps(result.trace,allow_nan=False),
          **{name+'_'+typ+'_'+var:getattr(l,var) for name,tr in [('zero',zero),('best',best)]
             for typ,l in zip(('obstacle','road'),tr.layers) for var in ('grid_m','gap_m')})
    finish('compress_write')
    x=dict(status='ok',static_boxes=len(actor),seed=result.seed,artifact=trace.name,
           fit_xy_m=p.xy_error,fit_yaw_rad=p.yaw_error,ms=result.elapsed_s*1000,
           evaluations=result.evaluations,rejected=sum(result.errors.values()),
           reasons=json.dumps(result.errors,ensure_ascii=False,sort_keys=True),improved=int(best.J<zero.J),
           source64_road_raw=int(road.min()==0),source64_road_halo=int(road.min()<=.5),
           source64_road_min_m=float(br.min()))
    for name,tr in [('zero',zero),('best',best)]:
        x.update({name+'_'+key:v for key,v in summarize(tr).items()})
    return x


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--base',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--mode',choices=('check','smoke','full','sensitivity'),required=True)
    a=cli.parse_args()
    groups,clocks,jobs=index(a.base)
    out=a.out;out.mkdir(parents=True,exist_ok=False)
    (out/'paths').mkdir()
    (out/'config.json').write_text(json.dumps(dict(mode=a.mode,config=asdict(Config()),bindings=LOCK,
        working_scope='static_geometry_only'),indent=2))
    before=time.perf_counter()
    library()
    compile_s=time.perf_counter()-before
    print('compile/load s',compile_s,flush=True)
    phases=[]
    setups=[]
    records=[]
    with (out/'decisions.jsonl').open('x') as log:
        for g in ('C','B'):
            for scene in SCENES:
                label=g+'-'+scene;seq=groups[label]
                if a.mode=='sensitivity' and scene!='S5':continue
                before=time.perf_counter()
                live,head=locate(a.base,label,seq,clocks[label],jobs)
                mp,dims,offset,traffic=prepare_cache(a.base,g,scene)
                size=np.array(head['size'],float);off=np.asarray(head['offset'],float)[:3]
                np.testing.assert_allclose(size,dims,atol=.001,rtol=0)
                np.testing.assert_allclose(off,offset,atol=.001,rtol=0)
                setups.append(dict(label=label,read_and_build_ms=1000*(time.perf_counter()-before)))
                for r in seq[:-1]:
                    i=int(r['step'])
                    if a.mode=='smoke' and i not in ({0,22,31,32,35,36,41,42,52,53,100} if scene=='S5'
                        else {0,SCENES[scene]//2,SCENES[scene]-1}):continue
                    if a.mode=='check':
                        verify(live/('choice_%03d.npz'%i),r['sha256'])
                        if g=='B':current_B(live,r)
                        continue
                    for rep in (range(1,5) if a.mode=='sensitivity' else [0]):
                        start=time.perf_counter()
                        row={k:r[k] for k in ('group','run','label','session','step','t0_us','winner','sent','sha256')}
                        row['replicate']=rep
                        timing=dict(row,seed=seed_for(scene,i,rep))
                        try:
                            row.update(evaluate(live,mp,size,off,traffic,r,rep,out/'paths',phases=timing))
                        except Rejected as err:
                            row.update(status='rejected',reason=str(err))
                        row['total_ms']=(time.perf_counter()-start)*1000
                        phases.append(timing|dict(total_ms=row['total_ms'],status=row['status']))
                        log.write(json.dumps(row,allow_nan=False)+'\n');log.flush();records.append(row)
                print(label, 'verified',len(seq)-1, 'processed total',len(records),flush=True)
    if records:
        table(out/'decisions.csv',records)
        table(out/'phases.csv',phases)
    (out/'setup.json').write_text(json.dumps(dict(compile_s=compile_s,scenes=setups),indent=2))
    info=dict(mode=a.mode,total=len(records),status=dict(Counter(r['status'] for r in records)))
    check(len(records)==dict(check=0,smoke=46,full=1120,sensitivity=896)[a.mode],'coverage')
    (out/'coverage.json').write_text(json.dumps(info,indent=2))
    print(info)
    if records and not any(r['status']=='ok' for r in records):raise SystemExit('no valid parent')


if __name__=='__main__':main()
