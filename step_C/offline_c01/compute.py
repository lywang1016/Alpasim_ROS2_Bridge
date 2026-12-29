"""Materialize the v1 contract in the provided index order and seal choices."""
import sys
from grid import environment,map_info,evaluate_grid
from dynamics import Initial,evaluate
from scoring import score,choose
from progress_score import freeze
from replay import replay,write_table
from common import *
PILOT=[('S1c',0),('S2',5),('S4',6),('S5',44),('S4',176)]
def build(pilot=False):
    idx=index()
    scope=[z for z in idx if not pilot or (z['run'],int(z['step'])) in PILOT]
    check(len(scope)==(5 if pilot else 1056),'sample keys')
    store={k:np.array([z[k] for z in scope],dtype=str if k=='run' else np.int64) for k in KEY+['edge_idx']}
    data=[];timer=[];details=[];meta=[];picks=[];times=[]
    current=None
    for key in scope:
        r=key['run'];i=int(key['step'])
        if r!=current:
            d=load(CACHE/(r+'.npz'))
            mp=map_info(d);current=r
            traces=list(rows(CACHE/(r+'_clock.csv')))
        t=keys(r,i,d['ts'][i])
        check(t['t0_us']==int(key['t0_us']) and traces[i]['edge_idx']==key['edge_idx'],'time link')
        origin=perf_counter()
        g=environment(d,i,mp)
        mid=perf_counter()
        a,info=evaluate_grid(g)
        before=perf_counter()
        poses=d['poses'][i]
        ctx=freeze(d['advance'][i])
        v,steer,accel=d['control'][i]
        state=Initial(v,steer,accel)
        ok=np.isfinite(a['obs']).all() and np.isfinite(a['road']).all()
        if ok:
            sc=score(poses,state,a['obs'],a['road'],ctx)
            winner=choose(sc,int(key['edge_idx']))
        else:
            evaluate(poses,state)
            winner=None
        end=perf_counter()
        dyn=evaluate(poses,state)
        final=perf_counter()
        picks.append(winner)
        data.append(dict(v0=v,delta0=steer,a0=accel,poses=poses,advance=d['advance'][i],obs=a['obs'],road=a['road']))
        details.append(a)
        meta.append(t|info)
        timer.append(dict(**t,available=int(ok),env_ms=(mid-origin)*1000,query_ms=(before-mid)*1000,
                 dynamics_isolated_ms=(final-end)*1000,score_with_dynamics_ms=(end-before)*1000 if ok else None,
                 online_inputs_replay_ms=(end-origin)*1000+float(traces[i]['route_ms']),route_ms=traces[i]['route_ms']))
        if pilot or i%60==0:print('decision',r,i,'complete',ok,'winner',winner,'ms',round((end-origin)*1000,2),flush=True)
    store.update({k:np.stack([q[k] for q in data]).astype(np.float64) for k in data[0]})
    out=Path(os.environ['G']) if pilot else OUT
    file=out/('pilot.npz' if pilot else 'inputs.npz')
    np.savez_compressed(file,**store)
    dec,cand=replay(load(file),scope)
    check(picks==[z['winner'] for z in dec],'serialized score')
    if pilot:
        check(all(w is not None if int(k['step'])!=176 else w is None for k,w in zip(scope,picks)),'pilot')
        put(out/'pilot.json',dict(decisions=dec,candidates=cand,source=sha(file)))
        return
    (OUT/'replay').mkdir(exist_ok=False)
    write_table(OUT/'replay/decisions.csv',dec);write_table(OUT/'replay/candidates.csv',cand)
    # Seal immediately. The next process must recheck these hashes before accessing historical labels.
    put(OUT/'lock.json',dict(files={k:sha(OUT/k) for k in ['inputs.npz','replay/decisions.csv','replay/candidates.csv']},
        n=len(dec),evaluated=sum(z['scored'] for z in dec),sequence=sha(ROOT/'compute.py')))
    np.savez_compressed(CACHE/'layers.npz',**{k:np.stack([q[k] for q in details]) for k in details[0]})
    write(OUT/'timings.csv',timer)
    write(CACHE/'environment.csv',meta)
    print('sealed',len(dec),sum(z['scored'] for z in dec),flush=True)
if __name__=='__main__':
    check(sys.argv[1:] in [['pilot'],['run']],'pilot or run required')
    build(sys.argv[1]=='pilot')

