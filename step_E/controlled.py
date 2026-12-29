"""Controlled cases; these are artificial scenes. Summary reports all seeds."""
import csv,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from step_E.stomp_e01.layers import Map, Scene
from step_E.stomp_e01.parent import fit
from step_E.stomp_e01.search import seed_for,optimize
from step_E.path_cost import footprints
CASES=('open','near_rail','inward_rail','box_left','box_right','blocked','narrow')
def fixture(name):
    if name not in CASES:
        raise KeyError(name)
    x=np.arange(-12.,75.,.5)
    pts=np.c_[x,0.*x,0.*x]
    right=pts.copy();left=pts.copy()
    left[:,1]=4.5;right[:,1]=-4.5
    boxes=[]
    if name=='near_rail':
        right[:,1]=-.95-.33966307551343344
    if name=='inward_rail':
        right[:,1]=-3.0+2.2*np.exp(-((x-25)/7)**2)
    if name.startswith('box') or name=='blocked':
        y={'box_left':1.15,'box_right':-1.15,'blocked':0.}[name]
        boxes=[[25.,y,0.,0.,0.,0.,1.]]
    if name=='narrow':
        right[:,1]=-1.35;left[:,1]=1.35
    mp=Map(np.vstack((right,left)),np.array([0,len(x),2*len(x)]),pts,[-14,-12,-5,80,12,5])
    env=Scene(mp,[0,0,0,0,0,0,1],[4.6,1.9,1.6],[1.3,0.,0.],np.asarray(boxes).reshape(-1,7),
              np.tile([1.,.8,1.6],(len(boxes),1)))
    parent=fit(np.column_stack((np.linspace(.75,48.,64),np.zeros((64,2)))))
    return parent,env


def metrics(trial):
    o,r=trial.layers
    return dict(J=trial.J,tier=trial.score['tier'],min_obs=float(o.gap_m[1:].min()),
                min_road=float(r.gap_m[1:].min()),max_offset=float(abs(trial.path.offset).max()),
                max_k=float(abs(trial.path.kappa).max()),
                exposed_road=float(np.mean(r.grid_m[1:]<=.5)),exposed_obs=float(np.mean(o.grid_m[1:]<=.5)))


def run(folder):
    dest=Path(folder)
    dest.mkdir(parents=True,exist_ok=False)
    rows=[];examples={}
    for name in CASES:
        parent,sc=fixture(name)
        for rep in range(5):
            seed=seed_for(name,0,rep)
            result=optimize(parent,sc,seed)
            m=Counter(t['accepted'] for t in result.trace)
            row=dict(case=name,rep=rep,seed=seed,ms=1e3*result.elapsed_s,weighted=m['weighted'],
                     sample=m['sample'],evals=result.evaluations,rejected=sum(result.errors.values()))
            for prefix,tr in [('before',result.zero),('after',result.best)]:
                row.update({prefix+'_'+k:v for k,v in metrics(tr).items()})
            assert result.best.J<=result.zero.J
            rows.append(row)
            if rep==0:
                examples[name]=dict(x=result.best.path.rear[:,0].tolist(),y=result.best.path.rear[:,1].tolist(),
                     yaw=result.best.path.yaw.tolist(),body=footprints(result.best.path,4.6,1.9,[1.3,0]).tolist(),
                     road=sc.map.edges.tolist(),obj=sc.objects.tolist(),trace=result.trace)
        print(name,rows[-1]['before_tier'],[i['after_tier'] for i in rows[-5:]],
              np.round([i['after_J'] for i in rows[-5:]],4),flush=True)
    (dest/'rep0.json').write_text(json.dumps(examples,allow_nan=False))
    with (dest/'controlled.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':
    run(sys.argv[1])
