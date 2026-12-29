"""Only geometry and controlled free-space search. No maps are substituted for real maps."""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO,StringIO
from hashlib import sha256
import csv,json,sys
from collections import Counter
import numpy as np
from step_E.path_cost import Layer, Rejected
from step_E.stomp_e01.search import seed_for,optimize
from step_E.stomp_e01.parent import fit

SCENES=('S2','S4','S5','S1c','S3')

def read(z,p):
    return list(csv.DictReader(StringIO(z.read(p).decode('utf-8-sig'))))


def scene_free(p):
    # Explicit null environment for testing only. Never used by real-data code.
    inf=np.full(len(p.u),np.inf)
    empty=Layer(inf,inf,np.ones(len(inf),bool))
    return empty,empty


def inputs(c01,c02,b02):
    with ZipFile(c01) as z:
        with np.load(BytesIO(z.read('inputs.npz')),allow_pickle=False) as data:
            a={k:data[k] for k in ('poses','step','run','t0_us')}
        w=read(z,'replay/decisions.csv')
        assert len(w)==len(a['run'])==1056
        with ZipFile(b02) as b:
            ref={(r['run'],int(r['step'])):r for r in read(b,'choices.csv')
                 if r['group']=='A' and r['terminal']=='False'}
        assert len(ref)==560
        for i,r in enumerate(w):
            k=(r['run'],int(r['step']))
            if k not in ref:continue
            raw=ref.pop(k)
            assert (str(a['run'][i]),int(a['step'][i]))==k
            assert int(raw['t0_us'])==int(a['t0_us'][i])==int(r['t0_us']) and r['scored']=='1'
            win=int(r['winner'])
            assert int(raw['winner'])==win
            yield 'C01_fixed',k[0],k[1],win,a['poses'][i,win]
        assert not ref
    with ZipFile(c02) as z:
        idx={(r['session'],int(r['step'])):r for r in read(z,'choices.csv') if r['group']=='C'}
        for run in SCENES:
            f='examples/C-'+run+'/'
            z0=json.loads(z.read(f+'evidence.json'))['frozen']
            win=z0['sent']; step=z0['step']
            k=idx[(z0['session'],step)]
            assert not z0['terminal'] and int(k['t0_us'])==z0['t0_us'] and int(k['sent'])==win==z0['winner']
            sel=[q for q in read(z,f+'plan.csv') if q['sent']=='1']
            assert [int(q['tick']) for q in sel]==list(range(1,65)) and all(int(q['k'])==win for q in sel)
            yield 'C02_example',run,step,win,np.array([[float(x[d]) for d in ('x','y','yaw')] for x in sel])


def run(c01,c02,b02,dest):
    out=Path(dest)
    out.mkdir(parents=True,exist_ok=False)
    res=[]
    for source,run,i,k,p in inputs(c01,c02,b02):
        row=dict(source=source,run=run,step=i,k=k)
        try:
            base=fit(p)
            seed=seed_for(run,i)
            result=optimize(base,scene_free,seed)
            assert result.best.J<=result.zero.J and result.zero.score['tier']==0
            moves=Counter(t['accepted'] for t in result.trace)
            row.update(status='ok',length_m=base.u[-1],max_xy_m=base.xy_error,max_yaw_rad=base.yaw_error,
                       merged=base.merged,seed=seed,J0=result.zero.J,J1=result.best.J,
                       max_abs_d_m=float(abs(result.best.path.offset).max()),
                       weighted=moves['weighted'],sample=moves['sample'],invalid=sum(result.errors.values()),
                       ms=result.elapsed_s*1000,evals=result.evaluations)
        except Rejected as e:
            row['status']=str(e)
        res.append(row)
        if len(res)%100==0: print(len(res),flush=True)
    assert len(res)==565
    with (out/'free_space.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in res for k in r)))
        w.writeheader();w.writerows(res)
    summary={'inputs':{Path(p).name:sha256(Path(p).read_bytes()).hexdigest() for p in (c01,c02,b02)}}
    for src in ['C01_fixed','C02_example']:
        allrows=[r for r in res if r['source']==src]
        rr=[r for r in allrows if r['status']=='ok']
        summary[src]=dict(status=dict(Counter(r['status'] for r in allrows)),
            improved=sum(r['J1']<r['J0'] for r in rr),worsened=sum(r['J1']>r['J0'] for r in rr),
            stats_p50_p95_max={k:np.percentile([r[k] for r in rr],[50,95,100]).tolist()
                               for k in ['max_xy_m','max_yaw_rad','max_abs_d_m','ms']} if rr else {})
    print(json.dumps(summary,indent=2))
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    run(*sys.argv[1:])
