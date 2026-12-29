"""Verify returned spatial search results without using S v1, labels or future poses."""
from pathlib import Path
from collections import Counter
import json,sys
import numpy as np
from .replay import table,check
from .parent import fit
from ..path_cost import Layer,path_cost


def load_results(folder):
    d=Path(folder)
    info=json.loads((d/'coverage.json').read_text())
    rows=[json.loads(x) for x in (d/'decisions.jsonl').read_text().splitlines()]
    check(len(rows)==info['total'] and Counter(r['status'] for r in rows)==info['status'],'coverage mismatch')
    key=lambda r:(r['group'],r['run'],r['session'],r['t0_us'],r['replicate'])
    check(len(set(map(key,rows)))==len(rows),'duplicate key')
    return d,rows


def verify(d,r):
    if r['status']!='ok':return
    p=d/'paths'/r['artifact']
    with np.load(p,allow_pickle=False) as z:
        check(int(z['seed'])==r['seed'],'seed')
        b=z['rot']
        base=fit(np.c_[z['xyz'][:,:2],np.arctan2(b[:,1,0],b[:,0,0])])
        np.testing.assert_allclose(base.u,z['u'],rtol=0,atol=1e-8)
        for name,c in (('zero',np.zeros(8)),('best',z['controls'])):
            t=base.trial(c)
            if name=='best':
                for k in ['rear','s','kappa','heading','d']:
                    np.testing.assert_allclose(z[k],getattr(t,dict(heading='yaw',d='offset').get(k,k)),atol=1.e-8,rtol=0)
            ok=np.ones(len(t.u),dtype=bool)
            layers=[Layer(z[name+'_'+n+'_grid_m'],z[name+'_'+n+'_gap_m'],ok) for n in ['obstacle','road']]
            cost=path_cost(t,*layers)
            for k,v in cost.items():
                check(abs(v-r[name+'_'+k])<1.e-8,'cost '+k)
        old=r['zero_J']
        for h in json.loads(str(z['history'])):
            check(h['old']==old and h['J']<=old,'trace')
            old=h['J']
        check(old==r['best_J'],'ending score')


def summary(rows):
    valid=[r for r in rows if r['status']=='ok']
    a={'total':len(rows),'ok':len(valid),'rejected':len(rows)-len(valid)}
    if not valid:return a
    a['lower_J']=sum(r['best_J']<r['zero_J'] for r in valid)
    for key in ('obs_halo','road_halo','obs_raw','road_raw','obs_vector_touch','road_vector_touch'):
        before=np.array([r['zero_'+key] for r in valid],bool)
        after=np.array([r['best_'+key] for r in valid],bool)
        for tag,v in [('pre',before),('post',after),('removed',before&~after),('added',~before&after)]:
            a[key+'_'+tag]=int(v.sum())
    for layer in ('obs','road'):
        for stage in ('zero','best'):
            a[stage+'_'+layer+'_grid_clear_vector_le_05']=sum(
                r[stage+'_'+layer+'_halo']==0 and r[stage+'_'+layer+'_min_m']<=.5 for r in valid)
    a['static_present']=sum(r['static_boxes']>0 for r in valid)
    for k in ['fit_xy_m','fit_yaw_rad','best_max_abs_d','best_peak_k','ms','total_ms']:
        for tag,v in zip(['p50','p95','max'],np.percentile([r[k] for r in valid],[50,95,100])):
            a[k+'_'+tag]=float(v)
    return a


def main(dest,smoke=None):
    d,rows=load_results(dest)
    for r in rows:verify(d,r)
    if smoke:
        _,small=load_results(smoke)
        idx={(r['session'],r['step'],r['replicate']):r for r in rows}
        filt=lambda x:{k:v for k,v in x.items() if k not in ('ms','total_ms')}
        for r in small:
            b=idx[r['session'],r['step'],r['replicate']]
            check(filt(b)==filt(r),'changed on repeat')
    records=[]
    for g in ('C','B'):
        data=[r for r in rows if r['group']==g]
        for scene in ['ALL']+sorted(set(r['run'] for r in data)):
            records.append(dict(group=g,scene=scene,**summary([r for r in data if scene=='ALL' or r['run']==scene])))
    table(d/'summary.csv',records)
    print('Verified',len(rows),'records and',sum(r['status']=='ok' for r in rows),'paths.')


if __name__=='__main__':main(*sys.argv[1:])
