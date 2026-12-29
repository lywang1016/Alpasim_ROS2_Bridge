"""C01 scorer adapter. No data about outcomes, historical labels or evaluation.
Usage: python3 -B helpers/replay.py INPUTS.npz NEW_OUTPUT_DIR
"""
import csv
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT/'Trajectory_Score_v1'
sys.path.insert(0, str(SCORE))
from dynamics import Initial, evaluate
from progress_score import freeze
from scoring import choose, score


def read_index():
    with (SCORE/'a01r_index.csv').open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def need(ok, text):
    if not ok:
        raise ValueError(text)


def write_table(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def finite(x):
    return float(x) if np.isfinite(x) else None


def replay(data, rows):
    n = len(rows)
    spec = {'run':(), 'step':(), 't0_us':(), 'edge_idx':(), 'v0':(), 'delta0':(),
            'a0':(), 'poses':(6,64,3), 'advance':(6,), 'obs':(6,64), 'road':(6,64)}
    need(set(data)==set(spec), 'Unexpected or missing NPZ keys')
    for name, shape in spec.items():
        a = data[name]
        need(a.shape==(n,)+shape, 'Bad array shape '+name)
        if name=='run':
            need(a.dtype.kind=='U', 'run must be Unicode, not pickled objects')
        elif name in ('step','t0_us','edge_idx'):
            need(a.dtype.kind in 'iu', 'Integer key '+name)
        else:
            need(a.dtype.kind=='f' and a.itemsize==8 and not np.isinf(a).any(),
                 'Use float64, NaN for missing, finite certified distance caps: '+name)
    out, candidates = [], []
    for j,ix in enumerate(rows):
        t = {k:ix[k] for k in ('run','step','t0_us')}
        for k in ('run','step','t0_us','edge_idx'):
            need(str(data[k][j])==ix[k], 'Index mismatch '+repr(t)+' '+k)
        edge = int(ix['edge_idx'])
        poses, obs, road = (data[k][j] for k in ('poses','obs','road'))
        v, delta, accel = (finite(data[k][j]) for k in ('v0','delta0','a0'))
        ctx = freeze(data['advance'][j])
        missing = []
        if not np.isfinite(poses).all():
            missing.append('poses')
        if v is None:
            missing.append('v0')
        state = None if missing else Initial(v,delta,accel)
        for name, a in [('obs',obs),('road',road)]:
            if np.isnan(a).any():
                missing.append(name)
        s = None if missing else score(poses,state,obs,road,ctx)
        d = s.dynamics if s is not None else (evaluate(poses,state) if state is not None else None)
        pick = None if s is None else choose(s,edge)
        if pick is not None:
            grid_c, grid_r = np.any(obs<=.5,axis=1), np.any(road<=.5,axis=1)
            need(not grid_c[pick] or grid_c.all(), 'Collision priority')
            safe = ~grid_c & ~grid_r
            if safe.any():
                need(safe[pick], 'Road priority')
            if np.any(safe & d.feasible):
                need(d.feasible[pick], 'Feasibility priority')
            need(s.s[pick] == s.s.max(), 'Argmax error')
        out.append(dict(**t,edge_idx=edge,winner=pick,scored=int(s is not None),
                        missing='|'.join(missing),prog_ok=int(ctx.available),p_ref=ctx.reference_m,
                        v0=v,steer_known=int(delta is not None),accel_known=int(accel is not None),
                        edge_S=None if s is None else float(s.s[edge]),
                        best_S=None if s is None else float(s.s[pick]),
                        n_F=None if d is None else int(d.feasible.sum())))
        for i in range(6):
            reasons = None if d is None else '|'.join(k for k,a in d.peaks.items() if a[i]>1.+1e-9)
            flags = dict(first_c=None,first_r=None,min_obs=None,min_road=None,safety=None,
                         q=None,Q=None,S=None)
            if s is not None:
                flags.update(first_c=int(s.first_collision_tick[i]),first_r=int(s.first_road_tick[i]),
                             min_obs=float(obs[i].min()),min_road=float(road[i].min()),
                             safety=float(s.safety[i]),q=float(s.quality[i]),Q=float(s.q[i]),
                             S=float(s.s[i]))
            candidates.append(dict(**t,idx=i,edge=int(i==edge),
                chosen=None if pick is None else int(i==pick),advance=ctx.advances_m[i],
                progress=ctx.scores[i],progress_term=ctx.ranking_terms[i],
                F=None if d is None else int(d.feasible[i]),
                V=None if d is None else float(d.violation[i]),
                comfort=None if d is None else float(d.comfort[i]),violations=reasons,**flags))
    return out, candidates


def main(source, dest):
    with np.load(source, allow_pickle=False) as archive:
        data = {k:archive[k] for k in archive.files}
    rows = read_index()
    dec, cand = replay(data,rows)
    dest.mkdir(parents=True, exist_ok=False)
    write_table(dest/'decisions.csv',dec)
    write_table(dest/'candidates.csv',cand)
    print(json.dumps(dict(decisions=len(dec),candidates=len(cand),
                          scored=sum(r['scored'] for r in dec),
                          masked=Counter(r['missing'] for r in dec if not r['scored'])), indent=2))


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]))
