"""Read-only A01R verification. Only clock/score fixtures, not a scene replay."""
import argparse
import csv
import io
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from step_C.online_c02.clock import DT_US, Clock, OutsideWindow
from step_C.online_c02.bridge import rank_for_shadow
from step_C.online_c02.world import Scope


def need(condition, why):
    if not condition:
        raise ValueError(why)


def main(path, score_dir=None):
    digest = sha256(path.read_bytes()).hexdigest()
    need(digest=='df6c519dcd354618d14a116a1f9fc3ca4a48de562b47a4dbca9e608e558a9132',
         "Use the unmodified C01_A01R_Return.zip")
    if score_dir:
        sys.path.insert(0, str(score_dir.resolve()))
        import scoring
        from dynamics import Initial
        from progress_score import freeze
    with ZipFile(path) as f:
        with np.load(io.BytesIO(f.read('inputs.npz')), allow_pickle=False) as a:
            x = {k:a[k] for k in a.files}
        rows = list(csv.DictReader(io.TextIOWrapper(f.open('coverage.csv'), encoding='utf-8-sig')))
    runs = list(dict.fromkeys(x['run'].tolist()))
    need(len(rows)==len(x['run'])==1056, "index count")
    count=excluded=matched=0
    printer=csv.writer(sys.stdout, lineterminator='\n')
    printer.writerow(['run','first_us','last_decision_input_us','record_end_us','last_full_us',
                      'last_full_step','nodes','executed_intervals','driving_duration_s','tail',
                      'clock_mismatch','rescored_matches'])
    for run in runs:
        sel=np.flatnonzero(x['run']==run)
        t=x['t0_us'][sel]
        need(np.all(np.diff(t)==DT_US),run)
        # C01.prepare records n+1 traffic instants for n requests. This
        # reconstruction is specific to A01R. Do not infer a live cut from a run.
        c=Clock(t[0],t[-1],t[-1]+DT_US)
        scope=Scope("A01R",run,digest)
        ok=0
        for step,j in enumerate(sel):
            r=rows[j]
            stamp=t[step]
            need((r['run'],int(r['step']),int(r['t0_us']))==(run,step,stamp),'key')
            observed=np.isfinite(x['obs'][j]).all(axis=0)
            want=stamp+DT_US*np.arange(1,65)<=c.source_last
            need(np.array_equal(want,observed) and r["obs_valid_bits"]==''.join('1' if b else '0' for b in want),'mask')
            need(np.array_equal(np.isfinite(x['obs'][j]), np.tile(want,(6,1))),'per-candidate coverage')
            need(np.isfinite(x['road'][j]).all(),'road missing')
            try:
                ticks=c.ticks(stamp)
            except OutsideWindow:
                need(not want.all() and r['complete']=='0' and not r['winner'],'tail')
                excluded+=1
                continue
            need(len(ticks)==64 and ticks[-1]==stamp+6_400_000<=c.source_last,'wrong samples')
            need(want.all() and r['complete']=='1' and r['winner']!='','complete node')
            count+=1
            if score_dir:
                batch=dict(scope=scope,t_us=stamp,known=True,poses=x['poses'][j],
                           layers={k:x[k][j] for k in ['obs','road']})
                state=Initial(x['v0'][j],x['delta0'][j],x['a0'][j])
                w,_=rank_for_shadow(batch,scope=scope,t_us=stamp,edge_idx=x['edge_idx'][j],
                                    initial=state,progress=freeze(x['advance'][j]),scoring=scoring)
                need(w==int(r['winner']),'winner differs')
                matched+=1
                ok+=1
        printer.writerow([run,c.first,c.planned_last,c.source_last,c.last,c.nodes-1,c.nodes,c.intervals,
                          f'{(c.last-c.first)/1e6:.1f}',c.tail,0,ok if score_dir else 'not_run'])
    need((count,excluded)==(678,378), "incorrect A01R totals")
    if score_dir:
        need(matched==678, "incomplete score audit")


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('return_zip', type=Path)
    ap.add_argument('--score-dir', type=Path, help='trusted original Trajectory_Score_v1 directory')
    args=ap.parse_args()
    main(args.return_zip,args.score_dir)
