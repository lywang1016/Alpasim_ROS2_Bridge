"""Local-only regression with C01 prepared arrays and its real grid backend.

Use this only to test the adapter and old geometry. These inputs are not
valid sources for live C. In particular no startup or online code imports
this harness. All generated binaries live in a temporary directory.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

from step_C.online_c02.world import Scope, RearAxle, RecordedWorld, Actor
from step_C.online_c02.clock import DT_US, Clock, ProtocolError
from step_C.online_c02.bridge import C01Adapter, rank_for_shadow
from check_span import EXPECTED


def require(test, reason):
    if not test:
        raise ProtocolError(reason)


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def fixture(scope, d):
    ts=d['ts']
    require(np.all(np.diff(ts)==DT_US),"broken clock")
    clock=Clock(ts[0],ts[-1],ts[-1]+DT_US)
    poses=d['actors']
    require(len(poses)==len(ts)+1 and np.all(d['valid'][1:]),"incomplete historical world")
    known=np.isfinite(poses).all(axis=-1)
    require(np.all(known | np.isnan(poses).all(axis=-1)),"partial pose")
    # Old cache contains stable array columns and no string IDs. Map the
    # present ones to padded synthetic IDs only for this geometric check.
    live=np.flatnonzero(known[1:].any(axis=0))
    ids={i:f'cache_{i:06d}' for i in live}
    actors=[]
    for j in live:
        indices=np.flatnonzero(known[1:,j])+1
        require(np.all(np.diff(indices)==1),"non-contiguous cached track; inspect raw replay")
        actors.append(Actor(ids[j],d['sizes'][j],int(d['channel'][j]),
                            clock.first+int(indices[0])*DT_US,clock.first+int(indices[-1])*DT_US))
    def at(t):
        k=(t-clock.first)//DT_US
        return t,{ids[j]:poses[k,j] for j in live if known[k,j]}
    return RecordedWorld(scope,clock,actors,at)


def verify(offline, work, tmp):
    import csv
    cache=work/'cache'
    result=work/'result'
    spansrc=offline/'span.cpp'
    require(hashlib.sha256(spansrc.read_bytes()).hexdigest()==EXPECTED,'wrong span.cpp')
    subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(spansrc),
                    '-o',str(tmp/'span.so')],check=True)
    for key in ('T','X','K','W','U','O'):
        os.environ[key]=str(tmp)
    sys.path[:0]=[str(offline),str(offline/'Trajectory_Score_v1')]
    import grid
    import scoring
    from dynamics import sdk_to_rig, Initial
    from progress_score import freeze
    require(Path(grid.__file__).resolve()==(offline/'grid.py').resolve(),"wrong grid module")
    lock=json.loads((result/'lock.json').read_text())
    for k in ['inputs.npz','replay/decisions.csv']:
        require(hashlib.sha256((result/k).read_bytes()).hexdigest()==lock['files'][k],k)
    inputs=read(result/'inputs.npz')
    with (result/'replay/decisions.csv').open(encoding='utf-8-sig') as inp:
        expected=list(csv.DictReader(inp))
    total=0
    for run in ('S1c','S2','S3','S4','S5','R1'):
        d=read(cache/f'{run}.npz')
        provenance=json.loads((cache/f'{run}_meta.json').read_text())
        scope=Scope(provenance['scene'],provenance['session'],provenance['asset_sha'])
        world=fixture(scope,d)
        require(provenance['surface_vertices']==0,'nonempty surface')
        backend=C01Adapter(scope,grid,sdk_to_rig,edge=d['edge'],split=d['split'],lane=d['lane'],
                           extent=d['extent'],vehicle_size=d['dims'],
                           rig_to_box=np.r_[d['offset'],0.,0.,0.,1.],road_source='road_edge_proxy')
        js=np.flatnonzero(inputs['run']==run)
        require(np.array_equal(inputs['t0_us'][js],d['ts']),'time series mismatch')
        for i,j in enumerate(js[:world.clock.nodes]):
            t=d['ts'][i]
            now=RearAxle(scope,t,d['rig'][i])
            frozen=world.snapshot(now)
            out=backend.query(frozen,scope=scope,t_us=t,xyz=d['xyz'][i],rot=d['rot'][i])
            require(out["known"],f"unknown geometry {run} {i}")
            np.testing.assert_allclose(out['poses'],inputs['poses'][j],atol=1e-10,rtol=0)
            for k in ('obs','road'):
                np.testing.assert_allclose(out["layers"][k],inputs[k][j],atol=1e-9,rtol=0)
            old=expected[j]
            require((old['run'],int(old['step']),int(old['t0_us']))==(run,i,t),'wrong decision')
            w,_=rank_for_shadow(out,scope=scope,t_us=t,edge_idx=inputs['edge_idx'][j],
                                initial=Initial(*d['control'][i]),progress=freeze(d['advance'][i]),
                                scoring=scoring)
            require(int(old['winner'])==w,'winner mismatch')
            total+=1
        print(run,world.clock.nodes,'historical geometry and winner checks passed',flush=True)
    require(total==678,'missing historical windows')
    print('Historical cache test complete. No runtime source or controller was tested.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('offline_c01',type=Path,help='trusted existing local offline_c01 source')
    cli.add_argument('c01_work',type=Path,help='C01 work directory containing cache and result')
    a=cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        verify(a.offline_c01.resolve(),a.c01_work.resolve(),Path(tmp))
