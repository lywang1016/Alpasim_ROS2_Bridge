"""Synthetic spatial check. The sole S5 input is a scalar initial gap.
Optionally verify the S5 bookkeeping from the B02 ZIP. Never run any archived code.
"""
import csv
import io
import sys
from zipfile import ZipFile
import numpy as np
from step_E.path_cost import Layer, deform, footprints, path_cost

S5_GAP = .33966307551343344


def straight(span=30., controls=None):
    u = np.linspace(0., span, int(np.ceil(span/.25))+1)
    c = np.zeros(8) if controls is None else np.asarray(controls)
    return deform(u, np.column_stack((u, u*0)), u*0, u*0, c)


def wall_example(shift):
    p = straight(controls=np.full(8, shift))
    # Fabricated dimensions, straight reference and a single half-plane boundary.
    xy = footprints(p, 4.60, 1.90, [1.30, 0.])
    gap = xy[:, :, 1].min(axis=1) + .95 + S5_GAP
    ok = np.ones_like(p.s, dtype=bool)
    inf = np.full_like(p.s, np.inf)
    # Rough rounding for a didactic example only. This is not the AlpaSim rasterizer.
    coarse = .25*np.rint(4*np.maximum(0., gap))
    res = path_cost(p, Layer(inf, inf, ok), Layer(coarse, gap, ok))
    return dict(offset_m=shift, initial_m=gap[0], minimum_m=gap.min(),
                final_m=gap[-1], grid_hit=res['hit_road'], exposure=res['road'], J=res['J'])


def audit(filename):
    with ZipFile(filename) as z:
        def read(src):
            return list(csv.DictReader(io.StringIO(z.read(src).decode('utf-8-sig'))))
        q = [r for r in read('S5_edge.csv') if r['group']=='B' and int(r['step'])==0]
        assert len(q)==1 and abs(float(q[0]['rect_edge_m'])-S5_GAP)<1.e-10
        cand = [r for r in read('scores.csv') if r['group']=='B' and r['run']=='S5'
                and int(r['step'])==31]
        assert sorted(int(r['k']) for r in cand)==list(range(6))
        assert all(int(r['first_r'])==1 and float(r['S'])==20.625 for r in cand)
        print('B02 source checked: B-S5 t0 gap and step 31 tie only. No S5 path replay.')


if __name__ == '__main__':
    if len(sys.argv)>1:
        audit(sys.argv[1])
    rows = [wall_example(t) for t in (-.2, 0., .3)]
    print('Synthetic example, 30 m reference')
    print(' '.join(rows[0].keys()))
    for row in rows:
        print(' '.join(f'{float(x):.6f}' for x in row.values()))
