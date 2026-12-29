from pathlib import Path
import json, unittest, tempfile
import ctypes as ct
import numpy as np
from scipy.spatial import cKDTree
from hashlib import sha256
from step_E.stomp_e01.layers import Scene,Map,rect,library
from step_E.stomp_e01.parent import fit
from step_E.stomp_e01.search import optimize,probabilities,seed_for,Config
from step_E.stomp_e01.replay import locate, evaluate, prepare_cache
from step_E.path_cost import Rejected,footprints
from step_E.controlled import fixture


class Search(unittest.TestCase):
    def test_weights(self):
        a=probabilities(np.array([[2,1],[2,4],[2,9]]),10)
        np.testing.assert_allclose(a.sum(0),1)
        np.testing.assert_allclose(a[:,0],1/3)
        self.assertGreater(a[0,1],a[1,1])

    def test_seed(self):
        p,s=fixture('box_left')
        a=optimize(p,s,seed_for('box_left',0))
        b=optimize(p,s,seed_for('box_left',0))
        self.assertEqual(a.trace,b.trace)
        self.assertGreater(sum(i['accepted']=='weighted' for i in a.trace),0)
        self.assertEqual(a.best.score['tier'],0)
        self.assertLess(a.best.path.offset[len(p.u)//2],-.2)
        self.assertTrue(all(r['old']>=r['J'] for r in a.trace))
        self.assertEqual(a.zero.score['tier'],2)
        self.assertFalse(np.shares_memory(a.best.c,a.zero.c))

    def test_degenerate(self):
        for p in (np.zeros((64,3)),np.c_[-np.arange(1.,5.),np.zeros((4,2))]):
            with self.assertRaises(Rejected):fit(p)

    def test_stop(self):
        x=np.r_[np.arange(1,10),9,9,9]
        p=fit(np.c_[x,x*0,x*0])
        self.assertEqual(p.merged,3)
        self.assertAlmostEqual(p.at[-1],p.at[-4])

    def test_invalid_not_weighted(self):
        p,s=fixture('open')
        def fail(path):
            if np.any(path.offset):raise Rejected('outside trial')
            return s(path)
        q=optimize(p,fail,5,Config(rollouts=4,iterations=3))
        self.assertEqual(q.errors['outside trial'],12)
        self.assertIs(q.zero,q.best)

    def test_no_map(self):
        with self.assertRaises((FileNotFoundError,ValueError)):
            prepare_cache(Path('/nonexistent/e01'),'B','S5')
        p,s=fixture('open')
        s.map.anchors[:]=500
        s.map.tree=cKDTree(s.map.anchors)
        with self.assertRaisesRegex(Rejected,'rm6'):optimize(p,s,7)

    def test_crossing_line(self):
        edge=np.array([[10,-5,0],[10,5,0.]])
        x=np.arange(-5.,52.)
        mp=Map(edge,np.array([0,2]),np.c_[x,x*0,x*0],[-10,-10,-5,80,10,5])
        s=Scene(mp,[0,0,0,0,0,0,1],[4.6,1.9,1.6],[1.3,0,0],np.empty((0,7)),np.empty((0,3)))
        with self.assertRaisesRegex(Rejected,'road side'):optimize(fixture('open')[0],s,4)

    def test_height(self):
        p,s=fixture('box_left')
        s.heights[0,0]=5.
        a,b=s(p.trial(np.zeros(8)))
        self.assertEqual(float(a.grid_m.min()),10.)

    def test_depth(self):
        p,s=fixture('near_rail')
        a,b=s(p.trial(np.zeros(8)))
        np.testing.assert_allclose(b.gap_m,.33966307551343344,atol=1.e-10)
        p,s=fixture('blocked')
        a,b=s(p.trial(np.zeros(8)))
        self.assertAlmostEqual(a.gap_m.min(),-.95,places=8)

    def test_sat_gap_and_original_grid(self):
        # Independent reference to a long half-plane boundary; raster uses the
        # original C01 occupied-cell function and an explicit nearest-cell query.
        p,s=fixture('near_rail')
        trial=p.trial(np.linspace(-.6,.6,8))
        a,b=s(trial)
        body=footprints(trial,4.6,1.9,[1.3,0])
        # For overlap the specified depth is measured inside the body in its
        # own axes. Eroding both half-widths by z lifts the lowest corner
        # by z*(abs(sin)+abs(cos)). Positive Euclidean gaps are unaffected.
        g=body[:,:,1].min(1)+1.2896630755134334
        expected=np.where(g>=0,g,g/(abs(np.cos(trial.yaw))+abs(np.sin(trial.yaw))))
        np.testing.assert_allclose(b.gap_m,expected,atol=1.e-9)
        lib=library()
        F=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        I=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
        lib.occupied.argtypes=[F,ct.c_int,ct.c_double,ct.c_double,ct.c_double,ct.c_int,I,ct.c_int]
        lib.occupied.restype=ct.c_int
        def cells(x):
            buf=np.empty((4096,2),np.int32)
            m=lib.occupied(np.ascontiguousarray(x),len(x),.25,0.,0.,0,buf,len(buf))
            self.assertGreater(m,0)
            return buf[:m]
        tree=cKDTree(np.vstack([cells(x) for x in s.lines]))
        for i in range(0,len(body),7):
            pts=cells(np.vstack((body[i],body[i,0])))
            self.assertAlmostEqual(b.grid_m[i],min(2.,tree.query(pts)[0].min()*.25))

    def test_small_oriented_shape(self):
        # Vertical 1 by .8 rectangle to the side, with 3 degree ego yaw.
        p,scene=fixture('box_left')
        c=np.array([[25.,0.]])
        for angle in (.052,-.052):
            box=rect(c,np.array([angle]),np.array([[4.6,1.9]]))
            layer,_=scene.query(box,np.zeros(1))
            expected=.75*np.cos(angle)-.5*abs(np.sin(angle))-.95
            self.assertAlmostEqual(layer.gap_m[0],expected,places=8)

    def test_committed_npz(self):
        _,s=fixture('open')
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);(d/'live').mkdir();(d/'paths').mkdir()
            xyz=np.zeros((6,64,3));xyz[:,:,0]=np.linspace(.75,48,64)
            r=np.broadcast_to(np.eye(3),(6,64,3,3))
            f=d/'live/choice_000.npz'
            np.savez(f,sdk_xyz=xyz,sdk_rot=r,rig=s.rig,road=np.full((6,64),2.),
                box_r=np.full((6,64),2.),S=np.arange(6),Q=np.ones(6),rm=np.zeros((6,64)),om=np.zeros((6,64)))
            row=dict(group='C',session='sess',step='0',run='S5',sent='5',winner='5',terminal='False',
                     edge='0',t0_us='10',sha256=sha256(f.read_bytes()).hexdigest())
            data=([10],[True],np.empty((1,0,7)),np.empty((0,3)))
            def call(r,traffic):
                return evaluate(d/'live',s.map,s.dims,s.offset,traffic,r,0,d/'paths',Config(4,2))
            from step_E.stomp_e01.review import verify as verify_result
            rec=call(row,data)
            self.assertEqual(rec['status'],'ok')
            verify_result(d,rec)
            with self.assertRaises(ValueError):
                verify_result(d,dict(rec,best_J=-1.))
            frame=d/'live/frame_000.npz'
            np.savez(frame,t_us=10,poses=data[2][0],channels=np.empty(0,dtype=int),sizes=data[3])
            b=dict(row,group='B',frame_hash=sha256(frame.read_bytes()).hexdigest())
            self.assertEqual(call(b,None)['status'],'ok')
            with self.assertRaises(ValueError):call(b,data)
            with self.assertRaises(ValueError):call(dict(row,winner='3',sent='3'),data)
            with self.assertRaises(ValueError):call(dict(row,terminal='True'),data)
            with self.assertRaises(ValueError):call(dict(b,frame_hash='false'),None)
            with self.assertRaises(ValueError):locate(d,'C-S5',[row],{'session':'mismatch'},{})


if __name__=='__main__':unittest.main()
