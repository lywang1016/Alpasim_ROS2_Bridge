"""CPU integration with original C01 span.cpp, C02 bridge, grid and S.

On hosts without Shapely, the synthetic fixtures restrict all shapes to
axis-aligned boxes and segments. The in-test substitute handles only the
bounding-box queries and Euclidean diagnostics on those shapes. Grid cell
distances and score calculations always come from the original sources.
"""
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from step_B.cv_b01.planner import Planner
from step_B.cv_b01 import History
from step_C.online_c02.clock import ProtocolError
from step_C.online_c02.checks.check_span import span
from step_C.online_c02.probe import raster
from step_C.online_c02.world import LOW, RES
from step_C.online_c02.bridge import C01Adapter
from test_cv import axle, obj, frame, S, CLOCK, ID


def limits(shapes):
    a = np.asarray(shapes, float)
    v = a[:, 1:] - a[:, :-1]
    if np.any((v[:,:,0] != 0) & (v[:,:,1] != 0)):
        raise ValueError("axis-aligned test shapes only")
    return a.min(1), a.max(1)


class AxisTree:
    def __init__(self, edges):
        self.lo, self.hi = limits(edges)

    def query(self, bounds):
        lo,hi = bounds
        return np.nonzero(((lo[:,None] <= self.hi) & (hi[:,None] >= self.lo)).all(2))


def distance(lhs, rhs):
    x, y = limits(lhs)
    a, b = limits(rhs)
    return np.linalg.norm(np.maximum(0, np.maximum(x-b,a-y)),axis=1)


def load_test_grid(src):
    if importlib.util.find_spec("shapely") is not None:
        import grid
        if Path(grid.__file__).resolve() != src:
            raise RuntimeError("wrong grid")
        print("Integration engine: original grid and installed Shapely")
        return grid
    axis = types.SimpleNamespace(
        STRtree=AxisTree, linestrings=np.asarray, polygons=np.asarray, distance=distance,
        box=lambda a,b,c,d: (np.column_stack([a,b]),np.column_stack([c,d])),
        intersects=lambda a,b: distance(a,b)==0,
    )
    spec = importlib.util.spec_from_file_location("axis_aligned_fixture_grid", src)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"shapely": axis}):
        spec.loader.exec_module(module)
    print("Integration engine: original grid + test-only axis-aligned geometry for Shapely calls")
    return module


def fixture():
    import step_C.online_c02.bridge as bridge
    return Path(bridge.__file__).resolve().parents[1] / "offline_c01"


class GeometryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        base = Path(tmp.name)
        off = fixture()
        cls.cells = staticmethod(span(off / "span.cpp",base))
        shutil.copyfile(base / "kernel.so",base / "span.so")
        env = patch.dict(os.environ, {k:tmp.name for k in ("T","X","K","W","U","O")})
        env.start()
        cls.addClassCleanup(env.stop)
        search = list(sys.path)
        sys.path[:0] = [str(off), str(off/"Trajectory_Score_v1")]
        cls.addClassCleanup(lambda: sys.path.__setitem__(slice(None),search))
        cls.grid = load_test_grid(off / "grid.py")

    def test_two_stage_io(self):
        from stage_fixture import check_stages
        check_stages(self,self.grid)

    def test_raster_and_margin(self):
        h = History(S,CLOCK)
        for i in range(-20,1):
            h.observe(frame(i,obj(5+i*.25)))
        snap = h.forecast(axle()).snapshot
        features = list(raster(snap, np.array([[[-4.,3.,0.],[40.,3.,0.]]]), self.cells))
        self.assertEqual(len(features),65)
        for k, feature in enumerate(features[:64],1):
            self.assertEqual(feature.tick,k)
            self.assertEqual(feature.raw.shape,(128,2))
            np.testing.assert_allclose(LOW+(feature.raw.mean(0)+.5)*RES,[5+.25*k,0])
            lo, hi = feature.raw.min(0),feature.raw.max(0)
            x,y = np.mgrid[lo[0]-3:hi[0]+4,lo[1]-3:hi[1]+4]
            q = np.c_[x.ravel(), y.ravel()]
            want = q[np.linalg.norm(q - np.clip(q,lo,hi),axis=1)*RES<=.5]
            np.testing.assert_array_equal(feature.margin,want)
        self.assertEqual(features[-1].kind,"road")
        self.assertGreater(len(features[-1].margin),len(features[-1].raw))

    def backend(self):
        from dynamics import sdk_to_rig
        rails = np.array([[-10,2.75,0],[60,2.75,0],[-10,-2.75,0],[60,-2.75,0]],float)
        return C01Adapter(S,self.grid,sdk_to_rig,edge=rails,split=[0,2,4],
                          lane=np.c_[np.arange(-10,61),np.zeros((71,2))],
                          extent=[-100,-30,-3,110,30,3],vehicle_size=[4,2,1.5],
                          rig_to_box=[0,0,1,*ID],road_source="road_edge_proxy")

    def decide(self, actors, speeds, edge=0):
        planner = Planner(S,CLOCK,self.backend())
        for i in range(-20,1):
            planner.observe(frame(i,*actors(i)))
        xyz = np.zeros((6,64,3))
        xyz[:,:,0] = np.asarray(speeds)[:,None]*np.arange(1,65)/10.
        rot = np.broadcast_to(np.eye(3),(6,64,3,3))
        route = np.c_[np.arange(20)*4,np.zeros((20,2))]
        with patch.object(planner.backend,"query",wraps=planner.backend.query) as spy:
            dec = planner.choose(axle(),xyz,rot,edge,3.,0.,0.,route)
            self.assertEqual(spy.call_count,1)
        self.assertEqual(dec.query["layers"]["obs"].shape,(6,64))
        self.assertTrue(dec.query["known"])
        self.assertEqual(dec.winner, max(range(6),key=lambda k:(
            dec.scores.s[k],dec.scores.q[k],k==edge,-k)))
        return dec

    def test_six_to_one(self):
        d = self.decide(lambda i:[obj(13+i*.1)], [5,4,3,2,1,0])
        self.assertTrue(d.scores.first_collision_tick[0] > 0)
        self.assertEqual(d.scores.first_collision_tick[d.winner],0)
        self.assertTrue(d.progress.available)
        self.assertGreater(d.scores.s[d.winner], d.scores.s[0])
        self.assertEqual(d.forecast.snapshot.poses.shape,(64,1,7))
        print("Synthetic original six scores", np.round(d.scores.s,3).tolist(), "winner",d.winner)

    def test_all_risky_still_original_six(self):
        d = self.decide(lambda i:[obj(3)], [3]*6,edge=4)
        np.testing.assert_array_equal(d.scores.first_collision_tick,np.ones(6))
        self.assertEqual(d.winner,4)

    def test_empty_no_phantom(self):
        d = self.decide(lambda i:[], [3]*6,edge=5)
        self.assertEqual(d.winner,5)
        np.testing.assert_array_equal(d.query["layers"]["obs"], np.full((6,64),10.))

    def test_unknown_map_fails(self):
        with self.assertRaisesRegex(ProtocolError, "unknown geometry"):
            self.decide(lambda i:[obj(9)], [30]*6)

    def test_prefix_isolation_and_real_score(self):
        from step_C.online_c02.clock import Clock,DT_US
        from step_B.cv_b01.predict_local import replay
        t = CLOCK.first
        clock = Clock(t,t+64*DT_US,t+65*DT_US)
        data = dict(rig=np.tile([0,0,0,*ID],(2,1)),ts=[t,t+DT_US],control=[[3,0,0]]*2,
                    xyz=np.zeros((2,6,64,3)), rot=np.broadcast_to(np.eye(3),(2,6,64,3,3)),
                    route=np.tile(np.c_[np.arange(20)*4,np.zeros((20,2))],(2,1,1)),
                    dims=[4,2,1.5],offset=[0,0,1],extent=[-100,-30,-3,110,30,3],
                    edge=[[-10,2.75,0],[60,2.75,0],[-10,-2.75,0],[60,-2.75,0]],
                    split=[0,2,4],lane=np.c_[np.arange(-10,61),np.zeros((71,2))])
        data["xyz"][:,:,:,0] = np.arange(6,0,-1)[:,None]*np.arange(1,65)/10
        def supply(change,labels):
            for i in range(-20,2):
                labels.append(i)
                yield frame(i, obj(13+i*.1 + (change if i>0 else 0)))
            raise AssertionError("read past terminal")
        snapshots = []
        with patch.dict(sys.modules,{"grid": self.grid}):
            for perturb in [0,20]:
                seen = []
                reader = replay(S,clock,[1,1],data,supply(perturb,seen))
                first = next(reader)[3]
                self.assertEqual(seen,list(range(-20,1)))
                last = next(reader)[3]
                self.assertFalse(last.forecast.issue_control)
                with self.assertRaises(StopIteration):
                    next(reader)
                snapshots.append((first,last))
        a,b = snapshots
        np.testing.assert_array_equal(a[0].scores.s,b[0].scores.s)
        np.testing.assert_array_equal(a[0].forecast.snapshot.poses,b[0].forecast.snapshot.poses)
        self.assertEqual(a[0].winner,b[0].winner)
        self.assertFalse(np.array_equal(a[1].forecast.snapshot.poses,b[1].forecast.snapshot.poses))

    def test_offline_assessment_known_truth(self):
        from step_B.cv_b01.assess_local import update,verify_prefix,metrics,bucket
        from step_C.online_c02.world import Snapshot
        d = self.decide(lambda i:[obj(13+i*.1)], [5,4,3,2,1,0])
        snap = d.forecast.snapshot
        past = np.array([[obj(13+i*.1).pose] for i in range(-20,1)])
        z = dict(key=["a"],now=past[-1],poses=snap.poses,vel=d.forecast.velocity_xy,
                 counts=d.forecast.observations,obs=d.query["layers"]["obs"])
        cols = verify_prefix(z,past,{"a":0},20)
        r = bucket()
        for k in (1,64):
            s = Snapshot(axle(),snap.times[k-1:k],snap.keys,snap.poses[k-1:k],snap.sizes,snap.channels)
            update(r,s,s,z,z["obs"],cols,snap.poses[k-1],k,self.cells)
        self.assertEqual(metrics("test",1,r)["raw_iou"],1.)
        self.assertEqual(r["cand"][1:].sum(),0)
        self.assertEqual(sum(r["xy"]),0.)
        bad = {**z,"vel":-z["vel"]}
        with self.assertRaises(AssertionError):
            verify_prefix(bad,past,{"a":0},20)


class MetadataTest(unittest.TestCase):
    def test_session_clock_and_allowlist(self):
        from step_B.cv_b01.a01r_io import metadata,RUNS,read,FIX
        sessions = [metadata(run) for run in RUNS]
        self.assertEqual(len({x[0].session for x in sessions}),6)
        self.assertEqual(sum(x[1].nodes for x in sessions),678)
        self.assertEqual(sum(x[1].nodes for x in sessions[:-1]),565)
        self.assertEqual(sum(x[1].tail for x in sessions),378)
        self.assertEqual(set(read(FIX/"choices.csv")[0]),{"run","session","step","t0_us","edge"})
        self.assertEqual(set(read(FIX/"tracks.csv")[0]),
                         {"key","idx","length","width","height","channel","run"})
