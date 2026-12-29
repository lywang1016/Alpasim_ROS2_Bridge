import unittest
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

from step_B.cv_b01 import Box, Frame, History, DT_US as D
from step_C.online_c02.clock import Clock, ProtocolError, OutsideWindow
from step_C.online_c02.world import RearAxle, Scope

T = 9_193_100_438
S = Scope("scene", "trial", "cal")
ALT = Scope("scene", "another", "cal")
CLOCK = Clock(T, T+175*D, T+176*D)
ID = [0, 0, 0, 1]


def obj(x, y=0, key="a", ch=0):
    return Box(key, [x, y, 1, *ID], [4, 2, 1.5], ch)


def axle(k=0):
    return RearAxle(S, T+k*D, [0, 0, 0, *ID])


def frame(i, *boxes):
    return Frame(S, T+i*D, boxes)


class CausalTest(unittest.TestCase):
    def test_globally_straight_and_saturation(self):
        h = History(S, CLOCK)
        for i in range(-24, 1):
            h.observe(frame(i, obj(10+i*.3 if i>=-20 else 1e3, 2-i*.1), obj(3, key="b", ch=3)))
        f = h.forecast(axle())
        self.assertEqual(f.frames_available, 21)
        np.testing.assert_allclose(f.velocity_xy, [[3, -1], [0, 0]])
        self.assertEqual(f.snapshot.keys, ("a", "b"))
        np.testing.assert_array_equal(f.snapshot.times, T+np.arange(1,65)*D)
        target = np.array([[10+.3*i, 2-.1*i, 1, *ID] for i in range(1,65)])
        np.testing.assert_allclose(f.snapshot.poses[:,0], target)
        np.testing.assert_array_equal(f.snapshot.poses[:,1], np.tile([3,0,1,*ID], (64,1)))
        self.assertEqual(f.snapshot.projected_boxes()["corners"].shape, (128,4,2))
        self.assertTrue(f.issue_control)
        for a in [f.velocity_xy, f.snapshot.times, f.snapshot.poses, f.snapshot.channels,
                  f.snapshot.sizes, f.observations]:
            self.assertFalse(a.flags.writeable)

    def test_ego_rotation_and_translation(self):
        # World object is stationary. The observer translates, yaws, pitches and rolls.
        h = History(S, CLOCK)
        world = np.array([22., -11., 3.])
        facing = Rotation.from_euler("z", .53)
        for i in range(-20, 1):
            r = Rotation.from_euler("xyz", [.15, -.11, i * .09 + .2])
            origin = np.array([i*.8, i*.04, 1.])
            now = RearAxle(S,T+i*D,np.r_[origin,r.as_quat()])
            local = np.r_[r.inv().apply(world-origin), (r.inv()*facing).as_quat()]
            h.observe(Frame.from_rig(now, [Box("id", local, (4,2,1), 0)]))
        pred = h.forecast(now)
        np.testing.assert_allclose(pred.velocity_xy, 0, atol=2e-14)
        np.testing.assert_allclose(pred.snapshot.poses[:,0,:3], np.tile(world,(64,1)), atol=1e-12)
        np.testing.assert_allclose(pred.snapshot.projected_boxes()["center"],
                                   np.tile(local[:3],(64,1)),atol=1e-12)
        np.testing.assert_allclose((Rotation.from_quat(pred.snapshot.poses[:,0,3:].copy()).inv()
                                    * facing).magnitude(), 0, atol=1e-12)

    def test_six_seconds_turn_does_not_rotate_future_boxes(self):
        q = Rotation.from_euler("z",1.4).as_quat()
        h = History(S, CLOCK)
        h.observe(frame(-1, obj(1)))
        h.observe(frame(0, Box("a", np.r_[2,0,1,q],(2,3,4),0)))
        f = h.forecast(axle())
        np.testing.assert_allclose(f.snapshot.poses[:,0,3:],np.tile(q,(64,1)))
        np.testing.assert_allclose(f.snapshot.sizes, [[2,3,4]])
        np.testing.assert_allclose(f.velocity_xy, [[10.,0.]])

    def test_empty_missing_reentry_class_change(self):
        h = History(S,CLOCK)
        h.observe(frame(-1,obj(99)))
        h.observe(frame(0))
        f = h.forecast(axle())
        self.assertEqual(f.snapshot.poses.shape,(64,0,7))
        self.assertEqual(f.snapshot.projected_boxes()["corners"].shape,(0,4,2))
        h.observe(frame(1,obj(5)))
        np.testing.assert_array_equal(h.forecast(axle(1)).velocity_xy, [[0,0]])
        h.observe(frame(2,obj(6)))
        np.testing.assert_allclose(h.forecast(axle(2)).velocity_xy, [[10,0]])
        h.observe(frame(3,obj(0,ch=1)))
        self.assertEqual(h.forecast(axle(3)).observations.tolist(),[1])
        h.observe(frame(4,obj(9,key="new")))
        self.assertEqual(h.forecast(axle(4)).snapshot.keys,("new",))
        with self.assertRaises(ProtocolError):
            h.observe(None)

    def test_timestamp_and_terminal(self):
        h = History(S,CLOCK)
        for i in range(113):
            h.observe(frame(i,obj(i)))
        f = h.forecast(axle(112))
        self.assertFalse(f.issue_control)
        self.assertEqual(f.snapshot.times[-1],CLOCK.source_last)
        with self.assertRaises(OutsideWindow):
            h.forecast(axle(113))
        with self.assertRaises(OutsideWindow):
            h.observe(frame(113))
        self.assertEqual(CLOCK.tail,63)

    def test_session_and_clock_faults(self):
        h = History(S,CLOCK)
        with self.assertRaises(ProtocolError):
            h.forecast(axle())
        for bad in [Frame(ALT,T,()), Frame(S,T+1,()), frame(1)]:
            with self.assertRaises(ProtocolError):
                h.observe(bad)
        h.observe(frame(0))
        for bad in [frame(0), frame(-1), frame(2)]:
            with self.assertRaises(ProtocolError):
                h.observe(bad)
        for bad in [axle(1),replace(axle(),scope=ALT)]:
            with self.assertRaises(ProtocolError):
                h.forecast(bad)

    def test_no_lookahead_and_no_input_alias(self):
        h = History(S,CLOCK)
        xyz = np.array([3,0,0,*ID],float)
        h.observe(frame(-1,obj(2)))
        h.observe(frame(0,Box("a",xyz,(1,1,1),0)))
        xyz[0] = -99
        f = h.forecast(axle())
        h.observe(frame(1,obj(1e4,key="future")))
        np.testing.assert_allclose(f.snapshot.poses[-1,0,0],67)
        with self.assertRaises(ProtocolError):
            h.forecast(axle())

    def test_reject_malformed(self):
        b = obj(0)
        for update in [dict(key="EGO"),dict(key=""),dict(channel=5),dict(channel=False),
                       dict(size=[1,-1,1]),dict(pose=[0]*7),dict(pose=[np.nan,0,0,*ID])]:
            with self.assertRaises(ProtocolError):
                replace(b,**update)
        with self.assertRaises(ProtocolError):
            frame(0,b,b)
        with self.assertRaises(ProtocolError):
            Frame(S,T,None)
        with self.assertRaises(ProtocolError):
            Frame(S,1.0,())

    def test_enter_from_beyond_roi(self):
        h = History(S,CLOCK)
        h.observe(frame(-1,obj(251)))
        h.observe(frame(0,obj(250)))
        f = h.forecast(axle())
        self.assertAlmostEqual(f.snapshot.poses[-1,0,0],186.)

    def test_candidates_share_predictions_order_invariant(self):
        outputs = []
        for reverse in (False,True):
            h = History(S,CLOCK)
            for i in range(-5,1):
                boxes = [obj(i*.1+j,key=f"id{j}",ch=j) for j in range(5)]
                h.observe(frame(i, *(boxes[::-1] if reverse else boxes)))
            f = h.forecast(axle())
            outputs.append(f.snapshot.poses)
            np.testing.assert_array_equal(f.snapshot.channels, np.arange(5))
            np.testing.assert_array_equal(f.observations, np.full(5,6))
        np.testing.assert_array_equal(*outputs)
