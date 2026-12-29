"""Run using the existing B01 synthetic grid fixture. No native engine required."""
import unittest
import numpy as np
from dataclasses import replace
from step_B.online_b02.session import Session
from step_B.cv_b01.planner import Planner
from step_C.online_c02.clock import Clock, ProtocolError
from test_cv import S, ALT, D, T, frame, obj, axle
import test_integration as base


class HookChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base.GeometryTest.setUpClass()
        cls.addClassCleanup(base.GeometryTest.doClassCleanups)

    def blank(self,mode="B"):
        clock = Clock(T,T+65*D,T+66*D)  # three decisions, last diagnostic
        return Session(Planner(S,clock,base.GeometryTest().backend()),mode)

    def warm(self,mode="B"):
        s = self.blank(mode)
        self.assertFalse(s.observe(frame(-21)))
        for k in range(-20,0):
            self.assertTrue(s.observe(frame(k,obj(13+.1*k))))
        return s

    def choose(self,s,k,edge=0):
        xyz = np.zeros((6,64,3))
        xyz[:,:,0]=np.arange(5,-1,-1)[:,None]*np.arange(1,65)/10
        rot = np.broadcast_to(np.eye(3),(6,64,3,3))
        nav = np.c_[np.arange(20)*4,np.zeros((20,2))]
        return s.choose(axle(k),xyz,rot,edge,3.,0.,0.,nav)

    def test_same_observations_separate_intents_terminal(self):
        sh,act = self.warm("shadow"), self.warm("B")
        for i in range(3):
            f = frame(i,obj(13+.1*i))
            sh.observe(f)
            act.observe(f)
            a,b = self.choose(sh,i), self.choose(act,i)
            np.testing.assert_array_equal(a.decision.scores.s,b.decision.scores.s)
            self.assertEqual(a.decision.winner,b.decision.winner)
            self.assertEqual(a.intended,0 if i<2 else None)
            self.assertEqual(b.intended,b.decision.winner if i<2 else None)
            if i==0:
                self.assertNotEqual(b.intended,a.intended)
            self.assertEqual(b.step,i)
        for session in [act,sh]:
            session.verify_complete()
            with self.assertRaises(ProtocolError):
                session.observe(frame(3))

    def test_bad_clock_or_identity(self):
        s = self.warm()
        with self.assertRaises(ProtocolError):
            self.choose(s,0)
        for f in (None, replace(frame(0),scope=ALT),frame(1),frame(-1)):
            with self.assertRaises(ProtocolError):
                s.observe(f)
        s.observe(frame(0))
        for f in (frame(0),frame(1)):
            with self.assertRaises(ProtocolError):
                s.observe(f)
        with self.assertRaises(ProtocolError):
            self.choose(s,1)
        self.choose(s,0)
        with self.assertRaises(ProtocolError):
            self.choose(s,0)
        with self.assertRaises(ProtocolError):
            s.verify_complete()

    def test_short_warmup_rejected_in_first5(self):
        with self.assertRaises(ProtocolError):
            self.blank().observe(frame(-19))

    def test_no_switch_of_policy_for_all_risky(self):
        s=self.warm()
        s.observe(frame(0,obj(3,key="new")))
        a=self.choose(s,0)
        self.assertTrue((a.decision.scores.first_collision_tick>0).all())
        self.assertEqual(a.intended,a.decision.winner)

    def test_bad_mode(self):
        with self.assertRaises(ProtocolError):
            self.blank("C")
