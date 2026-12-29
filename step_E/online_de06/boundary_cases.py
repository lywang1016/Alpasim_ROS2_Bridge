"""Run as a script against one real isolated deployment, including its C++ kernels."""

import unittest
from unittest.mock import patch

import dynamics
import numpy as np
import scoring
from step_C.online_c02.navigation import route_progress
from step_E.online_de03.r27 import RawReferenceSelected
from step_E.online_de06.selection import brake_commands, dense, run
from step_E.online_de03.reference import local_arrays
from step_E.st_e02.geometry import World, angles
from step_E.st_e02.search import propagate
from step_E.stomp_e01.layers import Map


def fixture(speed=6.0, edge=4.0, steer=0.0, planned=10.0):
    line = np.column_stack((np.arange(-30, 111), np.zeros((141, 2))))
    rail = np.vstack([line + [0, edge, 0], line - [0, edge, 0]])
    mp = Map(rail, np.array([0, 141, 282]), line, np.array([-50, -30, -3, 130, 30, 5]))
    static = (mp, np.array([4.0, 2.0, 1.6]), np.array([1.0, 0.0, 0.8]))
    t = np.arange(1, 65)
    x = np.zeros((6, 64, 3))
    x[:, :, 0] = t * (planned * 0.1)
    r = np.broadcast_to(np.eye(3), (6, 64, 3, 3)).copy()
    z = dict(
        xyz=x,
        rot=r,
        rig=np.array([0, 0, 0, 0, 0, 0, 1.0]),
        t0=1000,
        times=1000 + 100000 * t,
        actors=np.empty((64, 0, 7)),
        keys=[],
        sizes=np.empty((0, 3)),
        channels=[],
        route=np.empty((0, 3)),
        state=np.array([speed, steer, 0.0]),
        sent=2,
    )
    w = World(z, *static)
    obs = w.query(x, r)
    progress = route_progress(z["route"], w.off, x + r @ w.off)
    s = scoring.score(
        np.dstack((x[:, :, :2], angles(r))),
        dynamics.Initial(*z["state"]),
        obs["obs"],
        obs["road"],
        progress,
        signed_o=obs["box_o"],
        signed_r=obs["box_r"],
    )
    return z, static, s, progress


def no_fit(z, static):
    raise RawReferenceSelected("no new fit")


class SimulationCases(unittest.TestCase):
    def apply(self, **kw):
        z, static, s, ctx = fixture(**kw)
        dec, p = run(z, static, no_fit, s, ctx)
        self.assertIs(p.ctx, ctx)
        self.assertAlmostEqual(ctx.reference_m, z["xyz"][0, -1, 0])
        self.assertEqual(dec.output["plan_hash"], p.diagnostics["DE06"]["out_hash"])
        return dec, p.diagnostics["DE06"]

    def test_braking_rescues_parent(self):
        dec, r = self.apply()
        self.assertTrue(r["brake_attempted"])
        self.assertEqual(dec.method, "BRAKE")
        self.assertEqual(dec.output["F"], 1)
        self.assertFalse(r["all_F0"])
        self.assertLess(dec.output["end_s"], 64.0)
        self.assertGreater(dec.vectors["v"][0], 5.0)
        self.assertGreaterEqual(dec.vectors["v"].min(), -1e-9)

    def test_unreachable_stop_short_path_still_sends_parent(self):
        dec, r = self.apply(speed=35.0, planned=2.0)
        self.assertTrue(r["brake_attempted"] and r["all_F0"] and r["brake_error"])
        self.assertEqual(dec.method, "P")
        self.assertEqual(dec.output["F"], 0)

    def test_steering_not_reset(self):
        dec, r = self.apply(steer=0.65)
        self.assertTrue(r["brake_attempted"] and r["all_F0"])
        self.assertGreater(dec.output["peak_steering_cmd"], 1.0)
        self.assertIn("steering", r["brake_error"])
        self.assertEqual(dec.method, "P")

    def test_initial_contact_and_fit_rejection(self):
        dec, r = self.apply(speed=10.0, edge=0.95)
        self.assertLessEqual(dec.gap0, 0.0)
        self.assertEqual(dec.method, "P")
        self.assertFalse(r["brake_attempted"])
        self.assertEqual(r["old_method"], "NO_VALID_OUTPUT")
        self.assertTrue(r["pool"][0]["dense"]["ends_raw"])

    def test_only_buffer(self):
        dec, r = self.apply(speed=10.0, edge=1.3)
        self.assertEqual(dec.method, "P")
        self.assertTrue(r["pool"][0]["buffer_road"])
        self.assertFalse(r["pool"][0]["raw_r"])

    def test_recovery_reentry_and_unknown(self):
        s = np.array([0.0, 1.0, 2.0, 3.0])
        p = s, np.array([-0.1, 0.1, 0.12, -0.3]), np.array([0, 0, 0, 1])
        v = dense(p, 3.0)
        self.assertEqual(v["recovery_m"], 1.0)
        self.assertTrue(v["new_contact"] and not v["known"])
        self.assertTrue(dense(p, 1.5)["known"])
        self.assertFalse(dense(p, 1.5)["new_contact"])

    def test_missing_map_and_corrupt_clock_fail(self):
        z, static, s, c = fixture()
        z["times"][16] += 1
        with self.assertRaises(ValueError):
            run(z, static, no_fit, s, c)
        z["times"][16] -= 1
        original = World.roads

        def unsupported(self, x, r):
            a, b, m, d = original(self, x, r)
            return a, b, np.ones_like(m), d

        with patch.object(World, "roads", unsupported), self.assertRaises(ValueError):
            run(z, static, no_fit, s, c)

    def test_software_fault_is_not_an_empty_search(self):
        z, static, s, c = fixture()

        def broken(*args):
            raise RuntimeError("broken search")

        with self.assertRaisesRegex(RuntimeError, "broken search"):
            run(z, static, broken, s, c)

    def test_lag_with_nonzero_acceleration(self):
        for v, a in [(10.0, 2.0), (25.0, -4.0), (40.0, 0.0)]:
            cmd = brake_commands(dynamics.Initial(v, 0.03, a))
            pos, speed, acc, ok, *_ = propagate(v, a, cmd)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(
                speed + 0.1 * acc, v + 0.1 * a + 0.1 * cmd.cumsum(1), atol=1e-10
            )
            self.assertTrue(np.all(np.diff(pos, axis=1) >= -1e-10))
            self.assertTrue(speed[0, 0] > v - 1)
        self.assertGreater(speed[0, -1], 0.0)

    def test_missing_pose_and_clock(self):
        for n in (63, 64):
            with self.assertRaises(ValueError):
                local_arrays(
                    0,
                    np.arange(1, n + 1) * 100000,
                    dict(x=np.full((n, 3), np.nan), r=np.zeros((n, 3, 3))),
                    "0" * 64,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
