"""Geometry-only regressions for the common D/E spatial stage."""

import json
import unittest

import numpy as np
from scipy.interpolate import BSpline

from step_E.controlled import fixture
from step_E.path_cost import Rejected
from step_E.path_cost.spatial import deform, spline_knots
from step_E.stomp_e01.search import basis, matrices, seed_for
from step_E.stomp_r2.curve import Curvature, actual
from step_E.stomp_r2.prepare import rebuild
from step_E.stomp_r2.solve import Config, contact, decide, optimize


def sample(case="open"):
    _, env = fixture(case)
    z = {
        "xyz": np.c_[np.linspace(0.75, 48.0, 64), np.zeros((64, 2))],
        "rot": np.tile(np.eye(3), (64, 1, 1)),
    }
    fit, _ = rebuild(z["xyz"], z["rot"])
    return fit, z, env


class R2(unittest.TestCase):
    def test_weighted_proposal_does_not_hide_sample(self):
        rec = [dict(J=j, anchor=False, feasible=True) for j in (1.8, 1.2, 1.5)]
        self.assertEqual(decide(rec, True), (1, 1, 1))

    def test_infeasible_low_J_preserves_feasible(self):
        rows = [
            dict(J=1.4, anchor=False, feasible=True),
            dict(J=1.2, anchor=False, feasible=False),
        ]
        self.assertEqual(decide(rows, True), (1, 0, 0))

    def test_margin_only(self):
        a = contact(np.array([0.10, 0.05, 0.6]), np.arange(3))
        self.assertFalse(a["anchor"] or a["touch"])
        self.assertTrue(a["feasible"])

    def test_reentry_and_single_late_hit(self):
        a = contact(np.array([-0.1, 0.4, 0.0, 0.4]), np.arange(4))
        self.assertTrue(a["again"])
        self.assertFalse(a["feasible"])
        b = contact(np.array([0.1, -0.1, 0.1]), np.arange(3))
        self.assertFalse(b["again"] or b["feasible"])

    def test_short_path_and_basis(self):
        np.testing.assert_array_equal(spline_knots(4.0, 1.25), spline_knots(4.0))
        with self.assertRaisesRegex(Rejected, "invalid knots"):
            spline_knots(5.0, [1.0, 1.0, 2.0])
        n = 100
        x = np.arange(1, n + 1) / n
        keys = [tuple(spline_knots(length, 1.25) / length) for length in (20.0, 21.0)]
        self.assertFalse(np.allclose(basis(n, keys[0]), basis(n, keys[1])))
        for k in keys:
            b = BSpline(k, matrices()[0], 3)(x)
            np.testing.assert_allclose(b / b.sum(0), basis(n, k))

    def test_direct_derivatives_and_fixed_initial(self):
        fit, z, env = sample()
        p = fit[0]
        c = np.linspace(0.11, 0.25, 8)
        path = deform(p.u, p.xy, p.heading, p.curvature, c, near=1.25)
        fine = actual(fit, c, 1.25, p.u)
        np.testing.assert_allclose(fine.kappa, path.kappa, atol=1.0e-9)
        np.testing.assert_allclose(fine.rear, path.rear, atol=1.0e-10)
        self.assertEqual((path.offset[0], path.yaw[0], path.kappa[0]), (0, 0, 0))
        with self.assertRaises(Rejected):
            Curvature(fit, 1.0).check(np.ones(8))

    def test_all_draws_invalid(self):
        fit, z, env = sample()

        def reject(p):
            if p.offset.any():
                raise Rejected("unknown")
            return env(p)

        rec, *_ = optimize(fit, z, reject, 42, Config(2))
        self.assertEqual(rec["selected"], 0)
        self.assertTrue(all(r["valid"] == 0 for r in rec["iterations"]))

    def test_seed_and_cache(self):
        fit, z, env = sample("inward_rail")

        def run():
            return optimize(fit, z, env, seed_for("repro", 12), Config(3))[0]

        a, b = run(), run()
        self.assertEqual(json.dumps(a["all_trials"]), json.dumps(b["all_trials"]))
        self.assertEqual(a["iterations"], b["iterations"])
        val = a["all_trials"]
        self.assertEqual(val[a["lowest"]]["J"], min(r["J"] for r in val if "J" in r))

    def test_terminal_jitter_preserves_endpoint(self):
        fit, z, _ = sample()
        z["xyz"][-4:, 0] = z["xyz"][-5, 0] + [0.04, 0.039, 0.038, 0.037]
        f, _ = rebuild(z["xyz"], z["rot"])
        self.assertEqual(len(f[0].at), 65)
        np.testing.assert_allclose(f[0].xy[-1], z["xyz"][-1, :2], atol=1.0e-10)

    def test_distinct_road_predicates(self):
        import shapely as sh
        from eval.data import RAABB, RenderableTrajectory

        from step_E.stomp_e01.vector_check import body_corners

        full = sh.polygons(
            body_corners(np.zeros((1, 3)), np.zeros(1), np.array([4.6, 1.9, 1.6]))
        )[0]
        small = RAABB(
            size_x=4.6 * 0.98,
            size_y=1.9 * 0.98,
            size_z=1.6,
            corner_radius_m=0.5 * 1.9 * 0.98 / 2,
        )
        native = RenderableTrajectory(
            np.array([1], np.uint64),
            np.zeros((1, 3)),
            np.array([[0.0, 0.0, 0.0, 1.0]]),
            small,
        ).to_polygons()[0]
        tip = sh.LineString([(2.25, 0.91), (2.35, 0.96)])
        self.assertTrue(full.intersects(tip))
        self.assertGreater(native.distance(tip), 0.001)

    def test_hidden_contact_and_release(self):
        # Two clean endpoints can hide a crossing of a perpendicular edge.
        import shapely as sh

        from step_E.stomp_e01.vector_check import body_corners

        xy = np.array([[-3.0, 0], [0.0, 0], [3.0, 0]])
        bodies = sh.polygons(body_corners(xy, np.zeros(3), np.array([4.6, 1.9, 1.6])))
        rail = sh.LineString([(0, -1), (0, 1)])
        self.assertEqual(sh.intersects(bodies, rail).tolist(), [False, True, False])
        self.assertFalse(
            contact(np.array([0.7, -0.95, 0.7]), np.array([0.0, 3.0, 6.0]))["feasible"]
        )
        self.assertTrue(
            contact(np.array([-0.02, 0.0003, -0.001, 0.25]), np.arange(4))["again"]
        )

    def test_static_detour_needs_sustained_lateral_shift(self):
        fit, z, env = sample("blocked")
        rec, _, obs, _ = optimize(fit, z, env, seed_for("blocked", 0, 0), Config())
        self.assertLess(rec["all_trials"][0]["obs_gap"], 0.0)
        self.assertGreater(obs.gap_m.min(), 0.0)
        self.assertGreater(rec["repair"], 0)
        self.assertEqual(rec["selected"], rec["feasible"])
        self.assertEqual(rec["all_trials"][rec["selected"]]["hit_static"], 1)
