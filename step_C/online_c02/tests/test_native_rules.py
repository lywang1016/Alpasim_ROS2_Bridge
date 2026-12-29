"""Boundary and replay regressions using installed C01 and native Python modules."""

import unittest

import numpy as np
import scoring
from dynamics import Initial, sdk_to_rig
from scipy.spatial.transform import Rotation
from step_C.online_c02.bridge import candidate_geometry, rank_for_shadow
from step_C.online_c02.clock import DT_US, ProtocolError
from step_C.online_c02.navigation import route_progress
from step_C.online_c02.source import NativeReplay, clock_for, errors
from step_C.online_c02.validate import indexed, ref_errors
from step_C.online_c02.verify_return import independent_scores


class NativeChecks(unittest.TestCase):
    def test_trim_before_driving_and_keep_final_horizon(self):
        t = 51_006_457
        c = clock_for(t, t, t + 249 * DT_US + 32, 22 * DT_US, DT_US, 199)
        self.assertEqual(c.source_last, t + 199 * DT_US)
        self.assertEqual(c.ticks(c.last)[-1], c.source_last)
        self.assertTrue(c.count_state(c.last))
        self.assertFalse(c.issue_control(c.last))
        self.assertTrue(c.issue_control(c.last - DT_US))
        self.assertFalse(c.count_state(c.last + 1))

    def test_reject_unverified_timing(self):
        for t, step, force in [(1, DT_US, 0), (0, 50000, 0), (0, DT_US, 1234)]:
            with self.assertRaises(ProtocolError):
                clock_for(0, t, 199 * DT_US, force, step, 199)
        with self.assertRaises(ProtocolError):
            clock_for(0, 0, 198 * DT_US, 0, DT_US, 199)

    def test_known_empty_and_wrong_time(self):
        c = clock_for(100, 100, 100 + 122 * DT_US, 0, DT_US, 110)
        source = NativeReplay({}, c)
        self.assertEqual(source.sample_at_us(100 + DT_US), (100 + DT_US, {}))
        for t in (99, 101, c.source_last + DT_US):
            with self.assertRaises(ProtocolError):
                source.sample_at_us(t)

    def test_duplicate_time_rejected(self):
        with self.assertRaises(ProtocolError):
            indexed([{"t0_us": 42}, {"t0_us": 42}])

    def test_rotation_normalization_and_missing_id(self):
        x = np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]])
        y = x.copy()
        y[0, 6] = -1.0
        self.assertEqual(errors(x, y), (0.0, 0.0))
        y[0, 0] = np.nan
        with self.assertRaises(ProtocolError):
            errors(x, y)
        d, a = ref_errors(x[:, :3], x[:, 3:], x[:, :3] + [0, 0.1, 0], Rotation.from_euler("z", [0.25]))
        self.assertAlmostEqual(d, 0.1)
        self.assertAlmostEqual(a, 0.25)

    def test_different_calibrations_and_full_orientation(self):
        xyz = np.zeros((6, 64, 3))
        rot = np.broadcast_to(Rotation.from_euler("zyx", [0.2, 0.1, -0.15]).as_matrix(), (6, 64, 3, 3))
        for longitudinal in (1.312, 1.4675):
            offset = np.array([longitudinal, 0.0, 0.9])
            p, c = candidate_geometry(xyz, rot, offset, sdk_to_rig)
            self.assertEqual(p[1, 3, 0], 0.0)
            np.testing.assert_allclose(c[1, 3], Rotation.from_matrix(rot[1, 3]).apply(offset))

    def test_navigation_gap_freezes_progress_only(self):
        route = np.array([[0.0, 0, 0], [np.nan] * 3, [8.0, 0, 0]])
        ctx = route_progress(route, np.zeros(3), np.zeros((6, 64, 3)))
        self.assertFalse(ctx.available)
        self.assertEqual(ctx.ranking_terms, (0.0,) * 6)
        self.assertEqual(set(ctx.issues), {"route_gap"})

    def test_risk_does_not_trigger_edge_fallback(self):
        ctx = route_progress(np.zeros((1, 3)), np.zeros(3), np.zeros((6, 64, 3)))
        obs = np.full((6, 64), 10.0)
        obs[np.arange(6), [4, 8, 3, 2, 40, 18]] = 0.5
        batch = dict(
            scope="session",
            t_us=100,
            poses=np.zeros((6, 64, 3)),
            known=True,
            layers={"obs": obs, "road": np.full_like(obs, 2.0)},
        )
        args = dict(
            scope="session",
            t_us=100,
            edge_idx=0,
            initial=Initial(0.0, 0.0, 0.0),
            progress=ctx,
            scoring=scoring,
        )
        k, s = rank_for_shadow(batch, **args)
        self.assertEqual(k, 4)
        self.assertEqual(s.first_collision_tick[k], 41)
        batch["known"] = False
        with self.assertRaises(ProtocolError):
            rank_for_shadow(batch, **args)
        with self.assertRaises(ProtocolError):
            rank_for_shadow(batch | {"known": True}, **(args | {"scope": "other"}))

    def test_physical_verification_does_not_depend_on_winner_label(self):
        cand = [
            dict(
                k=str(k),
                edge=str(int(k == 2)),
                first_c="0",
                first_r="0",
                obs_min="10",
                road_min="2",
                F="True",
                progress="1",
                comfort="1",
                Q="1",
                S="100",
                safety="1",
            )
            for k in range(6)
        ]
        self.assertEqual(independent_scores(cand, 2), 2)
        cand[2]["S"] = "99"
        with self.assertRaises(ValueError):
            independent_scores(cand, 2)
