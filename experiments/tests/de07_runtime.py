"""Exercise the staged planning modules with synthetic timed vehicle poses."""

import unittest
from types import SimpleNamespace

import numpy as np

import dynamics
import progress_score as ps
import scoring
from step_C.online_c02.navigation import route_progress
from step_E.st_e02.planner import Planner


def paths(lengths):
    x = np.asarray(lengths, dtype=float)[..., None] * (np.arange(1, 65) / 64)
    return np.stack([x, np.zeros_like(x)], axis=-1)


class ProgressLength(unittest.TestCase):
    start = (0.0, 0.0)
    originals = paths([36, 38, 39, 39, 40, 60])

    def test_six_originals(self):
        ctx = ps.freeze_lengths(self.start, self.originals)
        self.assertEqual(ctx.reference_m, 39)
        np.testing.assert_allclose(ctx.scores, [36 / 39, 38 / 39, 1, 1, 1, 1])
        uneven = ps.freeze_lengths(self.start, paths([1, 3, 5, 9, 12, 20]))
        self.assertEqual(uneven.reference_m, 7)

    def test_first_step_turn_and_stop(self):
        future = np.tile([13.0, 24.0], (64, 1))
        future[0] = [13, 20]
        self.assertEqual(ps.trajectory_lengths_m([10, 20], future), 7)

    def test_zero_reference(self):
        ctx = ps.freeze_lengths(self.start, paths([0, 0, 0, 0, 0, 3]))
        self.assertEqual(ctx.scores, (1.0,) * 6)

    def test_one_meter_floor(self):
        ctx = ps.freeze_lengths(self.start, paths([0, 0.25, 0.5, 0.5, 0.75, 1]))
        np.testing.assert_allclose(ctx.scores, [0.5, 0.75, 1, 1, 1, 1])

    def test_retimed_paths_keep_original_reference(self):
        ctx = ps.freeze_lengths(self.start, self.originals)
        partial = paths(39)
        partial[32:] = partial[31]
        self.assertEqual(ps.score_lengths(ctx, self.start, partial), 0.5)
        batch = np.stack([partial, paths(0), paths(80)])
        np.testing.assert_allclose(
            ps.score_lengths(ctx, self.start, batch), [0.5, 0, 1]
        )
        self.assertEqual(ctx.reference_m, 39)

    def test_invalid_geometry(self):
        for bad in (
            self.originals[:5],
            self.originals[:, 1:],
            np.zeros((6, 64, 3)),
            np.full((6, 64, 2), np.nan),
        ):
            with self.assertRaises(ValueError):
                ps.freeze_lengths(self.start, bad)
        for start in ((0, 0, 0), (np.inf, 0)):
            with self.assertRaises(ValueError):
                ps.trajectory_lengths_m(start, paths(12))

    def test_selection_and_rescoring(self):
        off = np.array([1.5, -0.1, 0.0])
        xyz = np.pad(self.originals, ((0, 0), (0, 0), (0, 1)))
        rot = np.broadcast_to(np.eye(3), (6, 64, 3, 3))
        ratio = [36 / 39, 38 / 39, 1, 1, 1, 1]
        for nav in (
            None,
            np.empty((0, 3)),
            np.zeros((1, 3)),
            np.array([[0, 0, 0], [4, 0, 0]]),
        ):
            ctx = route_progress(nav, off, xyz + rot @ off)
            self.assertEqual(ctx.reference_m, 39)
            np.testing.assert_allclose(ctx.scores, ratio)
        initial = dynamics.Initial(39 / 6.4, 0.0, 0.0)
        far = np.full((6, 64), 20.0)
        scores = scoring.score(xyz, initial, far, far, ctx, signed_o=far, signed_r=far)
        np.testing.assert_allclose(scores.progress_term, ratio)

        def query(x, r):
            return {
                k: np.full(x.shape[:2], 0 if k in ("om", "rm") else 20.0)
                for k in ("om", "rm", "obs", "road", "box_o", "box_r")
            }

        p = Planner.__new__(Planner)
        p.z = dict(xyz=xyz, rot=rot, sent=2, times=np.arange(1, 65) * 100000)
        p.w = SimpleNamespace(off=off, query=query)
        p.initial, p.ctx, p.tree, p.p_raw = initial, ctx, {}, False
        profile = np.array([0, 60]), np.array([5, 5]), np.zeros(2)
        parent = p.evaluate("P", profile)[0][0]
        np.testing.assert_allclose([parent["advance"], parent["progress"]], [39, 1])
        half = xyz[2:3].copy()
        half[:, 32:] = half[:, 31:32]
        axis = SimpleNamespace(
            L=39.0,
            ref=np.r_[0.0, half[0, :, 0]],
            at=np.arange(65),
            pose=lambda s, t: (half, rot[2:3], np.zeros_like(s), np.zeros_like(s)),
        )
        result = p.evaluate("Z0", profile, axis)[0][0]
        np.testing.assert_allclose(
            [result["advance"], result["progress"], p.ctx.reference_m], [19.5, 0.5, 39]
        )


if __name__ == "__main__":
    unittest.main()
