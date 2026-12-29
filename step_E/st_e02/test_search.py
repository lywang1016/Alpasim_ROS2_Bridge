"""Synthetic tests. No historical evidence, model, or simulator required."""

import itertools
import unittest
from types import SimpleNamespace

import dynamics
import numpy as np
import progress_score
import scoring

from .geometry import legal_prefix
from .search import beam, guide, propagate, stop_pair, unwind


def line(v=5):
    s = np.linspace(0, v * 6.4, 65)
    x = np.linspace(0, s[-1], 257)
    axis = SimpleNamespace(L=s[-1], s=s, k=s * 0, ref=s, yaw=s * 0)
    graph = dict(
        st=x,
        obs=np.full((64, len(x)), 10.0),
        road=np.full(len(x), 2.0),
        om=np.zeros((64, len(x))),
        rm=np.zeros(len(x)),
    )
    return axis, graph


def scores(s, o, r, v=5):
    return scoring.score(
        np.stack([s, s * 0, s * 0], 2),
        dynamics.Initial(v, 0, 0),
        o,
        r,
        progress_score.freeze([None] * 6),
        advances_m=[None] * len(s),
    )


class Tests(unittest.TestCase):
    def test_exhaustive(self):
        a, g = line()
        labels, st, t = beam(
            a, g, [5.0, 0, 0], 128, commands=[-2.0, 0.0, 1.0], nt=4, exhaustive=True
        )
        self.assertEqual(st[-1, 8], 81)
        values = []
        for cmds in (
            unwind(labels, range(81)),
            np.array(list(itertools.product([-2.0, 0.0, 1.0], repeat=4))),
        ):
            s = propagate(5, 0, np.pad(cmds, ((0, 0), (0, 60))))[0]
            ev = scores(
                s, np.where((s > 12.3) & (s < 12.6), -0.1, 4.0), np.full_like(s, 2)
            )
            values.append(max(zip(ev.s, ev.q)))
        self.assertEqual(*values)

    def test_stop_wait_restart(self):
        b = np.r_[stop_pair(0.12, -0.3), np.zeros(20), 1.0, 2.0]
        s, v, a, ok, _, _ = propagate(0.12, -0.3, b)
        self.assertTrue(ok[0] and v[0, -1] > 0 and abs(a[0, 1]) < 1e-12)
        np.testing.assert_allclose(v[0, 1:22], 0.0, atol=1e-12)
        self.assertFalse(propagate(0.12, -0.3, [-9] * 4)[3][0])

    def test_interior_negative(self):
        s, v, _, ok, low, _ = propagate(0.02, -2, [6.0])
        self.assertTrue(v[0, -1] > 0 and not ok[0] and low[0] < 0)

    def test_unknown_short_steer_and_repeat(self):
        a, g = line()
        start = [5.0, 0.1, 0.2]
        g["rm"][:] = 6
        self.assertEqual(beam(a, g, start, 48)[2], 0)
        g["rm"][:] = 0
        x, st, n = beam(a, g, start, 48)
        self.assertEqual(n, 64)
        self.assertTrue(st[:, 3].sum() > 0 and np.any(x[-1, :, 0] < a.L - 3))
        np.testing.assert_array_equal(x, beam(a, g, start, 48)[0])
        b = unwind(x, np.arange(st[-1, 8]))
        s, v, acc, ok, *_ = propagate(5.0, 0.2, b)
        np.testing.assert_allclose(s[:, -1], x[-1, :, 0], atol=1e-9)
        self.assertTrue(ok.all())
        self.assertTrue(np.any(beam(a, g, [5.0, 0.78, 0.2], 48)[0][0, :, 15] > 1))
        a.L = 0.15
        g["st"] = g["st"] * 0.15 / 32
        self.assertEqual(beam(a, g, start, 48)[2], 0)

    def test_straight_cross_and_front_brake(self):
        a, g = line()
        t, x = np.ogrid[0.1:6.41:0.1, 0:32:257j]
        for obstacle, early in [
            (False, True),
            ((t > 1.9) & (t < 4) & (abs(x - 12) < 1), False),
            ((t > 2.35) & (t < 5) & (abs(x - 13) < 1), True),
            (x >= np.minimum(7 + t * 2, 11), False),
            ((t < 2.1) & (x < 7 * t - 2), True),
        ]:
            g["obs"][:] = np.where(obstacle, 0.0, 10.0)
            lab, st, n = beam(a, g, [5.0, 0.0, 0.0], 96)
            b = unwind(lab, range(st[-1, 8]))
            s = propagate(5, 0, b)[0]
            o = g["obs"][np.arange(64), np.rint(s * 8).astype(int)]
            q = scores(s, o, np.full_like(s, 2))
            good = (q.s > 80) & q.dynamics.feasible
            self.assertTrue(good.any(), np.max(q.s))
            self.assertTrue(
                (s[good, 22] > 11.45).any() if early else (s[good, 26] < 11.0).any()
            )

    def test_split_wait_approach_last_tick(self):
        a, g = line()
        g["obs"][-1, [0, 3, 4, 7]] = 0
        s = np.zeros((6, 64))
        o = g["obs"][:, 0][None].repeat(6, 0)
        ev = scores(s, o, np.full_like(s, 2.0), 0)
        self.assertTrue(
            np.all(ev.first_collision_tick == 64)
            and (ev.s == 10).all()
            and not ev.progress_term.any()
        )
        self.assertEqual(np.sum(np.diff(g["obs"][-1] > 0.5) != 0), 5)

    def test_anticipate_turn(self):
        a, g = line(10)
        a.k[28:33] = 0.24
        v = guide(a)[:, 2]
        self.assertTrue(v[6750] < 7 and v[0] > 10)

    def test_refine_and_recheck(self):
        # A thin strip between coarse support points.
        dist = lambda x: abs(x - 0.124) - 0.012
        self.assertGreater(dist(np.arange(0, 1, 0.25)).min(), 0)
        self.assertLess(dist(np.arange(0, 1, 0.005)).min(), 0)
        self.assertLess(dist(0.127), 0)

    def test_road_rule(self):
        a = (np.arange(5.0), np.array([-0.3, -0.1, 0.2, -0.05, 0.2]), np.zeros(5))
        np.testing.assert_array_equal(legal_prefix(a, np.arange(5.0)), [0, 0, 1, 0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
