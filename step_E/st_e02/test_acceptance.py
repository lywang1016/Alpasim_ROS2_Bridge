"""Acceptance and query regression using only synthetic bodies and map samples."""

import unittest

import numpy as np

from ..stomp_e01.layers import Map
from .geometry import World, matrices
from .planner import final


def fixture():
    x = np.linspace(-90, 240, 331)
    left = np.c_[x, 5.0 + 0 * x, 0 * x]
    right = left * [1.0, -1.0, 1.0]
    mp = Map(
        np.r_[left, right],
        [0, len(x), 2 * len(x)],
        left * [1.0, 0.0, 1.0],
        [-100.0, -100.0, -5.0, 260.0, 100.0, 5.0],
    )
    z = dict(
        t0=0,
        times=np.arange(1, 65) * 100000,
        actors=np.tile([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (64, 2, 1)),
        keys=np.array(["A", "B"]),
        sizes=np.array([[2.0, 2.0, 1.0], [2.0, 2.0, 1.0]]),
        rig=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
    )
    z["actors"][:, 1, 0] = 12.0
    return z, mp


class Acceptance(unittest.TestCase):
    def test_s_t_split_and_recheck(self):
        z, mp = fixture()
        w = World(z, mp, np.array([2.13, 2.0, 1.0]), np.zeros(3))
        s = np.linspace(0, 16, 129)
        x = np.zeros((len(s), 64, 3))
        x[:, :, 0] = s[:, None]
        query = w.query(x, matrices(np.zeros_like(x[:, :, 0])))
        self.assertEqual(np.sum(np.diff(query["obs"][:, 0] <= 0)), 4)
        coarse = query["obs"][::2, 0]
        mask = (coarse[:-1] > 0.5) & (coarse[1:] <= 0.5)
        self.assertTrue(mask.any())
        self.assertFalse(query["rm"].any())
        # Verify that a nearest coarse station can misclassify a buffered query.
        trials = np.arange(0, 16, 0.01)
        xx = np.zeros((len(trials), 64, 3))
        xx[:, :, 0] = trials[:, None]
        exact = w.query(xx, matrices(xx[:, :, 0] * 0))["obs"][:, 0]
        self.assertTrue(
            ((coarse[np.rint(trials * 4).astype(int)] > 0.5) & (exact <= 0.5)).any()
        )

    def test_stationary_future_and_height(self):
        z, mp = fixture()
        z["actors"][-1, 0, 0] = 0.0
        z["actors"][:, 1, :3] = [0.0, 0.0, 4.0]
        w = World(z, mp, np.array([2.0, 2.0, 1.0]), np.zeros(3))
        x = np.zeros((1, 64, 3))
        out = w.query(x, matrices(x[:, :, 0]))
        self.assertTrue((out["obs"][0, :63] > 0.5).all() and out["obs"][0, 63] == 0)
        x[:, :, 0] = 236.0
        self.assertTrue(w.query(x, matrices(x[:, :, 0]))["om"].all())

    def test_tie_p_and_failure(self):
        p = dict(eligible=True, S=20.0, Q=0.91, source="P", reject="")
        t = dict(p, source="G")
        self.assertEqual(final(p, t)["source"], "P")
        self.assertEqual(final(p, dict(t, Q=0.92))["source"], "T")
        self.assertEqual(
            final(dict(p, eligible=False, reject="road"), dict(t, S=2.0))["source"], "T"
        )
        self.assertIsNone(final(dict(p, eligible=False, reject="road"), None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
