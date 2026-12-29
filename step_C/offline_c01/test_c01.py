"""Synthetic fixtures. No historical labels or real-scene outcomes."""

import unittest
from common import *
from crosscheck import direct, disk, raw_safety
from grid import environment, evaluate_grid, map_info, cells, closed, sh, distances
from progress_score import freeze, from_waypoints
from dynamics import Initial, evaluate
from scoring import score, choose
from replay import replay


def fixture():
    state = np.tile([0, 0, 1, 0, 0, 0, 1.0], (65, 1, 1))
    state[1, 0, 0] = -81
    edge = np.array([[0.0, -4, 0], [0, 4, 0], [15, -4, 0], [15, 4, 0]])
    return dict(
        actors=state,
        poses=np.zeros((1, 6, 64, 3)),
        centers=np.zeros((1, 6, 64, 3)),
        rig=np.array([[0.0, 0, 0, 0, 0, 0, 1]]),
        offset=np.zeros(3),
        dims=np.array([4.0, 2.0, 2.0]),
        sizes=np.array([[4.0, 2.0, 2.0]]),
        channel=np.array([0]),
        edge=edge,
        split=np.array([0, 2, 4]),
        valid=np.ones(65, bool),
        lane=np.c_[np.arange(-8, 9), np.zeros((17, 2))],
        extent=np.array([-30, -30, -4, 30, 30, 4]),
    )


class Fixtures(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros((6, 64, 3))
        self.st = Initial(0, 0, 0)
        self.x = np.full((6, 64), 10.0)
        self.y = np.full((6, 64), 2.0)
        self.ctx = freeze([None] * 6)

    def test_disk_and_equality(self):
        self.assertEqual(len(disk()), 13)
        for diff, expected in [([2, 0], 1), ([2, 1], 0), ([2, 2], 0), ([0, 2], 1)]:
            self.assertEqual(raw_safety(np.array([[0, 0]]), [np.array([diff])], 10)[2], expected)
        self.x[:, -1] = 0.5
        self.x[4, -1] = 0.75
        s = score(self.p, self.st, self.x, self.y, self.ctx)
        self.assertEqual(s.first_collision_tick.tolist(), [64, 64, 64, 64, 0, 64])
        self.assertEqual(choose(s, 2), 4)

    def test_no_second_inflation(self):
        self.x[:] = 0.75
        s = score(self.p, self.st, self.x, self.y, self.ctx)
        self.assertFalse(s.first_collision_tick.any())
        a = score(self.p, self.st, self.x, self.y, self.ctx, obstacle_hits=self.x <= 0.5)
        np.testing.assert_array_equal(a.s, s.s)

    def test_all_risk_and_ties(self):
        self.x[:] = 0
        self.y[:] = 0
        s = score(self.p, self.st, self.x, self.y, self.ctx)
        self.assertEqual(choose(s, 5), 5)
        self.assertEqual(choose(s), 0)
        self.p[:, 1, 1] = 2
        s = score(self.p, self.st, self.x, self.y, self.ctx)
        self.assertFalse(s.dynamics.feasible.any())
        self.assertEqual(choose(s, 3), 3)

    def test_stationary_and_rotation(self):
        self.assertTrue(evaluate(self.p, self.st).feasible.all())
        self.p[:, 1, 2] = 0.1
        self.assertFalse(evaluate(self.p, self.st).feasible.any())
        c = xy_corners(np.array([[0.0, 0]]), np.array([np.pi / 2]), [4, 2, 1])
        np.testing.assert_allclose(c.max(1), [[1, 2]])

    def test_missing_route_and_projection(self):
        now = np.array([0.0, 0])
        line = np.array([[0.0, 0], [5, 0]])
        c = self.p.copy()
        c[3, -1, 0] = 6
        context = from_waypoints(line, now, c[:, :, :2])
        self.assertFalse(context.available)
        self.assertEqual(context.ranking_terms, (0.0,) * 6)
        self.assertEqual(context.issues[3], "beyond_route_end")

    def test_outside_entry_and_exit(self):
        d = fixture()
        d["actors"][3:5, 0] = np.nan
        d["actors"][5, 0, 0] = -84
        g = environment(d, 0, map_info(d))
        self.assertEqual(g["t"][:3].tolist(), [0, 1, 5])
        self.assertTrue(g["partial"][0])
        o, _ = evaluate_grid(g)
        self.assertEqual(o["obs"][0, :4].tolist(), [10, 0, 10, 10])

    def test_height_contact_and_separation(self):
        d = fixture()
        d["actors"][2, 0, 2] = 2
        d["actors"][3, 0, 2] = 2.01
        o, diag = evaluate_grid(environment(d, 0, map_info(d)))
        self.assertEqual(o["obs"][0, 1:3].tolist(), [0, 10])
        self.assertGreater(diag["z_rejected"], 0)

    def test_missing_map_and_tail(self):
        d = fixture()
        d["valid"][3] = False
        d["valid"] = d["valid"][:8]
        d["edge"][:, 0] += 60
        d["lane"][:, 0] += 60
        o, _ = evaluate_grid(environment(d, 0, map_info(d)))
        self.assertTrue(np.isnan(o["road"]).all())
        self.assertTrue(np.isnan(o["obs"][:, 7:]).all())
        self.assertTrue(np.isnan(o["obs"][:, 2]).all())
        z = dict(
            run=np.array(["TEST"]),
            step=np.array([0]),
            t0_us=np.array([1]),
            edge_idx=np.array([2]),
            v0=np.array([0.0]),
            delta0=np.array([np.nan]),
            a0=np.array([np.nan]),
            poses=self.p[None],
            advance=np.ones((1, 6)),
            obs=self.x[None],
            road=o["road"][None],
        )
        idx = [dict(run="TEST", step="0", t0_us="1", edge_idx="2")]
        result, _ = replay(z, idx)
        self.assertIsNone(result[0]["winner"])

    def test_grid_touch_and_far(self):
        box = sh.get_coordinates(sh.box(-1, -1, 1, 1))
        for dx, expected in [(2.0, 0.25), (2.25, 0.5), (7.25, 5.5), (11.5, 9.75)]:
            b = box + [dx, 0]
            self.assertTrue(sh.Polygon(box).intersects(sh.Polygon(b)) == (dx == 2))
            d = distances(box[None, :4], b[None, :4], np.empty((0, 2, 2)), [(0, 1)])
            self.assertEqual(d[0], expected)
        self.assertEqual(len(cells(sh.get_coordinates(sh.box(240, 0, 241, 1)))), 0)
        self.assertFalse(len(cells(sh.get_coordinates(sh.box(-80.01, 0, -80, 1)))))

    def test_thin_target_and_line(self):
        self.assertEqual(len(cells(sh.get_coordinates(sh.box(0, 0, 0.02, 0.1)))), 0)
        p = sh.LineString([[-3.1, 0.01], [1.32, 0.01]])
        self.assertEqual(set(map(tuple, direct(p, True))), set(map(tuple, cells(sh.get_coordinates(p)))))
        self.assertGreater(len(cells(sh.get_coordinates(p))), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
