import unittest
import numpy as np
from step_E.path_cost import (Layer, Rejected, deform, footprints, margin_terms,
                              path_cost, point_in_box_depth)
from step_E.examples import straight, wall_example


class Spatial(unittest.TestCase):
    def setUp(self):
        self.p = straight()
        self.ok = np.ones(len(self.p.u), dtype=bool)
        self.clear = self.layer(np.inf)

    def layer(self, gap, raw=None):
        g = np.broadcast_to(np.asarray(gap, dtype=float), self.ok.shape).copy()
        grid = np.maximum(0, g) if raw is None else np.full_like(g, raw)
        return Layer(grid, g, self.ok.copy())

    def test_zero_recovers_parent(self):
        np.testing.assert_allclose(self.p.s, self.p.u)
        self.assertEqual(path_cost(self.p, self.clear, self.clear)['J'], 0.)

    def test_fixed_initial_free_terminal(self):
        p = straight(controls=[.3]*8)
        np.testing.assert_allclose(p.rear[0], [0.,0.])
        self.assertEqual(p.yaw[0], 0.)
        self.assertEqual(p.kappa[0], 0.)
        self.assertAlmostEqual(p.offset[-1], .3)
        self.assertAlmostEqual(p.yaw[-1], 0.)
        self.assertGreater(p.s[-1], self.p.s[-1])

    def test_path_independent_of_timing(self):
        # Two different speed histories on the same polyline. Remove repeated stops,
        # recompute spatial arc coordinates and interpolate on the same grid.
        def use(timescale):
            x = np.r_[0., 30.*np.linspace(0., 1., 65)**timescale]
            xy = np.c_[x, x*0]
            dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
            u = np.linspace(0., dist[-1], 121)
            interp = np.interp(u, np.unique(dist), np.unique(x))
            p = deform(u, np.c_[interp,interp*0], 0.*u, 0.*u, [.4]*8)
            return path_cost(p,self.clear,self.layer(.31+p.offset))['J']
        self.assertAlmostEqual(use(1), use(2), places=12)

    def test_circle_normal_offset(self):
        u = self.p.u
        yaw = u/20
        xy = np.c_[20*np.sin(yaw),20*(1-np.cos(yaw))]
        p = deform(u, xy, yaw, .05+u*0, [.6]*8)
        self.assertAlmostEqual(p.kappa[0], .05)
        self.assertAlmostEqual(p.kappa[-1], 1/19.4)
        self.assertAlmostEqual(p.yaw[-1], yaw[-1])

    def test_priority_even_for_bad_road(self):
        road = path_cost(self.p, self.clear, self.layer(-.8))
        obs = path_cost(self.p, self.layer(.5), self.clear)
        both = path_cost(self.p, self.layer(.5), self.layer(.5))
        self.assertLess(road['J'], obs['J'])
        self.assertLess(obs['J'], both['J'])
        self.assertEqual([road['tier'], obs['tier'], both['tier']], [1,2,3])

    def test_no_double_margin_and_equality(self):
        self.assertEqual(path_cost(self.p,self.layer(.5001),self.layer(.7))['tier'],0)
        self.assertEqual(path_cost(self.p,self.layer(.50),self.layer(.7))['tier'],2)
        np.testing.assert_allclose(margin_terms([.5,.4,.25,0.,-.1]),[0,.04,.25,1,1.44])
        self.assertEqual(path_cost(self.p,self.layer(10),self.layer(2))['J'],0.)

    def test_grid_defines_band_and_metric_shapes_search(self):
        n = path_cost(self.p,self.clear,self.layer(.31, .25))
        f = path_cost(self.p,self.clear,self.layer(.36, .25))
        self.assertEqual(n['tier'],f['tier'])
        self.assertLess(f['J'],n['J'])
        self.assertEqual(path_cost(self.p,self.clear,self.layer(.51, .50))['tier'],1)

    def test_fixed_start_does_not_trigger(self):
        l = self.layer(2.)
        l.grid_m[0] = l.gap_m[0] = 0.
        self.assertEqual(path_cost(self.p,self.clear,l)['J'],0.)

    def test_duration_in_space(self):
        a = np.full_like(self.p.u, 1.)
        a[1:4] = .3
        b = a.copy()
        b[1:54] = .3
        self.assertLess(path_cost(self.p,self.clear,self.layer(a))['J'],
                        path_cost(self.p,self.clear,self.layer(b))['J'])

    def test_sampled_intrusion_proxy(self):
        self.assertAlmostEqual(point_in_box_depth([[0.,.6],[1.,.8]], [2.,.9]), .3)
        full = path_cost(self.p,self.clear,self.layer(-.3))
        touch = path_cost(self.p,self.clear,self.layer(0.))
        self.assertGreater(full['J'],touch['J'])

    def test_recovery(self):
        a,b,c = [wall_example(d) for d in [-.2,0.,.3]]
        self.assertEqual([a['grid_hit'],b['grid_hit'],c['grid_hit']], [1,1,1])
        self.assertLess(c['J'],b['J'])
        self.assertLess(b['J'],a['J'])

    def test_unknown_and_ambiguous_are_rejected(self):
        bad = self.layer(np.inf)
        bad.valid[4] = False
        outside = Layer(self.clear.grid_m, self.clear.gap_m, self.ok, self.p.u==1.)
        for x in (bad,self.layer(np.nan),self.layer(-np.inf),outside):
            with self.assertRaises(Rejected):
                path_cost(self.p,self.clear,x)

    def test_degenerate_and_invalid_trials(self):
        with self.assertRaises(Rejected):
            straight(controls=[2.]*8)
        with self.assertRaises(Rejected):
            straight(2.,[.8]*8)
        with self.assertRaises(Rejected):
            deform(np.zeros(3), np.zeros((3,2)), np.zeros(3), np.zeros(3), np.zeros(8))

    def test_body_centre(self):
        r = footprints(self.p, 4., 2., [1.25, .02])
        np.testing.assert_allclose(r[0].mean(axis=0), [1.25,.02])
        np.testing.assert_allclose(r[0,0], [-.75,-.98])


if __name__=='__main__':
    unittest.main()
