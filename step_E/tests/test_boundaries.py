"""Boundary cases where absence of a nearby occupied cell cannot imply safety."""

import unittest

import numpy as np
import shapely as sh

from step_E.path_cost import Rejected
from step_E.stomp_e01.layers import Map, Scene
from step_E.stomp_e01.vector_check import body_corners, rail_depth, static_gap

DIMS = np.array([4.6, 1.9, 1.6])
RIG = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def scene(line, anchor=None, obj=None):
    if anchor is None:
        anchor = [[0, 0, 0]]
    mp = Map(
        np.asarray(line),
        np.array([0, len(line)]),
        np.asarray(anchor),
        [-300, -200, -9, 300, 200, 9],
    )
    boxes = [] if obj is None else [RIG]
    sizes = [] if obj is None else [obj]
    return Scene(
        mp, RIG, DIMS, [0, 0, 0], np.array(boxes).reshape(-1, 7), np.array(sizes).reshape(-1, 3)
    )


def at(points):
    return body_corners(np.asarray(points), np.zeros(len(points)), DIMS)


class BoundaryTests(unittest.TestCase):
    def test_touch_and_detachment(self):
        sc = scene([[0, -9, 0], [0, 9, 0]])
        _, r = sc.query(at([[-3, 0], [0, 0], [3, 0]]), 0.0)
        self.assertTrue(r.gap_m[-1] > 0)
        self.assertEqual(r.suspect_outside.tolist(), [False, False, True])

    def test_disconnected_rail_tip(self):
        sc = scene([[4.35, 0, 0], [7.0, 0, 0]])
        with self.assertRaisesRegex(Rejected, "rm8"):
            sc.query(at([[0, 0]]), 0.0)

    def test_height_transition_and_clear_overpass(self):
        with self.assertRaisesRegex(Rejected, "rm7"):
            scene([[-2, 0, 2.9], [2, 0, 3.1]]).query(at([[0, 0]]), 0.0)
        _, r = scene([[-2, 0, 3.1], [2, 0, 3.1]]).query(at([[0, 0]]), 0.0)
        self.assertEqual(r.gap_m[0], 2.0)

    def test_subpixel_object(self):
        sc = scene([[-6, 3, 0], [6, 3, 0]], obj=[0.01, 0.01, 1])
        with self.assertRaisesRegex(Rejected, "om4"):
            sc.query(at([[0, 0]]), 0.0)

    def test_anchor_threshold(self):
        for d in [6.0, 6.00001]:
            sc = scene([[-9, 20, 0], [9, 20, 0]], anchor=[[-2.3, 0.95 - d, 0], [2.3, 0.95 - d, 0]])
            if d == 6.0:
                self.assertTrue(sc.query(at([[0, 0]]), 0.0)[1].valid.all())
            else:
                with self.assertRaisesRegex(Rejected, "rm6"):
                    sc.query(at([[0, 0]]), 0.0)

    def test_out_of_bev_and_extent(self):
        sc = scene([[-6, 3, 0], [6, 3, 0]])
        with self.assertRaisesRegex(Rejected, "BEV coverage"):
            sc.query(at([[0, -72]]), 0.0)
        sc.map.extent[4] = 3.0
        with self.assertRaisesRegex(Rejected, "rm5"):
            sc.query(at([[0, 0]]), 0.0)

    def test_independent_depth(self):
        line = np.array([[[0, -2], [0, 2]], [[0, 0.75], [5, 0.75]], [[0, 0.95], [4, 0.95]]])
        d = rail_depth(line, np.zeros((3, 3)), np.zeros(3), DIMS)
        np.testing.assert_allclose(d, [0.95, 0.20, 0.0], atol=1.0e-10)
        body = sh.polygons(at([[0.0, 0.0]]))
        self.assertAlmostEqual(static_gap(body, sh.box(0.5, 0.75, 1.0, 1.2), DIMS)[0], -0.2)
