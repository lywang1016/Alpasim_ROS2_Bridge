import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from a_pilot.capture import input_diagnostics
from a_pilot.telemetry import records

from scene_checks import (
    crossing_zones,
    entrants,
    history_windows,
    passage,
    stopped_intervals,
    surface_check,
)
from serial import gate


class BatchTests(unittest.TestCase):
    def test_blank_surface_is_unknown(self):
        mesh, quality = surface_check(
            [({}, {"category": None, "location": []})], {}, None
        )
        self.assertIsNone(mesh)
        self.assertEqual(quality["status"], "EMPTY_LAYER")
        self.assertIsNone(quality["boundary_valid"])

    def test_crossing_grade_and_tangent(self):
        a = np.array([[-3, 0, 0], [3, 0, 0]])
        b = np.array([[0, -3, 0], [0, 3, 0]])
        self.assertEqual(len(crossing_zones(a, b)), 1)
        self.assertEqual(crossing_zones(a, b + [0, 0, 4]), [])
        self.assertEqual(crossing_zones(a, np.array([[-3, -0.1, 0], [3, 0.1, 0]])), [])

    def test_order_and_overlap(self):
        t = list(np.arange(8) / 10)
        a = [0, 1, 1, 0, 0, 0, 0, 0]
        b = [0, 0, 0, 0, 0, 1, 1, 0]
        self.assertAlmostEqual(passage(a, b, t)["pet_s"], 0.2)
        self.assertEqual(passage(b, a, t)["status"], "other_first")
        self.assertEqual(passage(a, a, t)["status"], "overlap")
        self.assertEqual(passage(a, [False] * 8, t)["status"], "not_both_entered")
        self.assertIsNone(passage(a, a, t)["pet_s"])

    def test_visible_intersection_required(self):
        t = list(np.arange(7) / 10)
        a = [0, 1, 0, 0, 0, 0, 0]
        self.assertEqual(
            passage(a, [None, None, 0, 1, 0, 0, 0], t)["status"], "censored"
        )
        self.assertEqual(
            passage(a, [0, 0, 0, None, 1, 0, 0], t)["status"], "coverage_gap"
        )
        self.assertEqual(
            passage(a, [0, 0, 0, 1, 0, None, None], t)["status"], "ego_first"
        )

    def test_valid_component_boundary_and_frame_check(self):
        triangles = [
            {
                "location": [dict(x=x, y=y, z=0) for x, y in points],
                "category": "normal",
                "egomotion_label_class_id": "ref",
            }
            for points in ([(0, 0), (1, 0), (0, 1)], [(1, 0), (2, 0), (2, 1)])
        ]
        triangles = list(enumerate(triangles))
        lanes = {"L": {"egomotion_label_class_id": "ref"}}
        self.assertTrue(surface_check(triangles, lanes, 0)[1]["boundary_valid"])
        self.assertIsNone(surface_check(triangles, lanes, 0.1)[0])
        triangles[0][1]["egomotion_label_class_id"] = "different"
        self.assertIsNone(surface_check(triangles, lanes, 0)[0])

    def test_actual_durations_and_mask_not_constant(self):
        times = np.arange(89) * 100000
        grid = np.arange(-25, 89) * 100000
        observed = {t: {"EGO": True} for t in grid}
        valid = np.ones((len(grid), 2), bool)
        valid[55:, 0] = False
        slots, rows, r = history_windows(
            {"t_us": times, "gt": np.zeros((89, 3))},
            observed,
            set(grid),
            set(grid),
            set(grid),
            valid,
            grid,
            25,
            np.full(len(grid), -1),
        )
        self.assertEqual(slots.shape, (25, 85))
        self.assertEqual(
            (r["reference_complete"], r["world"], r["constant_actors"]), (25, 25, 0)
        )
        self.assertIsNone(r["observed_surface_complete"])
        self.assertIsNone(r["full_bev_verified"])

    def test_stop_restart_and_right_boundary(self):
        rows = [{"stopped": v} for v in (1, 1, 0, 0, 1)]
        r = stopped_intervals(rows)
        self.assertTrue(r[0]["left_censored"])
        self.assertEqual(r[0]["moving_again_s"], 0.2)
        self.assertEqual(r[1]["stopped_s"], 0)
        self.assertIsNone(r[1]["moving_again_s"])

    def test_entry_velocity_unknown_even_if_static(self):
        grid = np.arange(5) * 100000
        valid = np.array([[0], [0], [0], [1], [1]], bool)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            info = entrants(
                valid,
                grid,
                2,
                [{"id": "x", "label": "test", "static": True}],
                {"x": (300000, 400000)},
                [{"ttc_valid": s} for s in ("False", "False", "True")],
                dest,
            )
            self.assertEqual(info["transitions"], 1)
            with (dest / "entrants.csv").open() as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row["native_velocity_mps"], "")
            self.assertEqual(row["native_velocity_valid"], "False")

    def test_stage_hash_observes_image_and_history(self):
        sample = {
            key: np.arange(9).reshape(3, 3)
            for key in (
                "image_frames",
                "ego_history_rot",
                "ego_history_xyz",
                "camera_indices",
                "absolute_timestamps",
            )
        }
        sample["nav_text"] = ["Go"]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, A_TRACE_DIR=tmp),
        ):
            input_diagnostics(1, sample, 0, 10, 20, 30, 40, 50, 60)
            sample["image_frames"][0, 0] = 1
            input_diagnostics(2, sample, 0, 10, 20, 30, 40, 50, 60)
            a, b = records(Path(tmp), "inputs").values()
            self.assertNotEqual(
                a["hashes"]["image_frames"], b["hashes"]["image_frames"]
            )
            self.assertEqual(a["hashes"]["nav_text"], b["hashes"]["nav_text"])
            self.assertEqual(a["sdk_ms"], 1e-5)

    def test_no_advancement_after_failed_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "qc").mkdir()
            (root / "qc/gate.json").write_text(
                json.dumps({"passed": False, "failed": ["clock"]})
            )
            with self.assertRaises(ValueError):
                gate(root)


if __name__ == "__main__":
    unittest.main()
