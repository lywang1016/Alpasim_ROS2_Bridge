import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from batch_results import NUMERATORS, budget, diff_steps, rates, resources
from geometry_support import mesh_support


class ExportTests(unittest.TestCase):
    def test_mesh_levels_reversed_orientation_and_holes(self):
        ground = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]])
        deck = np.array([[0.0, 0.0, 4.0], [10.0, 0.0, 4.0], [0.0, 10.0, 4.0]])
        vertices = np.r_[ground, deck]
        faces = np.array([[0, 1, 2], [5, 4, 3], [0, 1, 0]])
        probes = np.array(
            [
                [0.125, 0.125, 0.125],
                [0.125, 0.125, 4.1],
                [3.0, 3.0, 3.8],
                [-2.0, 0.0, 0.0],
            ]
        )
        error, span, n, degenerate = mesh_support((vertices, faces), probes)
        np.testing.assert_allclose(error, [0, 0.1, 0.2, np.nan], equal_nan=True)
        np.testing.assert_allclose(span, [3.875, 3.875, 0.0, np.nan], equal_nan=True)
        self.assertEqual(n.tolist(), [2, 2, 1, 0])
        self.assertEqual(degenerate, 1)

    def test_bounds_of_first_fork_include_length_change(self):
        self.assertIsNone(diff_steps([1, 2], [1, 2])["first_step"])
        self.assertEqual(diff_steps([4, 2], [1, 2])["first_step"], 0)
        self.assertEqual(diff_steps([1], [1, 2])["first_step"], 1)
        self.assertEqual(diff_steps([1, 2], [1, 3, 4])["unequal"], 2)

    def test_no_mileage_and_no_event(self):
        row = {"eligible": True, "exposure_km": 0.0, **dict.fromkeys(NUMERATORS, 0)}
        rates(row)
        self.assertIsNone(row["ever_time_per_1000km"])
        row["exposure_km"] = 2.0
        rates(row)
        self.assertEqual(row["ever_time_per_1000km"], 0.0)
        self.assertIsNone(row["ever_time_km_per_event"])

    def test_numerator_subset(self):
        row = {"eligible": True, "exposure_km": 0.2, **dict.fromkeys(NUMERATORS, 0)}
        row.update(any_time_count=2, ever_time_count=1)
        rates(row)
        self.assertEqual(row["ever_time_per_1000km"], 5000.0)
        self.assertEqual(row["any_time_km_per_event"], 0.1)
        row["onset_time_count"] = 2
        with self.assertRaises(ValueError):
            rates(row)

    def test_outside_symlink_and_duplicate_hardlinks(self):
        with TemporaryDirectory() as temp:
            d = Path(temp)
            source = d / "asset"
            source.write_bytes(b"X" * 102400)
            job = d / "job"
            trace = job / "trace"
            trace.mkdir(parents=True)
            (trace / "data").write_bytes(b"T" * 5000)
            os.link(trace / "data", trace / "duplicate")
            link = job / "cache"
            link.symlink_to(source)
            out = resources(job, "report", "qc")
            self.assertEqual(out["run_logical_bytes"], 5000 + link.lstat().st_size)
            self.assertEqual(out["trace_logical_bytes"], 5000)

    def test_projected_costs_do_not_count_repeat_asset(self):
        rows = [
            {
                "category": "有效运行",
                "launcher_wall_s": v,
                "incl_review_est_s": v + 10,
                "run_allocated_bytes": 2**29,
            }
            for v in [10, 30]
        ]
        rows.append(
            {
                "category": "新增唯一缓存",
                "new_cache_allocated_bytes": 2**30,
                "downloads": 1,
                "download_s": 12,
            }
        )
        avg = next(
            r for r in budget(rows) if r["projected_n"] == 100 and r["bound"] == "mean"
        )
        self.assertAlmostEqual(avg["projected_launch_h"], 2000 / 3600)
        self.assertAlmostEqual(avg["projected_with_checks_h"], 3000 / 3600)
        self.assertEqual(avg["projected_run_GiB"], 50.0)
        self.assertEqual(avg["projected_cache_all_new_GiB"], 100.0)
        self.assertEqual(avg["projected_cache_all_hit_GiB"], 0.0)


if __name__ == "__main__":
    unittest.main()
