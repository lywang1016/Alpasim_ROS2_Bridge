from unittest import TestCase

import numpy as np
from test_pilot import dataset

from a_pilot import event_qc, metrics


def measure(events, off=(), km=0.1, missing=(), times=None, values=None, complete=True):
    # Each character represents the first actor. Lowercase marks a different actor.
    times = list(range(len(events))) if times is None else times
    snapshots, rows, ttc = [], [], []
    for i, s in enumerate(events):
        d = {
            c.isupper(): {"F": "front", "L": "lateral", "R": "rear"}[c.upper()]
            for c in s
            if c != "."
        }
        front, side, rear = [k in d.values() for k in ("front", "lateral", "rear")]
        snapshots.append((set() if i in missing else {True, False}, d))
        rows.append(
            {
                "ts": times[i] * 100000,
                "t_s": times[i] / 10,
                "collision_any": bool(d),
                "collision_front": front,
                "collision_lateral": side,
                "collision_rear": rear,
                "fault": front or side,
                "offroad": i in off,
            }
        )
        v = values[i] if values else (0.0 if d else 2.0)
        ttc.append(
            {
                "t_s": times[i] / 10,
                "ttc_valid": v is not None,
                "ttc_censored": v == "c",
                "ttc_xy_s": None if v == "c" else v,
            }
        )
    return event_qc.analyze(rows, snapshots, ttc, km, 1.5, 5.0, complete=complete)


class TestEvents(TestCase):
    def test_direction_does_not_split_or_double_rate(self):
        d, p = measure("." * 131 + "L" + "R" * 12 + "F" * 6 + "." * 28, missing=(150,))
        self.assertEqual(len(p), 19)
        self.assertEqual(d["legacy_fault_flag_blocks"], 2)
        self.assertEqual(d["pair_episodes"], {"total": 1, "at_onset": 1, "ever": 1})
        self.assertEqual(d["pair_details"][0]["right_reason"], "actor_absent")
        self.assertEqual(d["exposure"]["fault_or_off_per_1000km"], 10000)
        self.assertTrue(d["rollout"]["fault"])

    def test_same_time_distinct_actors_and_direction(self):
        d, p = measure([".", "R", "Rf", "f", "."])
        self.assertEqual(d["collision_time_blocks"]["total"], 1)
        self.assertEqual(d["pair_episodes"], {"total": 2, "at_onset": 1, "ever": 1})
        self.assertCountEqual([r["pair_fault"] for r in p if r["t_s"] == 0.2], [1, 0])
        self.assertEqual(d["exposure"]["fault_or_off_at_onset_count"], 0)

    def test_same_actor_reappears_after_separation(self):
        d, _ = measure(".LR..RF.")
        self.assertEqual(d["pair_episodes"], {"total": 2, "at_onset": 1, "ever": 2})
        self.assertFalse(d["pair_details"][0]["right_censored"])

    def test_offroad_bridges_two_contacts(self):
        d, _ = measure(".RR.R.", off=[2, 3])
        self.assertEqual(d["pair_episodes"]["total"], 2)
        self.assertEqual(d["pair_episodes"]["ever"], 0)
        self.assertEqual(d["collision_or_offroad_time_blocks"]["total"], 1)
        self.assertEqual(d["collision_or_offroad_time_blocks"]["ever"], 1)
        self.assertEqual(d["collision_or_offroad_time_blocks"]["at_onset"], 0)

    def test_unknown_actor_is_not_assigned(self):
        with self.assertRaises(ValueError):
            measure(".R.", missing=[1])
        with self.assertRaises(ValueError):
            event_qc.contact_pairs([0], [({"x"}, {"x": "rear"})], [True], [True])

    def test_exposure_zeros(self):
        empty = measure("...")[0]["exposure"]
        self.assertEqual(empty["km"], 0.1)
        self.assertEqual(empty["any_or_off_per_1000km"], 0)
        self.assertIsNone(empty["any_or_off_km_per_episode"])
        zero = measure(".F.", km=0)[0]["exposure"]
        self.assertEqual(zero["km"], 0)
        self.assertIsNone(zero["fault_or_off_per_1000km"])

    def test_clock_gap_and_interruption(self):
        d, _ = measure(".RR.", times=[0, 1, 3, 4])
        self.assertEqual(d["pair_details"][0]["right_reason"], "gap")
        self.assertEqual(d["pair_details"][1]["left_reason"], "gap")
        self.assertFalse(d["exposure"]["eligible"])
        self.assertIsNone(d["exposure"]["km"])
        self.assertEqual(d["ttc"]["full"]["elapsed_s"], 0.2)
        self.assertIsNone(measure("..F", complete=False)[0]["exposure"]["any_or_off_per_1000km"])
        with self.assertRaises(ValueError):
            measure(".FF", times=[0, 1, 1])

    def test_window_edges_and_terminal_low(self):
        d, _ = measure("R..F", values=[2, 2, 2, 0])
        self.assertTrue(d["pair_details"][0]["left_censored"])
        self.assertTrue(d["pair_details"][1]["right_censored"])
        self.assertEqual(d["ttc"]["full"]["first_below_s"], 0.3)
        self.assertEqual(d["ttc"]["full"]["below_s"], 0)
        self.assertTrue(d["ttc"]["full"]["below_any"])
        self.assertIsNone(d["ttc"]["before_first_contact"]["below_share"])

    def test_valid_censored_unknown_and_threshold(self):
        t = measure("...FL..", values=[None, "c", 1.5, 0, None, 1.4, "c"])[0]["ttc"]
        self.assertEqual(t["full"]["valid_s"], 0.4)
        self.assertEqual(t["before_first_contact"]["below_s"], 0)
        self.assertEqual(t["during_contact"]["unknown_s"], 0.1)
        self.assertEqual(t["outside_contact"]["below_s"], 0.1)
        self.assertEqual(t["full"]["censored_samples"], 2)
        self.assertEqual(t["full"]["censored_s"], 0.1)
        self.assertEqual(t["full"]["below_share"], 0.5)
        self.assertIsNone(measure("..", values=[None, None])[0]["ttc"]["full"]["below_s"])
        with self.assertRaises(ValueError):
            measure("..", values=[1, 6])

    def test_matched_origins_and_translation(self):
        x = dataset()
        x["gt"] = x["gt"] + np.array([0.0, 5.0, 0.0])
        m, rows = metrics.plans(x)
        for v in m["matched_windows"]:
            self.assertEqual(v["matched_n"], 114)
            self.assertAlmostEqual(v["matched_ADE_m"], 5)
            self.assertAlmostEqual(v["matched_displacement_ADE_m"], 0)
        self.assertEqual(rows[-1]["t0_box_to_gt_m"], 5)
        self.assertFalse(rows[-1]["matched_64"])

    def test_interior_gap_excludes_root_from_all_matched_sets(self):
        x = dataset()
        x["gt"] = x["gt"].copy()
        x["gt"][64] = np.nan
        m, r = metrics.plans(x)
        self.assertEqual([v["matched_n"] for v in m["matched_windows"]], [49] * 4)
        self.assertIsNotNone(r[0]["ADE_m_10"])
        self.assertFalse(r[0]["matched_64"])
        self.assertTrue(r[65]["matched_64"])
        self.assertIsNone(r[64]["t0_box_to_gt_m"])

    def test_storage_deduplicates_inodes_not_separate_copies(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from a_pilot.qc_storage import inventory

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            live, review, asset = root / "live", root / "review", root / "scene.usdz"
            live.mkdir()
            review.mkdir()
            asset.write_bytes(b"test")
            trace = live / "trace"
            trace.mkdir()
            (trace / "a").write_bytes(b"data")
            (trace / "b").hardlink_to(trace / "a")
            (trace / "c").write_bytes(b"data")
            (live / "link").symlink_to(asset)
            rows = inventory(live, review, asset)
            self.assertEqual(rows["trace"]["regular_bytes"], 8)
            self.assertEqual(rows["trace"]["duplicate_inodes"], 1)
            self.assertEqual(rows["persistent_usdz"]["files"], 1)
            self.assertEqual(rows["launcher_other"]["regular_bytes"], 0)
            self.assertEqual(rows["launcher_other"]["symlinks"], 1)

    def test_technical_failure_excluded(self):
        from a_pilot.score import evaluate_official

        with self.assertRaisesRegex(ValueError, "Technical failure"):
            evaluate_official([], {"n_failed_rollouts": 1}, {}, 177)

    def test_no_valid_terminal_duration(self):
        d, _ = measure("..F", values=[None, None, 0.2])
        t = d["ttc"]["during_contact"]
        self.assertTrue(t["below_any"])
        self.assertEqual(t["first_below_s"], 0.2)
        self.assertEqual(t["elapsed_s"], 0)
        self.assertIsNone(t["below_share"])

    def test_absent_actor_left_and_right(self):
        d, _ = measure(".FR.", missing=[0, 3])
        event = d["pair_details"][0]
        self.assertEqual(
            (event["left_reason"], event["right_reason"]), ("actor_absent", "actor_absent")
        )
        self.assertTrue(event["risk_at_onset"])
        self.assertIsNone(event["confirmed_onset_risk"])
