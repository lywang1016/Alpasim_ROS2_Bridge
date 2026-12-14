# SPDX-License-Identifier: Apache-2.0
"""Step 6D integration checks with synthetic input, no network, ROS or GPU."""

import io
import shutil
import tempfile
import unittest
import zipfile
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import batch, batch_labels, batch_plan
from auto_annotation.tests import test_maps, test_signals


class EmptyDetector:
    metadata = dict(source="unit-test")

    def __call__(self, image):
        return []


class BatchTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(prefix="Pilot QA ")
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.root = self.base / "Dataset #1"
        self.raw = self.root / "raw"
        self.products = self.root / "annotations" / "test_clip_001"
        self.plans = self.root / "plans"
        self.reports = self.root / "reports"
        self.models = (EmptyDetector(), EmptyDetector())
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def action(self, mode, *options):
        return batch.run(
            batch.parse([mode, str(self.root), "--min-free-gib", "0", *options])
        )

    def fixture(self, n=150):
        f = test_maps.MapTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        test_signals.recording(f, count=n)
        self.raw.mkdir(parents=True, exist_ok=True)

        path = self.raw / f.clip.name
        shutil.copytree(f.clip, path)
        return path, f.pref

    def test_scopes_and_both_known_clips(self):
        counts = Counter(x["split"] for x in batch_plan.cohort()["scenes"])
        self.assertEqual(counts, dict(train=1761, validation=220, test=221))
        for count in [20, 25, 30]:
            plan = batch_plan.cohort(count)
            self.assertEqual(plan, batch_plan.cohort(count))
            self.assertEqual(len({r["scene_id"] for r in plan["scenes"]}), count)
            self.assertEqual(
                len({(r["split"], r["hf_revision"]) for r in plan["scenes"]}), 6
            )
            self.assertTrue(plan["scenes"][0]["scene_id"].startswith("clipgt-00040136"))
            self.assertTrue(plan["scenes"][1]["scene_id"].startswith("clipgt-000525f6"))
        self.assertEqual(
            Counter(x["split"] for x in batch_plan.cohort(25)["scenes"]),
            dict(train=20, validation=3, test=2),
        )

    def test_record_exact_set_or_abort(self):
        path = self.plans / "pilot.json"
        self.assertEqual(self.action("plan"), 0)
        self.assertFalse(self.raw.exists())
        items = [
            (r["scene_id"], dict(candidates=[dict(uuid=r["preferred_artifact_uuid"])]))
            for r in batch_plan.cohort()["scenes"]
        ]
        only = batch_plan.restrict(items, path)
        self.assertEqual(len(only), 25)
        with self.assertRaises(ValueError):
            batch_plan.restrict(only[1:], path)
        only[2][1]["candidates"][0]["uuid"] = "mismatch"
        with self.assertRaises(ValueError):
            batch_plan.restrict(only, path)

    def test_plan_change_never_expands(self):
        self.assertEqual(self.action("plan", "--count", "20"), 0)
        with self.assertRaises(ValueError):
            self.action("plan", "--count", "25")
        path = self.plans / "pilot.json"
        self.assertEqual(self.action("plan"), 0)
        plan = ci.read_json(path)
        self.assertEqual(len(plan["scenes"]), 20)
        plan["scenes"].pop()
        ci.atomic_json(path, plan)
        with self.assertRaises(ValueError):
            self.action("plan")

    def test_unmounted_and_locked(self):
        with self.assertRaises(ValueError):
            self.action("plan", "--require-mount", str(self.base))
        self.assertFalse(self.root.exists())
        with ci.ExclusiveLease(self.root / "batch.lock"), self.assertRaises(
            RuntimeError
        ):
            self.action("plan")
        with self.assertRaises(ValueError):
            self.action("verify")

    def test_failure_accounting(self):
        (self.raw / "test_clip_202.tmp").mkdir(parents=True)
        with patch.object(batch, "capture", return_value=1) as record, patch.object(
            batch_labels, "load_models", return_value=self.models
        ):
            self.assertEqual(self.action("pilot"), 1)
            self.assertEqual(record.call_count, 1)
            self.assertEqual(record.call_args.args[1], self.plans / "pilot.json")
        d = self.reports / "pilot"
        s = ci.read_json(d / "summary.json")
        self.assertEqual(s["result"], "INCOMPLETE")
        self.assertEqual(s["ignored_tmp"], 1)
        self.assertEqual(s["statuses"], dict(missing=25))
        with zipfile.ZipFile(d / "audit.zip") as z:
            self.assertEqual(set(z.namelist()), {"clips.csv", "summary.json"})
        self.assertFalse((self.plans / "all.json").exists())

    def test_separate_full_stages(self):
        with patch.object(batch, "capture", return_value=1) as record, patch.object(
            batch_labels, "load_models", side_effect=AssertionError("unexpected models")
        ) as loader:
            self.assertEqual(self.action("collect"), 1)
            loader.assert_not_called()
            self.assertEqual(record.call_args.args[1], self.plans / "all.json")
        with patch.object(batch, "capture") as record, patch.object(
            batch_labels, "load_models", return_value=self.models
        ):
            self.assertEqual(self.action("annotate"), 1)
            record.assert_not_called()
            s = ci.read_json(self.reports / "annotate/summary.json")
            self.assertEqual(s["statuses"], dict(missing=2202))

    def test_coverage_and_decoding(self):
        clip, pref = self.fixture(149)
        with self.assertRaisesRegex(ValueError, "coverage"):
            batch_labels.inspect(clip, pref)
        jpeg = clip / "cameras/rear_right/000000.jpg"
        jpeg.write_bytes(bytes(jpeg.stat().st_size))
        with self.assertRaisesRegex(ValueError, "camera image"):
            batch_labels.inventory(clip, raw=True, decode=True)

    def test_annotation_resume_corruption_and_failed_rebuild(self):
        clip, pref = self.fixture()
        src = batch_labels.inspect(clip, pref, decode=True)
        version = batch_labels.recipe(self.models)
        first, status = batch_labels.publish(
            src, self.root, self.models, version, False
        )
        self.assertEqual(status, "annotated")
        with patch.object(
            batch_labels, "control_labels", side_effect=RuntimeError("fail inference")
        ):
            self.assertEqual(
                batch_labels.publish(src, self.root, self.models, version, False),
                (first, "reused"),
            )
            with self.assertRaisesRegex(RuntimeError, "fail inference"):
                batch_labels.publish(
                    src, self.root, self.models, version, False, replace=True
                )
        self.assertEqual(first, batch_labels.validate(src, self.products))
        self.assertFalse(list(self.products.parent.glob(".building-*")))
        with np.load(self.products / "scene_bev.npz", allow_pickle=False) as grid:
            self.assertEqual(grid["packed"].shape, (150, 15, 256, 32))
            self.assertEqual(grid["stamp_ns"][0], src.frames[0]["stamp_ns"])
            self.assertEqual(
                grid["channels"][-4:].tolist(),
                ["vehicle", "pedestrian", "cycle", "other"],
            )
        changed = dict(version, opencv="different")
        with self.assertRaises(ValueError):
            batch_labels.validate(src, self.products, changed)
        path = self.products / "scene_frames.jsonl"
        path.write_bytes(path.read_bytes()[:-15])
        with self.assertRaises(ValueError):
            batch_labels.validate(src, self.products)
        with self.assertRaises(ValueError):
            batch_labels.check_alignment(src, self.products)
        args = batch.parse(["pilot", str(self.root), "--rebuild-invalid"])
        row = dict(clip_id=clip.name)
        batch.process(args, row, pref, self.models, version, True)
        self.assertEqual(row["status"], "annotated")
        self.assertTrue((self.products / "fusion/index.html").exists())
        self.assertEqual(len(list((self.root / "archive").iterdir())), 1)
        self.assertEqual(
            batch_labels.inventory(clip, raw=True)["sha256"], src.metrics["raw_sha256"]
        )

    def test_ctrl_c_and_missing_are_not_pass(self):
        with patch.object(
            batch, "capture", side_effect=KeyboardInterrupt
        ), patch.object(batch_labels, "load_models", return_value=self.models):
            self.assertEqual(self.action("pilot"), 130)
        self.assertEqual(
            ci.read_json(self.reports / "pilot/summary.json")["result"], "INCOMPLETE"
        )
