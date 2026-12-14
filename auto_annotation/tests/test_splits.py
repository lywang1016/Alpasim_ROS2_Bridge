# SPDX-License-Identifier: Apache-2.0
"""Small offline fixtures for the JEPA split audit."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import pandas as pd

from auto_annotation import splits as audit


def uid(n):
    return str(UUID(int=n))


def scene(n):
    return "clipgt-" + uid(n)


class SplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "capture dir"
        self.manifest = self.raw / "capture_control/candidates.csv"
        self.manifest.parent.mkdir(parents=True)
        self.suites = {
            "curated_train": {scene(n): uid(100 + n) for n in (1, 2, 3, 5)},
            "curated_val": {scene(4): uid(104)},
            "public_2601_eval_filtered": {scene(2): uid(202)},
        }
        # 105 is the artifact of scene 5. Its accidental presence in train
        # must not assign scene 5 to train.
        self.labels = {
            uid(1): "test",
            uid(2): "train",
            uid(3): "train",
            uid(4): "alpasim",
            uid(105): "train",
        }
        with self.manifest.open("w", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(
                "scene_index candidate_rank candidate_count scene_id uuid "
                "release source_name source_suite_id scenes_csv".split()
            )
            for n in range(1, 6):
                w.writerow(
                    [
                        n,
                        1,
                        2 if n == 2 else 1,
                        scene(n),
                        uid(100 + n),
                        "2604",
                        "a",
                        "pub",
                        "a.csv",
                    ]
                )
            w.writerow([2, 2, 2, scene(2), uid(202), "2601", "b", "pub", "b.csv"])

    def join(self):
        return audit.join_catalog(self.raw, self.labels, self.suites)

    def test_group_by_scene_not_artifact_and_preserve_all_protocols(self):
        rows, fingerprint = self.join()
        report = audit.summarize(rows, fingerprint, self.labels)
        self.assertEqual(
            report["catalog_split_counts"],
            dict(train=2, test=1, alpasim=1, unmatched=1),
        )
        self.assertEqual(report["strict_candidates"], 1)
        self.assertEqual(report["edge_875_by_paav"]["train"], 1)
        self.assertEqual(report["curated_by_paav"]["curated_train"]["test"], 1)
        self.assertEqual(rows[1]["candidate_count"], 2)
        self.assertEqual(rows[4]["official_split"], "unmatched")
        out = audit.publish(self.root / "reports", rows, report)
        self.assertEqual(
            (out / "strict_candidate_scene_ids.txt").read_text(), scene(3) + "\n"
        )
        self.assertEqual(json.loads((out / "summary.json").read_text()), report)

    def test_recording_number_is_not_scene_index(self):
        (self.raw / "test_clip_002.tmp").mkdir()
        item = dict(
            clip_id="test_clip_001",
            scene_id=scene(2),
            artifact_uuid=uid(202),
            release="2601",
        )
        with patch.object(audit.ci, "scan_complete_clips", return_value=[item]):
            rows, _ = self.join()
            self.assertEqual(rows[1]["recorded_clip"], "test_clip_001")
            self.assertEqual(rows[1]["official_split"], "train")
            item["artifact_uuid"] = uid(199)
            with self.assertRaisesRegex(ValueError, "absent"):
                self.join()

    def test_conflicting_uuid_stops_audit(self):
        with self.manifest.open("a") as f:
            f.write(f"6,1,1,{scene(6)},{uid(101)},2604,a,pub,a.csv\n")
        with self.assertRaisesRegex(ValueError, "multiple logical scenes"):
            self.join()

    def test_incomplete_snapshot_is_rejected(self):
        self.manifest.write_text(self.manifest.read_text().rsplit("\n", 2)[0] + "\n")
        with self.assertRaisesRegex(ValueError, "inconsistent candidate"):
            self.join()

    def test_pinned_probe_and_duplicate_split(self):
        path = self.root / "probe" / "hub" / audit.SNAPSHOT / audit.SPLIT
        path.parent.mkdir(parents=True)
        data = pd.DataFrame(
            {"clip_id": list(self.labels), "split": list(self.labels.values())}
        )
        data.set_index("clip_id").to_parquet(path)
        self.assertEqual(audit.locate_split(self.raw, offline=True), path)
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            audit.read_split(path)
        with patch.object(audit, "DIGEST", audit.sha256(path)):
            self.assertEqual(audit.read_split(path), self.labels)
        pd.concat([data, data]).to_parquet(path, index=False)
        with patch.object(audit, "DIGEST", audit.sha256(path)), self.assertRaisesRegex(
            ValueError, "Duplicate"
        ):
            audit.read_split(path)

    def test_zero_train_does_not_fabricate_a_split(self):
        self.labels = {uid(i): "test" for i in range(1, 6)}
        rows, fingerprint = self.join()
        report = audit.summarize(rows, fingerprint, self.labels)
        self.assertEqual(report["strict_candidates"], 0)
        out = audit.publish(self.root / "reports", rows, report)
        self.assertEqual((out / "strict_candidate_scene_ids.txt").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
