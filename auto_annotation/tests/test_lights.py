# SPDX-License-Identifier: Apache-2.0
"""Regression checks for the per-light offline reviewer."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import classifier, lights, signals
from auto_annotation.tests import test_maps, test_signals


class LampTest(unittest.TestCase):
    def test_rgb_padding(self):
        x = np.zeros((12, 6, 3), np.uint8)
        x[:, :, 0] = 255
        result = classifier.preprocess(x)
        self.assertEqual(result.shape, (1, 3, 224, 224))
        self.assertEqual(result.dtype, np.float32)
        self.assertGreater(result[0, 0, 50, 1], 2)
        self.assertLess(result[0, 2, 50, 1], -1)
        self.assertLess(result[0, 0, 50, 200], -2)

    def test_consensus_and_arrows(self):
        wide = dict(label="green", short_side_px=15, score=0.92)
        tele = dict(label="green", short_side_px=34, score=0.90)
        self.assertEqual(lights.fuse(dict(w=wide, t=tele))["source"], "t")
        tele.update(label="unknown")
        self.assertEqual(lights.fuse(dict(w=wide, t=tele))["label"], "green")
        tele.update(label="red,right")
        self.assertEqual(lights.fuse(dict(w=wide, t=tele))["label"], "unknown")
        self.assertEqual(
            lights.decode("red,right"),
            [
                dict(color="RED", shape="CIRCLE"),
                dict(color="GREEN", shape="RIGHT_ARROW"),
            ],
        )
        self.assertEqual(lights.decode("unknown"), [])

    def test_threshold_conflict_and_small(self):
        settings = SimpleNamespace(min_pixels=8, threshold=0.8, padding=0.12)
        x = np.zeros((200, 200, 3), np.uint8)
        hit = dict(box=[5, 5, 25, 39], uv=[15, 22], distance_m=25.0)

        def result(first, second, score=0.9):
            it = iter((first, second))

            def model(_):
                return dict(label=next(it), score=score)

            return lights.classify(x, hit, model, settings)[0]

        self.assertEqual(result("red", "red")["label"], "red")
        self.assertEqual(result("green", "green", 0.6)["reason"], "low_score")
        self.assertEqual(result("red", "yellow")["reason"], "crop_conflict")
        hit["box"][2] = 10
        self.assertEqual(
            lights.classify(x, hit, None, settings)[0]["reason"], "too_small"
        )
        hit["box"] = None
        self.assertEqual(
            lights.classify(None, hit, None, settings)[0]["reason"], "no_full_box"
        )

    def test_causality(self):
        state = lights.History(2)

        def show(n, label, tag="L31"):
            return state.step(
                tag, n * lights.sync.TICK, dict(label=label, reason="test")
            )["label"]

        self.assertEqual(show(1, "red"), "unknown")
        self.assertEqual(show(2, "red"), "red")
        self.assertEqual(show(2, "red", "L29"), "unknown")
        self.assertEqual(show(3, "unknown"), "unknown")
        self.assertEqual(show(4, "red"), "unknown")
        self.assertEqual(show(5, "green"), "unknown")
        self.assertEqual(show(6, "green"), "green")
        self.assertEqual(show(8, "green"), "unknown")

    def test_bad_local_weight(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / classifier.MODEL).write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "invalid"):
                classifier.Classifier(d)

    @unittest.skipUnless(
        (classifier.DIRECTORY / classifier.MODEL).is_file(),
        "Run setup to exercise the real weights",
    )
    def test_pinned_network(self):
        net = classifier.Classifier()
        y = net(np.zeros((40, 20, 3), np.uint8))
        self.assertEqual(len(y["probabilities"]), 11)
        self.assertAlmostEqual(sum(y["probabilities"]), 1, places=5)
        self.assertIn(y["label"], net.labels)


class Stub:
    metadata = {"name": "test-only"}

    def __call__(self, rgb):
        return dict(label="green", score=0.99, probabilities=[0.99, 0.01])


class ReviewTest(unittest.TestCase):
    def build(self, portable, has_lights=True):
        f = test_maps.MapTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        test_signals.recording(f, light=has_lights)
        tmp = tempfile.TemporaryDirectory(prefix="Lights #")
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        args = SimpleNamespace(
            raw=f.root,
            output=folder / "step6a",
            start=1,
            end=1,
            frames=0,
            timing="auto",
            axes="auto",
            portable=portable,
        )
        self.assertEqual(signals.run(args), 0)
        report = next(args.output.iterdir())
        rows = report / f.clip.name / "projections.jsonl"
        frames = list(lights.sync.lines(rows))
        for row in frames:
            for c in row["cameras"].values():
                for hit in c["hits"]:
                    hit["box"] = [55, 10, 90, 40]
        rows.write_text("".join(json.dumps(r) + "\n" for r in frames))
        return report, rows, folder / "step6b"

    def test_normal_and_portable(self):
        for portable in (True, False):
            with self.subTest(portable=portable):
                report, rows, output = self.build(portable)
                opts = lights.parse([str(report.parent), str(output)])
                dest = lights.run(opts, Stub())
                result = list(lights.sync.lines(dest / "test_clip_001/lights.jsonl"))
                self.assertEqual(len(result), 4)
                self.assertEqual(
                    result[0]["observations"][0]["confirmed"]["label"], "unknown"
                )
                self.assertEqual(
                    result[1]["observations"][0]["confirmed"]["label"], "green"
                )
                self.assertEqual(result[-1]["observations"][0]["lanes"], ["21"])
                self.assertEqual(result[0]["stamp_ns"], "1567000000001000")
                self.assertNotIn("@@DATA@@", (dest / "index.html").read_text())
                self.assertNotIn("data:image", rows.read_text())

    def test_empty(self):
        report, _, output = self.build(False, False)
        dest = lights.run(lights.parse([str(report), str(output)]), Stub())
        m = ci.read_json(dest / "summary.json")["clips"][0]
        self.assertEqual(m["status"], "NO_MAPPED_LIGHTS")
        self.assertEqual(m["confirmed"], 0)

    def test_mismatched_input(self):
        report, rows, output = self.build(False)
        frames = list(lights.sync.lines(rows))
        frames[1]["cameras"]["front_tele"]["src"] = frames[0]["cameras"]["front_tele"][
            "src"
        ]
        rows.write_text("".join(json.dumps(r) + "\n" for r in frames))
        with self.assertRaisesRegex(ValueError, "timestamp"):
            lights.run(lights.parse([str(report), str(output)]), Stub())
        self.assertEqual(list(output.iterdir()), [])

    def test_bad_map_identity(self):
        report, rows, output = self.build(True)
        p = rows.with_name("map_links.json")
        meta = ci.read_json(p)
        ci.atomic_json(p, dict(meta, recording_uuid="invalid"))
        with self.assertRaisesRegex(ValueError, "map identity"):
            lights.run(lights.parse([str(report), str(output)]), Stub())


if __name__ == "__main__":
    unittest.main()
