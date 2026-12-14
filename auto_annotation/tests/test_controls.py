# SPDX-License-Identifier: Apache-2.0
"""Traffic sign decoding, conservative association, and end-to-end report tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import controls, lights, sign_detector, signs
from auto_annotation.tests import test_lights


def hit(tag="S01", box=(12, 20, 30, 60)):
    return dict(tag=tag, box=box, uv=[20.0, 40.0], distance_m=12.0)


def detection(label="stop", score=0.93, box=(12, 20, 30, 60)):
    return dict(
        label=label,
        score=score,
        box=box,
        runner_up_score=0.03,
        runner_up="no_left_turn",
    )


class SignUnitTest(unittest.TestCase):
    def test_letterbox_and_duplicate_boxes(self):
        im = np.zeros((300, 960, 3), dtype=np.uint8)
        im[:, :, 0] = 255
        tensor, t = sign_detector.prepare(im)
        self.assertEqual(tensor.shape, (1, 3, 544, 960))
        self.assertEqual(tensor[0, 0, 200, 100], 1)
        self.assertEqual(tensor[0, 2, 200, 100], 0)
        data = np.zeros((1, 25, 10710), np.float32)
        data[0, :4, 0] = data[0, :4, 1] = [21, 162, 18, 40]
        data[0, 23, 0], data[0, 24, 1] = 0.87, 0.67
        records = sign_detector.decode(data, t)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["label"], "stop")
        self.assertEqual(records[0]["box"], [12.0, 20.0, 30.0, 60.0])

    def test_invalid_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            ci.atomic_json(
                path / "model.json", dict(**sign_detector.SPEC, onnx_sha256="forged")
            )
            (path / "signs.onnx").write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "Unexpected sign detector"):
                sign_detector.Detector(path)

    @unittest.skipUnless(
        (sign_detector.DIR / "model.json").is_file(), "Run setup for the real detector"
    )
    def test_installed_model(self):
        model = sign_detector.Detector()
        self.assertIsInstance(model(np.zeros((128, 256, 3), dtype=np.uint8)), list)
        self.assertEqual(len(model.metadata["classes"]), 21)

    def test_two_maps_for_one_sign(self):
        views, dets = signs.camera(
            {"S01": hit(), "S02": hit("S02")}, [detection()], 0.5
        )
        self.assertIsNone(dets[0]["tag"])
        for v in views.values():
            self.assertEqual(v["reason"], "ambiguous_match")
            self.assertEqual(v["label"], "unknown")

    def test_two_candidates_for_one_map(self):
        views, dets = signs.camera(
            {"S01": hit()}, [detection(), detection("yield")], 0.5
        )
        self.assertEqual(views["S01"]["reason"], "ambiguous_match")
        self.assertTrue(all(d["tag"] is None for d in dets))

    def test_threshold_size_and_missing(self):
        for h, d, reason in [
            (hit(), detection(score=0.45), "low_score"),
            (hit(), dict(detection(), runner_up_score=0.90), "uncertain_class"),
            (hit(box=None), detection(), "no_full_box"),
            (hit(box=(12, 20, 17, 35)), detection(box=(12, 20, 17, 35)), "too_small"),
            (hit(), detection(box=(150, 75, 165, 90)), "no_detection"),
        ]:
            v = signs.camera({"S01": h}, [d], 0.5)[0]["S01"]
            self.assertEqual(v["label"], "unknown")
            self.assertEqual(v["reason"], reason)

    def test_map_comparison(self):
        self.assertEqual(signs.compare(signs.STOP, "unknown"), "unknown")
        self.assertEqual(
            signs.compare("TRAFFIC_SIGN_WARNING_W3_STOP_AHEAD", "stop"), "conflict"
        )
        self.assertEqual(
            signs.compare("TRAFFIC_SIGN_REGULATORY_R2_SPEED_LIMIT", "speed_limit_35"),
            "family_only",
        )
        self.assertEqual(
            signs.compare("TRAFFIC_SIGN_INFORMATION", "stop"), "not_comparable"
        )
        self.assertEqual(signs.compare(signs.STOP, "yield"), "conflict")


class FakeSign:
    metadata = {"fixture": True}

    def __init__(self, labels):
        self.names = iter(labels)

    def __call__(self, image):
        k = next(self.names)
        return [detection(k)] if k else []


class PipelineTest(unittest.TestCase):
    def prepare(self, portable=False, include=True):
        fixture = test_lights.ReviewTest()
        self.addCleanup(fixture.doCleanups)
        report, rows, out = fixture.build(portable, True)
        opts = lights.parse(
            [str(report), str(out), "--latest", "--focus", "L01"], controls=True
        )
        if include:
            meta = ci.read_json(report / "summary.json")
            meta["clips"][0]["map_counts"].update(signs=2, stop_signs=1)
            ci.atomic_json(report / "summary.json", meta)
            link = rows.with_name("map_links.json")
            obj = ci.read_json(link)
            obj["objects"].update(
                S01=dict(map_id="125", lanes=["3"], category=signs.STOP, kind="stop"),
                S02=dict(
                    map_id="140",
                    lanes=[],
                    category="TRAFFIC_SIGN_INFORMATION",
                    kind="sign",
                ),
            )
            ci.atomic_json(link, obj)
            frames = list(lights.sync.lines(rows))
            for row in frames:
                for cam in row["cameras"].values():
                    cam["hits"].append(hit())
            rows.write_text("".join(json.dumps(r) + "\n" for r in frames))
        return opts, out, rows

    def test_both_sources_and_timeline(self):
        for portable in (False, True):
            opts, _, rows = self.prepare(portable)
            original = rows.read_bytes()
            dest = controls.run(
                opts,
                test_lights.Stub(),
                FakeSign(["stop"] * 4 + ["stop", "yield", "stop", None]),
            )
            self.assertEqual(rows.read_bytes(), original)
            sub = dest / "test_clip_001"
            light = list(lights.sync.lines(sub / "lights.jsonl"))
            series = list(lights.sync.lines(sub / "signs.jsonl"))
            self.assertEqual(
                [v["stamp_ns"] for v in light], [v["stamp_ns"] for v in series]
            )
            self.assertEqual(
                [r["observations"][0]["confirmed"]["label"] for r in series],
                ["unknown", "stop", "unknown", "unknown"],
            )
            self.assertEqual(series[1]["observations"][0]["map_check"], "agree")
            self.assertEqual(
                series[2]["observations"][0]["candidate"]["reason"], "camera_conflict"
            )
            self.assertEqual(series[0]["detections"]["front_wide"][0]["map_id"], "125")
            self.assertEqual(len(ci.read_json(sub / "sign_inventory.json")["signs"]), 2)
            self.assertIn("signs.html", (dest / "index.html").read_text())
            self.assertNotIn("@@DATA@@", (dest / "signs.html").read_text())

    def test_visual_sign_never_replaced_by_map(self):
        opts, _, _ = self.prepare()
        result = controls.run(opts, test_lights.Stub(), FakeSign(["yield"] * 8))
        series = list(lights.sync.lines(result / "test_clip_001/signs.jsonl"))
        obj = series[1]["observations"][0]
        self.assertEqual(obj["map_category"], signs.STOP)
        self.assertEqual(obj["confirmed"]["label"], "yield")
        self.assertEqual(obj["map_check"], "conflict")

    def test_unmatched(self):
        opts, _, _ = self.prepare(include=False)
        result = controls.run(opts, test_lights.Stub(), FakeSign(["yield"] * 8))
        stats = ci.read_json(result / "summary.json")["clips"][0]["signs"]
        self.assertEqual(stats["unmatched"], 8)
        self.assertEqual(stats["projected"], 0)
        line = next(iter(lights.sync.lines(result / "test_clip_001/signs.jsonl")))
        self.assertIsNone(line["detections"]["front_tele"][0]["map_id"])
        self.assertEqual(line["observations"], [])

    def test_fail_closed(self):
        opts, out, rows = self.prepare()
        links = rows.with_name("map_links.json")
        obj = ci.read_json(links)
        obj["objects"]["S02"]["map_id"] = "125"
        ci.atomic_json(links, obj)
        with self.assertRaisesRegex(ValueError, "Sign map"):
            controls.run(opts, test_lights.Stub(), FakeSign([]))
        self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
