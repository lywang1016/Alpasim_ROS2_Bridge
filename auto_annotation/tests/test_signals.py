# SPDX-License-Identifier: Apache-2.0
"""Synthetic calibration, map joins and a complete offline recording. No ROS or GPU."""

import io
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from PIL import Image

from auto_annotation import projection as proj
from auto_annotation import signals as sig
from auto_annotation.tests import test_maps as fixtures
from auto_annotation.tests import test_static as states

EGO = (np.zeros(3), np.array([0.0, 0, 0, 1]))
LID = sig.sync.CAMERAS["front_wide"]


def calibration(logical=LID, kind="opencv_pinhole_param", **kwargs):
    params = dict(principal_point_x=100, principal_point_y=60)
    if kind != "ftheta_param":
        params.update(focal_length_x=100, focal_length_y=100)
    params.update(kwargs)
    return dict(
        logical_id=logical,
        available_camera=dict(
            logical_id=logical,
            rig_to_camera=dict(vec={}, quat=dict(w=1)),
            intrinsics=dict(
                resolution_w=200,
                resolution_h=120,
                shutter_type="GLOBAL",
                **{kind: params},
            ),
        ),
    )


class ProjectionTest(unittest.TestCase):
    def test_camera_and_pose(self):
        cfg = calibration()
        cfg["available_camera"]["intrinsics"]["logical_id"] = LID.replace("_", ":")
        camera = proj.Camera(cfg, LID, (400, 240))
        self.assertEqual(camera.axes, "flu")
        pts = [[10, 0, 0], [10, 1, 2], [10, -1, -2], [0, 0, 0], [-10, 0, 0], [1, -2, 0]]
        xy, ok = camera.project(pts, EGO)
        np.testing.assert_allclose(xy[:3], [[200, 120], [180, 80], [220, 160]])
        self.assertEqual(ok.tolist(), [True] * 3 + [False] * 3)
        cfg["available_camera"]["rig_to_camera"] = dict(
            vec=dict(x=1), quat=dict(x=-0.5, y=0.5, z=-0.5, w=0.5)
        )
        camera = proj.Camera(cfg, LID, (200, 120))
        self.assertEqual(camera.axes, "optical")
        now = (np.array([10, 3, 0]), np.array([0, 0, 0.5**0.5, 0.5**0.5]))
        xy, ok = camera.project([[9, 14, 2]], now)
        np.testing.assert_allclose(xy, [[90, 40]])
        self.assertTrue(ok[0])
        tilted = (np.array([2, 3, 1]), proj.unit(np.array([0.1, -0.1, 0, 0.99])))
        pt = np.array([[11, 1, 2]]) @ proj.rotation(tilted[1]).T + tilted[0]
        np.testing.assert_allclose(camera.project(pt, tilted)[0], [[90, 40]])

    def test_identity_and_camera_model(self):
        cfg = calibration()
        with self.assertRaises(ValueError):
            proj.Camera(cfg, "not_this_camera", (200, 120))
        cfg["available_camera"]["intrinsics"]["logical_id"] = "other"
        with self.assertRaises(ValueError):
            proj.Camera(cfg, LID, (200, 120))
        with self.assertRaises(ValueError):
            proj.Camera(calibration(kind="ftheta_param"), LID, (200, 120))
        with self.assertRaises(ValueError):
            proj.Camera(calibration(kind="unknown_lens"), LID, (200, 120))

    def test_angular_lenses(self):
        for cfg in (
            calibration(kind="ftheta_param", angle_to_pixeldist_poly=[0, 100]),
            calibration(kind="ftheta_param", pixeldist_to_angle_poly=[0, 0.01]),
            calibration(kind="opencv_fisheye_param", radial_coeffs=[0, 0, 0, 0]),
        ):
            cam = proj.Camera(cfg, LID, (200, 120))
            xy, ok = cam.project([[10, -10, 0], [3, 0, 0]], EGO)
            self.assertTrue(ok.all())
            np.testing.assert_allclose(xy, [[100 + 25 * np.pi, 60], [100, 60]])
        cfg = calibration(
            kind="ftheta_param", angle_to_pixeldist_poly=[0, 100], max_angle=0.5
        )
        cam = proj.Camera(cfg, LID, (200, 120))
        self.assertFalse(cam.project([[10, -10, 0]], EGO)[1][0])

    def test_rolling_shutter_uses_past(self):
        cfg = calibration()
        cfg["available_camera"]["intrinsics"]["shutter_type"] = "ROLLING_TOP_TO_BOTTOM"
        cam = proj.Camera(cfg, LID, (200, 120))
        prev = np.array([0, 1, 0]), -EGO[1]
        marks = sig.Landmarks({"L01": dict(kind="light", xyz=[10, 0, 0])}, [])
        r = marks.view(cam, EGO, prev, 0.3)
        self.assertEqual(r["pose_mode"], "rolling_estimate")
        self.assertEqual(r["hits"][0]["uv"], [101.5, 60])
        r = marks.view(cam, EGO, None, 0.3)
        self.assertEqual(r["pose_mode"], "shutter_close")
        self.assertEqual(r["hits"][0]["uv"], [100, 60])

    def test_same_timestamp_different_controls(self):
        views = {
            "front_wide": dict(hits=[dict(tag="L01"), dict(tag="S01")]),
            "front_tele": dict(hits=[dict(tag="L02"), dict(tag="S01")]),
        }
        self.assertEqual(sig.paired_objects(views), ["S01"])

    def test_only_resolved_relations(self):
        def sign(k, category):
            return dict(
                key=dict(map_id=k),
                traffic_sign=dict(category=category, center=dict(x=10, y=0, z=1)),
            )

        rail = [dict(x=1, y=2), dict(x=2, y=2)]
        rows = dict(
            traffic_sign=[
                sign("1", sig.fields.STOP),
                sign("2", "TRAFFIC_SIGN_WARNING_W3_STOP_AHEAD"),
            ],
            lane=[
                dict(key=dict(map_id="3"), lane=dict(left_rail=rail, right_rail=rail))
            ],
            association=[
                dict(
                    key=dict(kind="SIGN_TO_LANE"),
                    association=dict(subjects=["1"], objects=["3"]),
                )
            ],
        )
        info, _ = sig.unpack(rows)
        self.assertEqual(info["objects"]["S01"]["lanes"], ["3"])
        self.assertEqual(info["objects"]["S01"]["kind"], "stop")
        self.assertEqual(info["objects"]["S02"]["kind"], "sign")
        self.assertEqual(info["objects"]["S02"]["lanes"], [])
        rows["traffic_sign"].append(rows["traffic_sign"][0])
        self.assertEqual(len(sig.unpack(rows)[0]["objects"]), 1)

    def test_box_guides_and_blank_map(self):
        cam = proj.Camera(calibration(), LID, (200, 120))
        obj = dict(kind="light", xyz=[10, 0, 0], quat=EGO[1], dim=[1, 2, 2])
        guide = np.array([[10.0, 2, 0], [10.0, -2, 0]])
        view = sig.Landmarks({"L01": obj}, [("W", guide)]).view(cam, EGO, None, 0)
        self.assertGreater(len(view["guides"][0]["points"]), 2)
        self.assertEqual(view["hits"][0]["box"], [89.474, 49.474, 110.526, 70.526])
        self.assertEqual(sig.Landmarks({}, []).view(cam, EGO, None, 0)["hits"], [])


def recording(f, light=True, count=4):
    f.create(light=light)
    f.run_map()
    root = f.clip
    ci.atomic_json(
        root / "map/vector_map.json", dict(states.vmap(), scene_id=f.id["scene_id"])
    )
    stamps = [1_567_000_000_001_000 + i * sig.sync.TICK for i in range(count)]
    states.make_states(root, stamps)
    cap = ci.read_json(root / "capture.json")
    ci.atomic_json(
        root / "capture.json", dict(cap, parameters=dict(shutter_duration_us=30000))
    )
    buffer = io.BytesIO()
    Image.new("RGB", (200, 120), "#213645").save(buffer, "JPEG")
    picture = buffer.getvalue()
    (root / "calibration").mkdir()
    for cam, logical in sig.sync.CAMERAS.items():
        cfg = calibration(logical, focal_length_x=12, focal_length_y=12)
        ci.atomic_json(root / "calibration" / (cam + ".json"), cfg)
        dest = root / "cameras" / cam
        dest.mkdir(parents=True)
        with (dest / "timestamps.jsonl").open("w") as file:
            for i, t in enumerate(stamps):
                name = f"{i:06d}.jpg"
                (dest / name).write_bytes(picture)
                file.write(
                    json.dumps(
                        dict(
                            stamp_ns=t,
                            frame_index=i,
                            frame_id=logical + "_optical",
                            width=200,
                            height=120,
                            image_path=name,
                            jpeg_bytes=len(picture),
                        )
                    )
                    + "\n"
                )
    frames, stats = sig.sync.synchronize(root)
    (root / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in frames))
    val = ci.read_json(root / "validation.json")
    ci.atomic_json(root / "validation.json", dict(val, sync=stats))


class SignalReportTest(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.MapTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        d = tempfile.TemporaryDirectory(prefix="Signal report #")
        self.addCleanup(d.cleanup)
        self.args = Namespace(
            raw=self.f.root,
            output=Path(d.name),
            start=1,
            end=1,
            frames=0,
            timing="auto",
            axes="auto",
            portable=False,
        )

    def test_offline(self):
        recording(self.f)
        self.assertEqual(sig.run(self.args), 0)
        dest = next(self.args.output.iterdir())
        report = ci.read_json(dest / "summary.json")
        self.assertEqual(report["clips"][0]["status"], "PROJECTED")
        self.assertEqual(report["clips"][0]["counts"]["front_wide"]["light_frames"], 4)
        root = dest / self.f.clip.name
        self.assertEqual(
            ci.read_json(root / "map_links.json")["objects"]["L01"]["lanes"], ["21"]
        )
        rows = list(sig.sync.lines(root / "projections.jsonl"))
        self.assertEqual(rows[0]["stamp_ns"], "1567000000001000")
        self.assertEqual(rows[0]["paired_tags"], ["L01"])
        self.assertEqual(report["clips"][0]["paired"]["light_frames"], 4)
        view = rows[0]["cameras"]["front_wide"]
        self.assertEqual(view["hits"][0]["uv"], [76, 24])
        self.assertTrue((dest / unquote(view["src"])).is_file())
        self.assertNotIn("@@DATA@@", (dest / "index.html").read_text())
        self.assertFalse(list(dest.rglob("*.jpg")))

    def test_optional_copy_and_empty_tables(self):
        recording(self.f, light=False)
        self.args.portable = True
        self.args.frames = 2
        self.assertEqual(sig.run(self.args), 0)
        dest = next(self.args.output.iterdir())
        report = ci.read_json(dest / "summary.json")["clips"][0]
        self.assertEqual(report["status"], "NO_MAP_OBJECTS")
        self.assertEqual(report["counts"]["front_wide"]["with_wait_guide"], 2)
        self.assertEqual(len(list(dest.rglob("*.jpg"))), 4)

    def test_stale_index_and_non_destructive(self):
        recording(self.f)
        self.args.output = self.f.clip / "results"
        with self.assertRaises(ValueError):
            sig.run(self.args)
        (self.f.clip / "frames.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "synchronization"):
            sig.verified_frames(self.f.clip)

    def test_page_escapes_script_data(self):
        path = self.args.output / "example.html"
        sig.page(path, [dict(name="</script>")])
        self.assertIn(r"\u003c/script>", path.read_text())


if __name__ == "__main__":
    unittest.main()
