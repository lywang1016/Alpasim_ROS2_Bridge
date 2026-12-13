# SPDX-License-Identifier: Apache-2.0
"""Deterministic label regressions. No ROS, renderer, or GPU required."""
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from alpasim_dataset_tools import jepa_grid as g
from alpasim_dataset_tools import jepa_sync as sync


class TestBEV(unittest.TestCase):
    def test_bev_window_without_camera_endpoints(self):
        # The first ego and last actor samples can be absent on 200-step runs.
        stamps = np.arange(200, dtype=np.int64) * sync.TICK
        shared = sorted(set(stamps[1:]) & set(stamps[:-1]))
        self.assertEqual(len(g.anchors(shared, 10, 64)), 125)
        self.assertEqual(
            g.anchors([t for k, t in enumerate(shared) if k % 14], 10, 64), []
        )

    def test_state_gap_and_training_windows(self):
        stamps = np.arange(200, dtype=np.int64) * sync.TICK
        missing = dict(ego=[0, *stamps[110:180]], actors=[*stamps[109:179], stamps[-1]])
        result = sync.state_gaps({"missing_ns": missing})
        self.assertEqual(result["missing"], 73)
        self.assertEqual([r["ticks"] for r in result["runs"]], [1, 71, 1])
        self.assertEqual(result["longest"], 71)
        available = sorted(set(stamps).difference(*missing.values()))
        self.assertEqual(g.anchors(available, 10, 64), list(range(9, 44)))
        self.assertEqual(
            sync.state_gaps({"missing_ns": {"ego": [], "actors": []}})["longest"], 0
        )

    def test_asl_session_and_exact_time(self):
        from alpasim_dataset_tools import jepa_asl
        from alpasim_grpc.v0.logging_pb2 import LogEntry

        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            session = "00000000-0000-4000-8000-000000000001"
            path = folder / session / "rollout.asl"
            path.parent.mkdir()
            header = LogEntry()
            meta = header.rollout_metadata.session_metadata
            meta.scene_id = "clipgt-" + session
            meta.session_uuid = session
            meta.nre_uuid = "00000000-0000-4000-8000-000000000002"
            meta.control_timestep_us = 100000
            frame = LogEntry()
            frame.driver_camera_image.session_uuid = session
            image = frame.driver_camera_image.camera_image
            image.logical_id = sync.CAMERAS["rear_right"]
            image.frame_end_us = 100000
            image.image_bytes = b"sample"
            with path.open("wb") as f:
                for event in [header, frame]:
                    encoded = event.SerializeToString()
                    f.write(struct.pack(">L", len(encoded)) + encoded)
            request = dict(
                scene_id=meta.scene_id,
                artifact_uuid=meta.nre_uuid,
                gaps={image.logical_id: [sync.TICK, sync.TICK + 1000]},
            )
            (folder / "request.json").write_text(json.dumps(request))
            jepa_asl.extract(folder, folder)
            self.assertEqual(len(list(folder.glob("*.img"))), 1)
            self.assertEqual(
                (folder / f"{image.logical_id}-{sync.TICK}.img").read_bytes(), b"sample"
            )
            request["artifact_uuid"] = session
            (folder / "request.json").write_text(json.dumps(request))
            with self.assertRaises(ValueError):
                jepa_asl.extract(folder, folder)

    def test_grid_convention(self):
        boxes = np.array([[3, 2, 0, 0, 2, 2, 1, 0], [1, -4, 0, np.pi / 2, 4, 2, 1, 1]])
        image = g.raster([0, 0, 0, 0], boxes, {}, None, 16, 1.0)
        self.assertTrue(np.all(image[4:6, 5:7] == 1))
        self.assertTrue(np.all(image[6:8, 10:14] == 2))
        self.assertEqual(np.count_nonzero(image), 12)
        image = g.raster([0, 0, 0, np.pi / 2], boxes, {}, None, 16, 1.0)
        self.assertTrue(np.all(image[5:7, 10:12] == 1))
        self.assertFalse(np.any(image[0]))

    def test_forecast_uses_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = dict(size=16, meters_per_pixel=1.0, history=2, future=2)
            (path / "meta.json").write_text(
                json.dumps(dict(config=cfg, static_available=False))
            )
            pose = np.array(
                [
                    [0, 0, 0, 0],
                    [1, 0, 0, math.pi / 2],
                    [1, 2, 0, math.pi / 2],
                    [1, 4, 0, math.pi / 2],
                ]
            )
            box = np.array([[1, 5, 0, 0, 1, 1, 2, 1]])
            np.savez(
                path / "bev.npz",
                stamp_ns=sync.TICK * np.arange(4),
                ego_xyzyaw=pose,
                bev=np.zeros((4, 16, 16), np.uint8),
                boxes=box.repeat(4, axis=0),
                ptr=np.arange(5),
                frame_row=[0, -1, 1, 2],
            )
            w = g.load_window(path, 1)
            np.testing.assert_allclose(
                w["ego_action"], [[2, 0, 0], [4, 0, 0]], atol=1e-6
            )
            self.assertTrue(np.all(w["bev_future"] == w["bev_history"][0]))
            self.assertGreater(w["bev_future"].sum(), 0)
            self.assertEqual(w["image_rows"], [0, None])
            with self.assertRaises(ValueError):
                g.load_window(path, 2)

    def test_no_cross_gap_or_ego_box(self):
        ticks = np.arange(155, dtype=np.int64) * sync.TICK + 1569660712058000
        self.assertEqual(len(g.anchors(ticks, 10, 64)), 82)
        self.assertEqual(len(g.anchors(np.delete(ticks, 75), 10, 64)), 8)
        self.assertEqual(list(sync.actor_rows(dict(actors=[dict(track_id="EGO")]))), [])

    def test_mesh_and_layer_overlap(self):
        mesh = tuple(
            np.array(x)
            for x in (
                [1.0, 2.0, 3.0],
                [2.0, 2.0, 2.0],
                [0.0, 0.0, 4.0],
                [2.0, 2.0, 5.0],
                [True, False, True],
            )
        )
        image = g.raster(
            [0, 0, 0, 0], np.empty((0, 8)), {128: np.array([[1, 2]])}, mesh, 16, 1
        )
        self.assertEqual(image[7, 6], 4 + 128)
        self.assertEqual(image[6, 6], 8)
        self.assertEqual(image[5, 6], 0)

    def test_camera_and_vehicle_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "calibration").mkdir()
            for cam, logical in sync.CAMERAS.items():
                (path / "calibration" / (cam + ".json")).write_text(
                    json.dumps(
                        dict(
                            logical_id=logical, available_camera={"logical_id": logical}
                        )
                    )
                )
                root = path / "cameras" / cam
                root.mkdir(parents=True)
                with (root / "timestamps.jsonl").open("w") as stream:
                    for k in [0, 1, 2]:
                        if k == 1 and cam == "rear_right":
                            continue
                        name = f"{k:06d}.jpg"
                        (root / name).write_bytes(b"x")
                        stream.write(
                            json.dumps(
                                dict(
                                    stamp_ns=k * sync.TICK,
                                    frame_id=logical + "_optical",
                                    width=10,
                                    height=10,
                                    image_path=name,
                                    frame_index=k,
                                    jpeg_bytes=1,
                                )
                            )
                            + "\n"
                        )
            table = {
                name: {k * sync.TICK: (k, []) for k in range(3)} for name in sync.STATES
            }
            rows, s = sync.synchronize(path, table)
            self.assertEqual([r["stamp_ns"] for r in rows], [0, 2 * sync.TICK])
            self.assertEqual(s["missing_ns"]["rear_right"], [sync.TICK])
            self.assertEqual(s["longest_run"], 1)
            self.assertEqual(rows[1]["images"]["rear"], "cameras/rear/000002.jpg")
            table["actors"][20] = (2, [])
            with self.assertRaises(ValueError):
                sync.synchronize(path, table)


if __name__ == "__main__":
    unittest.main()
