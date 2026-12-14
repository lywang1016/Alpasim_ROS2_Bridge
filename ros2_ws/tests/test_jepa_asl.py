# SPDX-License-Identifier: Apache-2.0
"""ROS recording recovery regression, run with AlpaSim protobufs available."""
import json
import struct
import tempfile
import unittest
from pathlib import Path

from alpasim_dataset_tools import jepa_sync as sync


class TestASL(unittest.TestCase):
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
