# SPDX-License-Identifier: Apache-2.0
"""Generated map fixtures, without ROS, network, GPU or external data."""

import io
import tempfile
import unittest
import zipfile
from argparse import Namespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_map_store as store

from auto_annotation import maps


class MapTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.clip = self.root / "test_clip_001"
        self.clip.mkdir()
        self.pref = next(iter(maps.selection().values()))
        row = self.pref
        self.id = dict(
            scene_id=row["scene_id"],
            artifact_uuid=row["preferred_artifact_uuid"],
            recording_uuid=str(uuid4()),
            release=row["hf_revision"].replace(".", ""),
            hf_revision=row["hf_revision"],
            hf_repo_id=maps.src.REPO,
            usdz_filename=maps.src.filename(
                dict(scene_id=row["scene_id"], revision=row["hf_revision"])
            ),
            clip_id=self.clip.name,
            scene_index=1,
            source_name="fixture",
            source_suite_id="trial",
            identity_format=ci.FORMAT,
            profile=maps.PROFILE,
            state="complete",
            scene_verified=True,
        )
        ci.atomic_json(self.clip / "scene_identity.json", self.id)
        ci.atomic_json(
            self.clip / "metadata.json",
            dict(
                self.id,
                dataset_format_version=maps.PROFILE,
                camera_names=list(maps.CAMERAS),
            ),
        )
        ci.atomic_json(
            self.clip / "validation.json",
            dict(self.id, valid=True, map_scene_id=row["scene_id"]),
        )
        (self.clip / "frames.jsonl").write_bytes(b"{}\n")
        self.art = self.root / (self.id["artifact_uuid"] + ".usdz")
        self.opts = Namespace(
            project=self.root,
            usdz_dir=[self.root],
            hub=[],
            offline=True,
            check_only=False,
        )

    def create(self, scene=None, light=True, artifact=None, xml=False):
        with zipfile.ZipFile(self.art, "w") as z:
            z.writestr(
                "metadata.yaml",
                f"scene_id: {self.id['scene_id']}\nuuid: {artifact or self.id['artifact_uuid']}\n",
            )
            z.writestr("sequence_tracks.json", "do not copy")
            z.writestr("clipgt/obstacle.parquet", b"do not copy")
            z.writestr("../metadata.json", b"do not extract")
            if xml:
                z.writestr(
                    "map.xodr",
                    "<OpenDRIVE><road><lane/><signal dynamic='yes'/></road></OpenDRIVE>",
                )
                return
            for table, mid, value in (
                (
                    "traffic_light",
                    "13" if light else None,
                    (
                        dict(center=dict(x=1.0, y=2.0, z=3.0))
                        if light
                        else dict(center=None)
                    ),
                ),
                (
                    "lane",
                    "21",
                    dict(
                        left_rail=[dict(x=1.0, y=2.0), dict(x=3.0, y=4.0)],
                        right_rail=[dict(x=1.0, y=1.0), dict(x=3.0, y=3.0)],
                    ),
                ),
                ("association", "21", dict(subjects=["21"], objects=["13"])),
            ):
                row = {
                    "key": dict(
                        clip_id=scene or self.id["scene_id"][7:],
                        map_id=mid,
                        kind="LIGHT_TO_LANE",
                    ),
                    table: value,
                }
                stream = io.BytesIO()
                pq.write_table(pa.Table.from_pylist([row]), stream)
                z.writestr("clipgt/" + table + ".parquet", stream.getvalue())

    def run_map(self):
        return maps.retain(self.opts, self.clip, self.pref)

    def test_pinned(self):
        self.assertEqual(
            Counter(r["split"] for r in maps.selection().values()),
            {"train": 1761, "validation": 220, "test": 221},
        )
        r = dict(
            scene_id=self.id["scene_id"],
            uuid=self.id["artifact_uuid"],
            candidate_rank="2",
            release=self.id["release"],
        )
        bad = dict(r, uuid=str(uuid4()), candidate_rank="1")
        selected = maps.select_candidates(
            [(r["scene_id"], dict(index=1, candidates=[bad, r]))], {}
        )
        self.assertEqual(selected[0][1]["candidates"][0]["uuid"], r["uuid"])
        self.assertEqual(len(selected[0][1]["candidates"]), 1)
        with self.assertRaises(ValueError):
            maps.select_candidates(
                [(r["scene_id"], dict(index=1, candidates=[bad]))], {}
            )

    def test_backfill_and_repeat(self):
        self.create()
        original = {p.name: p.read_bytes() for p in self.clip.iterdir()}
        state, meta, download = self.run_map()
        self.assertEqual((state, download), ("saved", 0))
        self.assertEqual(meta["groups"]["clipgt"]["summary"]["light_lane_pairs"], 1)
        self.assertEqual(len(meta["files"]), 3)
        self.assertEqual(meta["light_phase"], "NOT_EXTRACTED")
        with zipfile.ZipFile(self.art) as z:
            for name in meta["files"]:
                self.assertEqual(
                    z.read(name), (self.clip / "map/raw" / name).read_bytes()
                )
        for key, value in original.items():
            self.assertEqual((self.clip / key).read_bytes(), value)
        self.art.unlink()
        with patch.object(maps.src, "source", side_effect=AssertionError):
            self.assertEqual(self.run_map()[0], "verified")

    def test_null_light_geom(self):
        self.create(light=False)
        data = self.run_map()[1]["groups"]["clipgt"]
        self.assertEqual(data["light_table"], "NULL_ID_AND_GEOMETRY")
        self.assertEqual(data["summary"]["light_lane_pairs"], 0)

    def test_xodr_only(self):
        self.create(xml=True)
        d = self.run_map()[1]
        self.assertEqual(d["map_status"], "XODR_ONLY")
        self.assertEqual(d["xodr"]["tags"]["phase"], 0)

    def test_wrong_parquet_id(self):
        self.create(scene=str(uuid4()))
        with self.assertRaisesRegex(ValueError, "clip_id mismatch"):
            self.run_map()
        self.assertFalse((self.clip / "map/raw").exists())

    def test_wrong_artifact(self):
        self.create(artifact=str(uuid4()))
        with self.assertRaisesRegex(ValueError, "uuid mismatch"):
            self.run_map()

    def test_wrong_recording(self):
        self.create()
        self.run_map()
        invalid = dict(self.id, recording_uuid=str(uuid4()))
        with self.assertRaisesRegex(ValueError, "recording_uuid"):
            store.validate(self.clip / "map/raw", invalid, self.pref["split"])

    def test_no_partial(self):
        self.create()
        with patch.object(store, "publish", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_map()
        self.assertFalse((self.clip / "map/raw").exists())
        self.assertFalse(list(self.clip.glob(".map-stage-*")))
        self.assertEqual(self.run_map()[0], "saved")

    def test_corruption(self):
        self.create()
        self.run_map()
        path = self.clip / "map/raw/clipgt/lane.parquet"
        corrupted = b"0" * path.stat().st_size
        path.write_bytes(corrupted)
        with self.assertRaisesRegex(ValueError, "verification failed"):
            self.run_map()
        self.assertEqual(path.read_bytes(), corrupted)

    def test_manifest_versions(self):
        self.create()
        self.run_map()
        path = self.clip / "map/raw/manifest.json"
        data = ci.read_json(path)
        ci.atomic_json(path, dict(data, expected_hf_commit="different"))
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            self.run_map()

    def test_report_and_check_only(self):
        self.create()
        self.opts.raw = self.root
        self.opts.start = self.opts.end = 1
        (self.root / "test_clip_002.tmp").mkdir()
        self.assertEqual(maps.execute(self.opts), 0)
        self.opts.check_only = True
        with patch.object(maps.src, "source", side_effect=AssertionError):
            self.assertEqual(maps.execute(self.opts), 0)
        reports = [
            ci.read_json(p) for p in (self.root / "reports").glob("maps-*/summary.json")
        ]
        self.assertEqual(len(reports), 2)
        self.assertCountEqual(
            [r["counts"] for r in reports], [{"saved": 1}, {"verified": 1}]
        )
        for r in reports:
            self.assertEqual(r["clips"][0]["scene_id"], self.id["scene_id"])
            self.assertEqual(r["clips"][0]["phase"], "NOT_EXTRACTED")
            self.assertEqual(r["clips"][0]["groups"]["clipgt"]["lights"], 1)

    def test_bounded_range(self):
        self.create()
        blob = self.art.read_bytes()
        row = dict(self.id, revision=self.id["hf_revision"])

        def respond(request, timeout):
            part = request.get_header("Range").removeprefix("bytes=")
            first, last = [int(n) for n in part.split("-")]
            last = min(last, len(blob) - 1)
            buf = io.BytesIO(blob[first : last + 1])
            buf.status = 206
            buf.headers = {"Content-Range": f"bytes {first}-{last}/{len(blob)}"}
            return buf

        with patch("urllib.request.urlopen", side_effect=respond):
            with maps.src.RangeReader(row) as remote:
                m = maps.extract(
                    remote,
                    self.root / "stage",
                    self.id | {"bev_split": "train"},
                    "range",
                )
                self.assertTrue(m["groups"]["clipgt"]["summary"]["lights"])
                self.assertLessEqual(remote.nbytes, maps.src.MAX_TRANSFER)

        response = io.BytesIO(blob)
        response.status = 200
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(maps.src.AuditError, "range_not_supported"):
                maps.src.RangeReader(row)

    def test_check_only(self):
        self.opts.check_only = True
        self.create()
        with self.assertRaisesRegex(ValueError, "missing"):
            self.run_map()
        self.assertFalse((self.clip / "map/raw").exists())

    def legacy(self, mesh=False):
        self.create()
        self.run_map()
        (self.clip / "map/raw").rename(self.clip / "map_raw")
        ci.atomic_json(
            self.clip / "map/vector_map.json",
            dict(scene_id=self.id["scene_id"], frame_id="map"),
        )
        self.opts.migrate = True
        if mesh:
            import numpy as np

            folder = self.clip / "static_raw"
            folder.mkdir()
            ci.atomic_json(
                folder / "metadata.json",
                dict(
                    scene_id=self.id["scene_id"],
                    scene_uuid=self.id["artifact_uuid"],
                    frame_id="map",
                    grid_origin_xy_m=[0.0, 0.0],
                    config=dict(grid_size_xy_m=0.25),
                ),
            )
            np.savez(
                folder / "columns.npz",
                grid_i=[1],
                grid_j=[1],
                min_z=[0],
                max_z=[1],
                flags=[0],
            )

    def test_migrate_and_repeat(self):
        self.legacy(mesh=True)
        vector = self.clip / "map/vector_map.json"
        old = vector.read_bytes()
        inode = (self.clip / "map_raw").stat().st_ino
        with patch.object(maps.src, "source", side_effect=AssertionError):
            self.assertEqual(self.run_map()[0], "migrated")
            self.assertEqual(self.run_map()[0], "verified")
        self.assertEqual(inode, (self.clip / "map/raw").stat().st_ino)
        self.assertEqual(vector.read_bytes(), old)
        self.assertTrue((self.clip / "map/mesh/columns.npz").is_file())
        self.assertFalse((self.clip / "map_raw").exists())
        self.assertFalse((self.clip / "static_raw").exists())

    def test_conflict_preflight(self):
        self.legacy(mesh=True)
        (self.clip / "map/mesh").mkdir()
        with self.assertRaisesRegex(ValueError, "Both"):
            self.run_map()
        self.assertTrue((self.clip / "map_raw").exists())
        self.assertTrue((self.clip / "static_raw").exists())

    def test_migration_tamper(self):
        self.legacy()
        (self.clip / "map_raw/clipgt/lane.parquet").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            self.run_map()
        self.assertFalse((self.clip / "map/raw").exists())

    def test_legacy_check_is_read_only(self):
        self.legacy()
        self.opts.migrate = False
        self.opts.check_only = True
        self.assertEqual(self.run_map()[0], "verified")
        self.assertFalse((self.clip / "map/raw").exists())
        (self.clip / "map/raw").symlink_to(self.root / "missing")
        with self.assertRaisesRegex(ValueError, "local directory"):
            self.run_map()

    def test_map_frame_mismatch(self):
        self.legacy()
        ci.atomic_json(
            self.clip / "map/vector_map.json",
            dict(scene_id=self.id["scene_id"], frame_id="base_link"),
        )
        with self.assertRaisesRegex(ValueError, "Wrong vector"):
            self.run_map()
        self.assertTrue((self.clip / "map_raw").is_dir())


if __name__ == "__main__":
    unittest.main()
