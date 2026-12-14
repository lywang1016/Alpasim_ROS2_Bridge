# SPDX-License-Identifier: Apache-2.0
"""Offline OpenDRIVE fallbacks, explicit unknowns and batch resume."""

import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import batch, batch_audit, batch_labels, control_bev, signals, xodr
from auto_annotation.static_map import StaticMap
from auto_annotation.tests import test_batch, test_maps, test_signals, test_static


class XodrTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory(prefix="XODR QA ")
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.models = (test_batch.EmptyDetector(), test_batch.EmptyDetector())
        self.enterContext(redirect_stdout(io.StringIO()))

    def fixture(self, n=4):
        f = test_maps.MapTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        create = f.create
        with patch.object(f, "create", side_effect=lambda **kw: create(xml=True)):
            test_signals.recording(f, count=n)
        return f

    def test_annotation_without_control_geometry(self):
        f = self.fixture(150)
        # Include unlinked implicit and marked waits and no usable signal heads.
        src = batch_labels.inspect(f.clip, f.pref, decode=True)
        self.assertEqual(src.metrics["map_status"], "XODR_ONLY")
        self.assertEqual(src.xodr_evidence["summary"]["tags"]["signal"], 1)
        self.assertFalse(src.xodr_evidence["anchor_saved"])
        record, status = batch_labels.publish(
            src, self.root, self.models, batch_labels.recipe(self.models), True
        )
        self.assertEqual(status, "annotated")
        dest = self.root / "annotations" / f.clip.name
        self.assertEqual(record, batch_labels.validate(src, dest, pages=True))
        self.assertEqual(batch_audit.replay(src, dest)["replayed_frames"], 150)
        self.assertEqual(record["metrics"]["map_profile"], xodr.PROFILE)
        self.assertEqual(record["metrics"]["mapped_lights"], 0)
        g = dest / "fusion" / f.clip.name
        with np.load(g / "wait_bev.npz", allow_pickle=False) as data:
            layer = dict(
                zip(data["channels"].tolist(), data["packed"].transpose(1, 0, 2, 3))
            )
            self.assertTrue(layer["unknown"].any())
            self.assertTrue(np.array_equal(layer["unknown"], layer["signal_invalid"]))
            self.assertFalse(layer["signal_complete"].any())
            bad = dict(data)
            bad["packed"][0, control_bev.CHANNELS.index("red"), 0, 0] = 1
            with self.assertRaisesRegex(ValueError, "signal masks"):
                batch_labels.check_xodr_grid(bad, False)
        with np.load(dest / "scene_bev.npz", allow_pickle=False) as data:
            self.assertTrue(data["packed"][:, 0].any())
            self.assertIn("barrier", data["unavailable"])
        with (g / "control_frames.jsonl").open() as fp:
            row = json.loads(next(fp))
        self.assertEqual(row["waiting"]["E"]["signal"], "unknown")
        self.assertEqual(
            batch_labels.inventory(f.clip, raw=True)["sha256"],
            src.metrics["raw_sha256"],
        )

    def test_explicit_links_and_ambiguous_ids(self):
        vm = test_static.vmap()
        vm["lanes"][0].update(
            wait_line_ids=["E", "not_a_line"], traffic_sign_ids=["1", "2", "other"]
        )
        sign = dict(id="1", sign_type="STOP", position=dict(x=4.0, y=0.0, z=1.0))
        vm["traffic_signs"] = [sign, dict(sign, id="2"), dict(sign, id="2")]
        links, meta = xodr.vector_controls(vm, StaticMap(vm), {})
        self.assertEqual(meta["skipped_signs"], 2)
        self.assertEqual(
            meta["unresolved_references"], dict(traffic_sign_ids=2, wait_line_ids=1)
        )
        self.assertEqual(links["objects"]["S01"]["lanes"], ["a"])
        self.assertNotIn("dim", links["objects"]["S01"])
        graph = control_bev.graph(links)
        self.assertEqual(graph["waiting"]["E"]["rules"], ["stop"])
        self.assertEqual(graph["waiting"]["I"]["rules"], [])
        state = control_bev.states(graph, {})
        self.assertEqual(state["lanes"]["a"]["signal"], "unknown")
        self.assertEqual(state["waiting"]["E"]["seen"], [])
        self.assertEqual(state["waiting"]["I"]["signal"], "unknown")
        self.assertEqual(state["waiting"]["E"]["signal"], "unknown")

    def test_rail_check_uses_segments_and_height(self):
        rails = [np.array([[0, 0, 0], [10, 0, 0]], dtype=float)]
        info = batch_audit.rail_distances([[5, 0, 0], [5, 0, 1]], rails)
        self.assertEqual(info["samples"], 2)
        self.assertEqual(info["within_50cm"], 0.5)
        self.assertEqual(info["p50_m"], 0.5)
        self.assertEqual(batch_audit.rail_distances([], rails), dict(samples=0))

    def test_edited_actor_mask_is_not_a_valid_replay(self):
        f = self.fixture(150)
        src = batch_labels.inspect(f.clip, f.pref)
        batch_labels.scene_labels(src, self.root)
        path = self.root / "scene_bev.npz"
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        data["packed"][4, -1, 0, 0] ^= 1
        np.savez_compressed(path, **data)
        with self.assertRaisesRegex(ValueError, "actor grid"):
            batch_audit.static_and_actors(src, self.root)

    def test_absent_waits(self):
        vm = test_static.vmap()
        vm["wait_lines"] = []
        links, _ = xodr.vector_controls(vm, StaticMap(vm), {})
        g = control_bev.graph(links)
        self.assertTrue(g["signal_unavailable"])
        self.assertFalse(control_bev.WaitGrid(g).render([0, 0, 0, 0], {}).any())

    def test_no_downgrade_after_damage(self):
        f = self.fixture()
        d = f.clip / "map/raw"
        m = ci.read_json(d / "manifest.json")
        with self.assertRaises(ValueError):
            xodr.inventory(d, dict(m, map_status="NO_CONFIRMED_LANES"))
        with self.assertRaises(ValueError):
            xodr.inventory(
                d, dict(m, files={**m["files"], "clipgt/lane.parquet": {"rows": 1}})
            )
        with self.assertRaises(ValueError):
            xodr.inventory(d, dict(m, xodr={}))
        path = f.clip / "map/vector_map.json"
        vm = ci.read_json(path)
        ci.atomic_json(path, dict(vm, scene_id="wrong"))
        identity = signals.maps.clip_identity(f.clip, f.pref)
        with self.assertRaisesRegex(ValueError, "Wrong scene"):
            signals.read_map(f.clip, identity, f.pref)
        ci.atomic_json(path, vm)
        (d / "map.xodr").write_text("<OpenDRIVE/>")
        with self.assertRaisesRegex(ValueError, "verification failed"):
            signals.read_map(f.clip, identity, f.pref)

    def test_road_local_signal_references_and_anchor(self):
        blob = b"""<OpenDRIVE xmlns="urn:road"><road id="a"><lane/>
            <signal id="20" type="TrafficLight" s="12" t="3"/>
            <signalReference id="20"><validity fromLane="-2" toLane="-1"/></signalReference></road>
            <controller id="11"><control signalId="20"/></controller></OpenDRIVE>"""
        (self.root / "map.xodr").write_bytes(blob)
        m = dict(
            map_status=xodr.STATUS,
            files={"map.xodr": {}},
            groups={},
            xodr=xodr.fields.xodr(blob),
        )
        result = xodr.inventory(self.root, m)
        self.assertEqual(result["signals"][1]["validity"][0]["toLane"], "-1")
        self.assertEqual(result["controllers"][0]["controls"][0]["signalId"], "20")
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            self.assertIsNone(xodr.rig_anchor(z))
            z.writestr(
                "rig_trajectories.json",
                json.dumps(dict(T_world_base=np.eye(4).tolist(), poses=["private"])),
            )
            self.assertEqual(set(xodr.rig_anchor(z)), {"T_world_base", "source_sha256"})
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            z.writestr(
                "rig_trajectories.json",
                json.dumps(dict(T_world_base=np.diag([-1, 1, 1, 1]).tolist())),
            )
            self.assertIsNone(xodr.rig_anchor(z))

    def test_no_capture_keeps_missing_scenes_visible(self):
        self.assertEqual(batch.run(batch.parse(["plan", str(self.root)])), 0)
        (self.root / "raw").mkdir()
        args = batch.parse(
            ["pilot", str(self.root), "--no-capture", "--min-free-gib", "0"]
        )
        with patch.object(batch, "capture") as run, patch.object(
            batch_labels, "load_models", return_value=self.models
        ):
            self.assertEqual(batch.run(args), 1)
            run.assert_not_called()
        report = ci.read_json(self.root / "reports/pilot/summary.json")
        self.assertEqual(report["statuses"], dict(missing=25))
        self.assertEqual(report["result"], "INCOMPLETE")
        self.assertIsNone(report["capture_returncode"])

    def test_recipe_family_does_not_ignore_changed_modules_or_models(self):
        recipe = batch_labels.recipe(self.models)
        group = batch_labels.recipe_family(recipe)
        for name, value in [
            ("models", []),
            ("opencv", "changed"),
            ("modules", {**recipe["modules"], "maps.py": "changed"}),
        ]:
            changed = dict(recipe)
            changed.pop("sha256")
            changed[name] = value
            changed["sha256"] = batch_labels.hashes(changed)
            self.assertNotEqual(group, batch_labels.recipe_family(changed))
