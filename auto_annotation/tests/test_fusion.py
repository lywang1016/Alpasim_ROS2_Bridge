# SPDX-License-Identifier: Apache-2.0
"""Step 6C regression checks on typed graph joins, timing, masks and publication."""
import json
import math
import unittest
from copy import deepcopy

import numpy as np
from alpasim_dataset_tools import capture_identity as ci
from alpasim_dataset_tools import jepa_sync as sync

from auto_annotation import control_bev as bev
from auto_annotation import controls, fusion, signs
from auto_annotation.tests import test_controls, test_lights


def network():
    lane = dict(
        left=[[0, 3], [12, 3]], right=[[0, 0], [12, 0]], direction="STRAIGHT_TURN"
    )

    def head(mid, linked):
        return dict(
            kind="light",
            map_id=mid,
            xyz=[18, 1, 5],
            lanes=linked,
            category="traffic_light",
        )

    return dict(
        lanes={"3": dict(**lane, wait=["W"]), "4": dict(**lane, wait=[])},
        waiting={
            "W": dict(implicit=False, points=[[10, 1], [10, 3]], category="STOP"),
            "Z-4": dict(implicit=True, points=[[9, 1], [9, 3]], category="UNKNOWN"),
        },
        objects=dict(
            L31=head("01", ["3", "4"]),
            L32=head("02", ["3"]),
            L33=head("03", []),
            S01=dict(
                kind="stop",
                map_id="01",
                xyz=[11, 0, 2],
                lanes=["3"],
                category=signs.STOP,
            ),
        ),
    )


def render(graph, obs, ref=(0, 0, 0, 0)):
    states = bev.states(graph, obs)
    data = bev.WaitGrid(graph).render(ref, states["waiting"])
    values = np.unpackbits(data, axis=-1, bitorder="little")
    return states, dict(zip(bev.CHANNELS, values, strict=True))


class GraphTest(unittest.TestCase):
    def setUp(self):
        self.data = network()
        self.g = bev.graph(self.data)
        self.obs = dict(L31=dict(label="green"), L32=dict(label="green"))

    def test_join_by_id_only(self):
        info = bev.coverage(self.g)["light"]
        self.assertEqual(
            (info["objects"], info["unlinked"], info["lanes"], info["with_wait"]),
            (3, 1, 2, 1),
        )
        self.assertEqual(self.g["waiting"]["W"]["lights"], ["L31", "L32"])
        self.assertEqual(self.g["waiting"]["Z-4"]["lanes"], [])
        self.assertEqual(self.g["lanes"]["4"]["wait"], [])
        self.assertEqual(self.g["lanes"]["3"]["rules"], ["stop"])
        self.assertEqual(self.g["lanes"]["3"]["signs"], ["S01"])
        self.assertNotIn("L33", self.g["lanes"]["4"]["lights"])

    def test_direction_and_markings(self):
        _, m = render(self.g, self.obs)
        self.assertEqual(np.nonzero(m["green"])[0].tolist(), [108] * 4)
        self.assertEqual(np.nonzero(m["green"])[1].tolist(), [122, 123, 124, 125])
        self.assertTrue(np.array_equal(m["signal_complete"], m["green"]))
        self.assertEqual(m["implicit_wait"].sum(), 4)
        self.assertFalse((m["implicit_wait"] & m["signal_complete"]).any())
        self.assertEqual(m["map_stop"].sum(), 4)
        self.assertFalse(m["seen_stop"].any())
        _, shift = render(self.g, self.obs, (1, 0, 0, 0))
        self.assertTrue(shift["green"][110].any())
        _, rot = render(self.g, self.obs, (0, 0, 0, math.pi / 2))
        self.assertTrue(rot["green"][:, 148].any())
        _, far = render(self.g, self.obs, (-200, 0, 0, 0))
        self.assertFalse(any(np.any(a) for a in far.values()))

    def test_disagreement_partial_and_arrows(self):
        for one, two, want in [
            ("red", "green", "conflict"),
            ("red", "unknown", "partial"),
            ("red,right", "red,right", "compound"),
            ("unknown", "unknown", "unknown"),
        ]:
            with self.subTest(want=want):
                st, m = render(self.g, dict(L31=dict(label=one), L32=dict(label=two)))
                self.assertEqual(st["waiting"]["W"]["signal"], want)
                self.assertTrue(m[want].any())
                self.assertFalse(m["signal_complete"].any())
                self.assertTrue(np.array_equal(m["signal_invalid"], m["linked_light"]))
                self.assertFalse(any(m[k].any() for k in bev.CIRCLES))
        st, m = render(self.g, dict(L31=dict(label="yellow")))
        self.assertEqual(st["lanes"]["4"]["signal"], "yellow")
        self.assertEqual(st["lanes"]["3"]["signal"], "partial")
        self.assertFalse(m["yellow"].any())

    def test_camera_conflict_and_prior(self):
        self.obs.update(
            L32=dict(label="unknown", reason="camera_conflict"),
            S01=dict(label="yield", map_check="conflict"),
        )
        _, m = render(self.g, self.obs)
        for chan in ("conflict", "map_stop", "seen_yield", "sign_conflict"):
            self.assertTrue(m[chan].any())
        self.assertFalse(m["seen_stop"].any())
        self.assertFalse(m["map_yield"].any())

    def test_shared_wait_across_lanes(self):
        self.data["lanes"]["4"]["wait"] = ["W"]
        self.data["objects"]["L33"]["lanes"] = ["4"]
        self.obs["L33"] = dict(label="red")
        st, m = render(bev.graph(self.data), self.obs)
        self.assertEqual(st["lanes"]["3"]["signal"], "green")
        self.assertTrue(m["conflict"].any())
        self.assertFalse(m["green"].any())

    def test_multiple_waits(self):
        self.data["lanes"]["3"]["wait"].append("Z-4")
        st, m = render(bev.graph(self.data), self.obs)
        self.assertEqual(st["lanes"]["3"]["signal"], "green")
        self.assertEqual(st["waiting"]["W"]["signal"], "ambiguous_wait")
        self.assertFalse(m["green"].any())
        self.assertEqual(m["ambiguous_wait"].sum(), 8)

    def test_overlapping_cells_do_not_inherit_last_color(self):
        self.data["lanes"]["4"]["wait"] = ["Z-4"]
        self.data["objects"]["L31"]["lanes"] = ["3"]
        self.data["objects"]["L33"]["lanes"] = ["4"]
        self.data["waiting"]["Z-4"]["points"] = [[10, 2], [10, 4]]
        self.obs["L33"] = dict(label="red")
        _, m = render(bev.graph(self.data), self.obs)
        self.assertEqual(m["overlap"].sum(), 2)
        self.assertEqual(m["conflict"].sum(), 2)
        self.assertEqual(m["signal_complete"].sum(), 4)
        self.assertFalse((m["overlap"] & m["signal_complete"]).any())
        old = self.data["waiting"]
        self.data["waiting"] = dict(reversed(list(old.items())))
        _, other = render(bev.graph(self.data), self.obs)
        for name in m:
            np.testing.assert_array_equal(m[name], other[name])

    def test_invalid_graph_stops(self):
        for lane in (["missing"], ["3", "3"]):
            bad = deepcopy(self.data)
            bad["objects"]["L31"]["lanes"] = lane
            with self.assertRaises(ValueError):
                bev.graph(bad)
        self.data["objects"]["L31"]["map_id"] = "02"
        with self.assertRaises(ValueError):
            bev.graph(self.data)

    def test_stop_ahead_is_not_a_stop_sign(self):
        self.data["objects"]["S01"].update(
            kind="sign", category="TRAFFIC_SIGN_WARNING_W3_STOP_AHEAD"
        )
        _, m = render(bev.graph(self.data), self.obs)
        self.assertFalse(m["map_stop"].any())

    def test_empty_scene(self):
        _, m = render(bev.graph(dict(objects={}, lanes={}, waiting={})), {})
        self.assertFalse(any(np.any(a) for a in m.values()))


class FusionTest(unittest.TestCase):
    def setup_reports(self):
        builder = test_controls.PipelineTest()
        self.addCleanup(builder.doCleanups)
        opts, out, rows = builder.prepare(portable=True)
        p = rows.parent / "map_links.json"
        link = ci.read_json(p)
        link["objects"]["S01"].update(xyz=[5, 0, 2], lanes=["21"])
        link["objects"]["S02"].update(xyz=[8, 1, 2])
        link["waiting"]["wait42"] = dict(
            points=[[3, 0], [3, 2]], implicit=False, category="STOP"
        )
        link["lanes"]["21"]["wait"] = ["wait42"]
        ci.atomic_json(p, link)
        b = controls.run(opts, test_lights.Stub(), test_controls.FakeSign(["stop"] * 8))
        self.aa = rows.parent.parent
        self.bb = b
        self.options = fusion.parse(
            [
                str(self.aa.parent),
                str(out),
                str(out.parent / "results"),
                "--latest",
                "--clip",
                "test_clip_001",
                "--focus",
                "L01",
            ]
        )

    def test_report_roundtrip(self):
        self.setup_reports()
        c = fusion.run(self.options)
        self.assertNotIn("@@DATA@@", (c / "index.html").read_text())
        clip = c / "test_clip_001"
        frames = list(sync.lines(clip / "control_frames.jsonl"))
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0]["waiting"]["wait42"]["signal"], "unknown")
        self.assertEqual(frames[1]["waiting"]["wait42"]["signal"], "green")
        self.assertEqual(frames[0]["waiting"]["wait42"]["seen"], [])
        self.assertEqual(frames[1]["waiting"]["wait42"]["seen"], ["stop"])
        self.assertNotIn("cells", frames[1])
        npz = clip / "wait_bev.npz"
        with np.load(npz, allow_pickle=False) as ar:
            self.assertEqual(ar["packed"].shape, (4, len(bev.CHANNELS), 256, 32))
            self.assertEqual(
                ar["stamp_ns"].tolist(), [int(f["stamp_ns"]) for f in frames]
            )
        self.assertFalse(bev.read_masks(npz, 0)["green"].any())
        self.assertTrue(bev.read_masks(npz, 1)["green"].any())

    def test_mismatch_aborts_without_output(self):
        self.setup_reports()
        p = self.bb / "test_clip_001/lights.jsonl"
        rows = list(sync.lines(p))
        for field, new in (
            ("stamp_ns", "1"),
            ("recording_uuid", "wrong"),
            ("index", 9),
        ):
            changed = deepcopy(rows)
            changed[2][field] = new
            p.write_text("".join(json.dumps(r) + "\n" for r in changed))
            with self.assertRaises(ValueError):
                fusion.run(self.options)
            self.assertFalse(list(self.options.output.iterdir()))
        p.write_text("".join(json.dumps(r) + "\n" for r in rows[:-1]))
        with self.assertRaises(ValueError):
            fusion.run(self.options)
        self.assertFalse(list(self.options.output.iterdir()))

    def test_causality_no_backfill(self):
        self.setup_reports()
        p = self.bb / "test_clip_001/lights.jsonl"
        rows = list(sync.lines(p))
        rows[0]["observations"][0]["confirmed"] = rows[1]["observations"][0][
            "confirmed"
        ]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "confirmation"):
            fusion.run(self.options)

    def test_verify_exact_parent(self):
        self.setup_reports()
        bad = self.aa.parent / "signals-newer"
        bad.mkdir()
        (bad / "summary.json").write_text("{}")
        self.assertEqual(fusion.pair(self.options)[0], self.aa)
        p = self.aa / "test_clip_001/map_links.json"
        p.write_text(p.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            fusion.run(self.options)
        self.options.projections = bad
        with self.assertRaisesRegex(ValueError, "hash"):
            fusion.pair(self.options)

    def test_same_tag_wrong_map_id(self):
        self.setup_reports()
        p = self.bb / "test_clip_001/signs.jsonl"
        rows = list(sync.lines(p))
        rows[-1]["observations"][0]["map_id"] = "251"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "membership"):
            fusion.run(self.options)
