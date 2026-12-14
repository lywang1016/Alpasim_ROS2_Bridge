# SPDX-License-Identifier: Apache-2.0
"""Small analytic maps and generated state logs to validate the offline preview."""

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from alpasim_dataset_tools import capture_identity as ci

from auto_annotation import preview
from auto_annotation.static_map import StaticMap, directions, polygon, segment_pixels
from auto_annotation.tests import test_maps as fixtures


def poly(*pts, z=0):
    return dict(points=[dict(x=x, y=y, z=z) for x, y in pts])


def lane(key="a", z=0, reverse=False):
    a, b = (-10, 10) if not reverse else (10, -10)
    return dict(
        id=key,
        centerline=poly((a, 0), (b, 0), z=z),
        left_boundary=poly((a, 2), (b, 2), z=z),
        right_boundary=poly((b, -2), (a, -2), z=z),
    )


def vmap(*lanes):
    return dict(
        frame_id="map",
        lanes=list(lanes or [lane()]),
        road_edges=[dict(id="A", polyline=poly((-10, 2), (10, 2)))],
        wait_lines=[
            dict(id="I", is_implicit=True, polyline=poly((3, 2), (3, -2))),
            dict(id="E", is_implicit=False, polyline=poly((7, 2), (7, -2))),
        ],
    )


class GeometryTest(unittest.TestCase):
    def test_lane_and_conservative_unknown(self):
        g = StaticMap(vmap())
        x, other, stats = g.raster([0.0, 0.0, 0.0, 0.0], {"A": "barrier"})
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x.shape, (9, 256, 256))
        self.assertEqual(stats["road_cells"], 320)
        self.assertTrue(np.array_equal(x[0], x[1]))
        self.assertTrue(np.array_equal(x[0], x[8]))
        self.assertTrue(np.array_equal(x[4] > 0, other["barrier"]))
        self.assertTrue(
            np.array_equal(x[5] > 0, other["wait_lines"] | other["implicit_wait"])
        )
        self.assertTrue(x[6, 108:148, 124:132].all())
        self.assertFalse(x[7].any())
        self.assertFalse(x[:, 0].any())
        self.assertTrue(g.present.all())

    def test_vector_capture_leaves_grid_unchanged(self):
        source = vmap(lane(), lane("overpass", z=7))
        source["road_edges"].append(dict(id="high", polyline=poly((1, 3), (2, 3), z=9)))
        source["road_edges"].append(
            dict(id="gap", polyline=poly((-5, 1), (-5, 95), (5, 95), (5, 1)))
        )
        scene = StaticMap(source)
        ref = [0.0, 0.0, 0.0, 0.0]
        types = {"A": "tall_curb", "high": "barrier"}
        expected, other, metrics = scene.raster(ref, types)
        vectors = {"stale": []}
        actual, overlays, stats = scene.raster(ref, types, vectors=vectors)
        np.testing.assert_array_equal(expected, actual)
        self.assertEqual(other.keys(), overlays.keys())
        for name in other:
            np.testing.assert_array_equal(other[name], overlays[name])
        self.assertEqual(metrics, stats)
        self.assertNotIn("stale", vectors)
        self.assertEqual(len(vectors["road"]), 1)
        self.assertEqual(len(vectors["road_edges"]), 3)
        self.assertEqual(len(vectors["tall_curb"]), 1)
        self.assertEqual(len(vectors["barrier"]), 0)
        self.assertEqual(len(vectors["wait_lines"]), 1)
        self.assertEqual(len(vectors["implicit_wait"]), 1)

    def test_presentation_coordinates_and_rotation(self):
        self.assertEqual(preview.svg.pos(10.25, 2.25), (494, 430))
        scene = StaticMap(vmap())
        vectors = {}
        ref = np.zeros(4)
        static, extras, stats = scene.raster(ref, vectors=vectors)
        actors = [("1", "car", (10.25, 2.25, 0, np.pi / 2, 4, 2, 1, 0))]
        occ, visible = preview.actors_at(actors, ref)
        frame = preview.frame_info(
            static, extras, stats, ref, occ, visible, [], 0, 0, 0
        )
        art = preview.svg.layers(frame, vectors, preview.PALETTE)
        self.assertIn("translate(494.000 430.000)", art["vehicle"])
        self.assertAlmostEqual(
            float(art["vehicle"].split("rotate(")[1].split(")")[0]), -90, places=2
        )
        self.assertIn('width="16.000" height="32.000"', art["vehicle"])
        self.assertIn("M496.00,592.00 496.00,432.00", art["edge"])
        figure = preview.svg.standalone(art, preview.PALETTE)
        self.assertIn(art["wait"], figure)
        self.assertNotIn(art["implicit"], figure)
        self.assertNotIn("<image", figure)
        self.assertEqual(ET.fromstring(figure).attrib["viewBox"], "0 0 1024 1024")

    def test_cardinal_frame(self):
        x = StaticMap(vmap()).raster([0, 0, 0, np.pi / 2])[0]
        self.assertTrue(x[0, 124:132, 108:148].all())
        self.assertTrue(np.allclose(x[6], 0, atol=1e-7))
        self.assertTrue(np.allclose(x[7], -x[0]))

    def test_geometries_and_bounds(self):
        with self.assertRaises(ValueError):
            polygon(np.array([[0, 0], [8, 8]]), np.array([[0, 8], [8, 0]]))
        bad = lane("invalid")
        bad["right_boundary"]["points"] = []
        s = StaticMap(vmap(lane(), bad))
        self.assertEqual(len(s.rejected), 1)
        self.assertFalse(s.raster([1000, 0, 0, 0])[0].any())
        with self.assertRaises(ValueError):
            StaticMap(vmap(lane(), lane()))
        with self.assertRaises(ValueError):
            StaticMap({**vmap(), "frame_id": "other"})

    def test_clip_not_clamp(self):
        def pixels(a, b):
            return set(segment_pixels(np.array([a], float), np.array([b], float)))

        self.assertFalse(pixels((70, -64), (70, 64)))
        self.assertFalse(pixels((-64, -90), (-64, 90)))
        self.assertEqual(len(pixels((-99, 0), (99, 0))), 256)
        self.assertEqual(pixels((99, 0), (-99, 0)), pixels((-99, 0), (99, 0)))
        self.assertEqual(len(pixels((-91, -91), (91, 91))), 256)
        self.assertEqual(len(pixels((64, -77), (64, 70))), 256)

    def test_opposite_movements(self):
        x, _, stats = StaticMap(vmap(lane(), lane("b", reverse=True))).raster([0] * 4)
        self.assertEqual(stats["direction_conflict_cells"], 320)
        self.assertFalse(x[6:].any())
        self.assertTrue(x[0].any())

    def test_height_separation(self):
        scene = StaticMap(vmap(lane(), lane("b", z=6, reverse=True)))
        for h, sign in [(0, 1), (6, -1)]:
            x, _, stats = scene.raster([0, 0, h, 0])
            self.assertEqual(stats["omitted_height_lanes"], 1)
            self.assertTrue(np.allclose(x[0] * sign, x[6]))
        frame = np.zeros((9, 1), float)
        self.assertEqual(
            directions(
                frame, [(np.array([0]), np.array([[0, h, 1, 0]])) for h in (1, 7)]
            ),
            (1, 0),
        )
        self.assertFalse(frame.any())

    def test_pairwise_threshold(self):
        for last, valid in [(15, 1), (16, 0)]:
            frame = np.zeros((9, 1), float)
            pieces = [
                (
                    np.array([0]),
                    np.array([[1, 0, np.cos(np.deg2rad(a)), np.sin(np.deg2rad(a))]]),
                )
                for a in (-15, 0, last)
            ]
            directions(frame, pieces)
            self.assertEqual(frame[8, 0], valid)
            self.assertAlmostEqual(np.linalg.norm(frame[6:8, 0]), valid)

    def test_actors(self):
        objs = [
            ("1", "Heavy Truck", (10, 3, 0, 0, 4, 2, 1, 1)),
            ("2", "cyclist", (10, 3, 0, 0, 0.6, 0.3, 1, 0)),
            ("3", "Person", (0, -2, 0, 0, 0.4, 0.4, 1, 0)),
            ("4", "new", (0, 4, 0, 0, 1, 1, 1, 0)),
        ]
        a, visible = preview.actors_at(objs, np.zeros(4))
        self.assertEqual(len(visible), 4)
        self.assertEqual(a[0].sum(), 32)
        self.assertTrue((a[0] & a[2]).any())
        self.assertTrue(a[0, :128, :128].any())
        self.assertTrue(a[1, :, 128:].any())
        self.assertTrue(a[3, :, :128].any())


def make_states(root, stamps):
    ci.atomic_json(
        root / "capture.json",
        dict(profile=preview.sync.PROFILE, static_available=False),
    )
    validation = ci.read_json(root / "validation.json")
    validation.update(
        static_available=False,
        checks=dict(wizard_and_session_finished=True, recording_finished_normally=True),
    )
    ci.atomic_json(root / "validation.json", validation)
    for k in ("ego", "actors"):
        (root / k).mkdir()
    ego = []
    actors = []
    frames = []
    for i, t in enumerate(stamps):
        sec, nanosec = divmod(t, 10**9)
        common = dict(stamp=dict(sec=sec, nanosec=nanosec), pose_frame_id="map")
        pose = dict(
            position=dict(x=i * 0.03, y=0, z=0), orientation=dict(x=0, y=0, z=0, w=1)
        )
        ego.append(dict(message=dict(**common, child_frame_id="base_link", **pose)))
        a = dict(
            track_id="X",
            label_class="automobile",
            dimensions=dict(x=3.5, y=1.9, z=1.4),
            is_static=False,
            pose={**pose, "position": dict(x=7, y=1, z=0)},
        )
        actor_list = [a, dict(a, track_id="EGO")] if i != 9 else []
        actors.append(dict(message=dict(**common, actors=actor_list)))
        frames.append(dict(stamp_ns=t, ego_line=i, actors_line=i))
    for path, rows in (
        ("ego/ego_state.jsonl", ego),
        ("actors/current.jsonl", actors),
        ("frames.jsonl", frames),
    ):
        (root / path).write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf8"
        )


class RecordingTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.f = fixtures.MapTest()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.f.legacy()
        self.f.run_map()
        self.clip = self.f.clip
        ci.atomic_json(
            self.clip / "map/vector_map.json",
            dict(vmap(), scene_id=self.f.id["scene_id"]),
        )

    def test_current_exact_no_future(self):
        make_states(self.clip, [i * 10**8 for i in range(198)])
        before = {p: p.read_bytes() for p in self.clip.rglob("*") if p.is_file()}
        self.assertEqual(preview.run(self.f.root, self.out, 1, 1, 3), 0)
        run = next(self.out.glob("preview-*"))
        summary = ci.read_json(run / "summary.json")
        self.assertEqual(summary["clips"][0]["selected"], [9, 71, 133])
        self.assertEqual(summary["clips"][0]["windows"], 125)
        page = (run / "index.html").read_text()
        self.assertIn("test_clip_001", page)
        self.assertIn('<html lang="en">', page)
        self.assertNotRegex(page, r"[\u4e00-\u9fff]")
        self.assertIn("Save SVG", page)
        self.assertIn("Label grid", page)
        for anchor in (9, 71, 133):
            root = run / self.clip.name / f"anchor_{anchor:03d}"
            svg = ET.parse(root.with_suffix(".svg")).getroot()
            self.assertEqual(svg.attrib["width"], "3072")
            self.assertTrue(root.with_suffix(".png").is_file())
        with np.load(
            run / self.clip.name / "anchor_009.npz", allow_pickle=False
        ) as arr:
            self.assertEqual(arr["static_map"].shape, (9, 256, 256))
            self.assertFalse(arr["actor_occupancy"].any())
            self.assertEqual(int(arr["t0_ns"]), 900000000)
        with np.load(
            run / self.clip.name / "anchor_071.npz", allow_pickle=False
        ) as arr:
            self.assertTrue(arr["actor_occupancy"][0].any())
            self.assertFalse(arr["actor_occupancy"][:, 127:129, 127:129].any())
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.clip.rglob("*") if p.is_file()}
        )
        with self.assertRaises(ValueError):
            preview.run(self.f.root, self.clip / "out", 1, 1, 3)

    def test_gaps(self):
        make_states(self.clip, [i * 10**8 for i in range(160) if i != 80])
        *_, anchors = preview.read_clip(self.clip, self.f.pref)
        self.assertEqual(anchors, [*range(9, 16), *range(89, 95)])

    def test_raw_geometry_control(self):
        def fits(e):
            return [
                dict(x=p["x"], y=p["y"], z=p["z"] + e)
                for p in vmap()["road_edges"][0]["polyline"]["points"]
            ]

        import pyarrow as pa
        import pyarrow.parquet as pq

        folder = self.clip / "map/raw"
        info = ci.read_json(folder / "manifest.json")
        name = "clipgt/road_boundary.parquet"
        info["files"][name] = {}
        for e in (0.0, 0.2):
            pq.write_table(
                pa.Table.from_pylist(
                    [
                        dict(
                            key=dict(map_id="A"),
                            road_boundary=dict(location=fits(e), category="tall_curb"),
                        )
                    ]
                ),
                folder / name,
            )
            _, cats = preview.raw_check(vmap(), folder, info)
            self.assertEqual(cats, {} if e else {"A": "tall_curb"})

    def test_existing_ros_map_without_auxiliary_tables(self):
        make_states(self.clip, [i * 10**8 for i in range(74)])
        (self.clip / "map/raw").rename(self.out / "hold")
        _, _, raw, _, _, _, anchors = preview.read_clip(self.clip, self.f.pref)
        self.assertEqual(raw["status"], "VECTOR_ONLY")
        self.assertEqual(anchors, [9])

    def test_duplicate_rejected(self):
        make_states(self.clip, [i * 10**8 for i in range(80)] + [0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            preview.read_clip(self.clip, self.f.pref)
