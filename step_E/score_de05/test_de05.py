"""Compare deployed binaries at an identical station and the two production Python layers."""

import csv
import ctypes as ct
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import scoring
from decision import inputs
from dynamics import Initial
from independent import metrics, close, check
from step_C.online_c02.navigation import route_progress
from step_E.path_cost import spatial
from step_E.st_e02.geometry import Axis, angles, legal_prefix
from step_E.st_e02 import search
from step_E.online_de03.conditional import gate

OLD = Path(os.environ["PA"]) / "bundleD"
OUT = Path(os.environ["O"]) / "tests"


def legacy(name, file):
    spec = importlib.util.spec_from_file_location(name, OLD / file)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def save(file, rows):
    with (OUT / file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


class Buffer(unittest.TestCase):
    def test_boundary_and_persistence(self):
        values = np.array([-0.1, 0.0, 0.4999, 0.5, 0.5001, 0.52, 0.496])
        d = np.ones((len(values) * 2 + 1, 64))
        d[:7, 0] = values
        d[7:14, -1] = values
        grid = np.where(d <= 0.5, 0.75, 0.5)
        q = np.full(len(d), 0.8)
        e = scoring.road_exposure(d, len(d))
        z = dict(
            road=grid,
            obs=np.ones_like(d),
            box_o=np.ones_like(d),
            box_r=d,
            hit_r_grid=grid <= 0.5,
            hit_r_geom=d <= 0.5,
            hit_r=d <= 0.5,
            first_r=e.first,
            ticks_r=e.ticks,
            peak_r_m=e.peak_m,
            integral_r_m_sec=e.integral_m_sec,
            risk_r=e.risk,
            Q=q,
        )
        p = OUT / "boundary.npz"
        np.savez_compressed(p, **z)
        with np.load(p) as a:
            expected = metrics(a, a["Q"])
            for k in ("first_r", "ticks_r", "peak_r_m", "integral_r_m_sec", "risk_r"):
                close(a[k], expected[k], k)
            np.testing.assert_array_equal(a["box_r"] <= 0.5, a["hit_r"])
        save(
            "boundary.csv",
            [
                dict(
                    row=i,
                    frame=1 + t,
                    d=d[i, t],
                    grid=grid[i, t],
                    grid_hit=grid[i, t] <= 0.5,
                    geom_hit=d[i, t] <= 0.5,
                    first=e.first[i],
                    ticks=e.ticks[i],
                    duration=0.1 * e.ticks[i],
                    peak=e.peak_m[i],
                    integral=e.integral_m_sec[i],
                    risk=e.risk[i],
                )
                for i in range(len(d))
                for t in [0 if i < 7 else 63]
            ],
        )
        self.assertEqual(
            e.first.tolist(), [1, 1, 1, 1, 0, 0, 1, 64, 64, 64, 64, 0, 0, 64, 0]
        )
        self.assertEqual(e.peak_m[3], 0.0)
        for bad in [grid <= 0.5, (d <= 0.5).astype(int)]:
            with self.assertRaises(ValueError):
                scoring.road_exposure(d, len(d), bad)
        with self.assertRaises(ValueError):
            scoring.road_exposure(np.full((1, 64), np.nan), 1)
        with self.assertRaises(ValueError):
            scoring.road_exposure(np.zeros((1, 65)), 1)

    def test_spatial_and_beam(self):
        old = legacy("old_spatial", "step_E/path_cost/spatial.py")
        previous = legacy("step_E.st_e02.legacy_search", "step_E/st_e02/search.py")
        oldlib = ct.CDLL(str(OLD / "e02.so"))
        previous.kernel = lambda: oldlib
        self.assertEqual(previous.CONFIG, search.CONFIG)
        f = inputs("D-S2_107")
        f["sent"] = 1
        axis = Axis(f, np.zeros(8), 1.25)
        path = SimpleNamespace(
            s=np.arange(3) * 0.25,
            u=np.arange(3) * 0.25,
            kappa=np.zeros(3),
            offset=np.zeros(3),
        )

        # Negative anchor is deliberately excluded. The unvisited endpoint has the opposite event.
        def layer(g, d):
            return spatial.Layer(
                np.array([0.0, g, g]), np.array([-0.1, d, d]), np.ones(3, bool)
            )

        out = []
        for g, d in [
            (0.5, 0.52),
            (0.75, 0.496),
            (0.5, 0.5001),
            (0.75, 0.5),
            (0.25, 0.4999),
            (0.0, 0.0),
            (0.0, -0.02),
        ]:
            rail = layer(g, d)
            a = old.path_cost(path, layer(2.0, 2.0), rail)
            b = spatial.path_cost(path, layer(2.0, 2.0), rail)
            self.assertEqual(
                (a["hit_road"], b["hit_road"]), (int(g <= 0.5), int(d <= 0.5))
            )
            self.assertEqual(a["A"], b["A"])
            self.assertEqual(
                spatial.path_cost(path, rail, layer(2.0, 2.0))["hit_static"],
                int(g <= 0.5),
            )
            # Five obstacle hits make the C++ joint risk invertible for both road tiers.
            o = np.where(np.arange(64) < 5, 0.25, 2.0)[:, None]
            so = np.where(np.arange(64) < 5, 0.15, 2.0)[:, None]
            graph = dict(
                st=np.array([0.0, axis.L]),
                om=np.zeros((64, 2)),
                rm=np.zeros(2),
                road=np.array([g, 2.0]),
                body=np.array([d, 1.0 if d <= 0.5 else 0.2]),
                obs=np.tile(o, (1, 2)),
                obj=np.tile(so, (1, 2)),
            )
            track = min(
                5.0,
                abs(axis.ref[-1]) / (1 + axis.ref[-1])
                + 0.04 * (axis.ref[-1] - axis.ref[-2]) * 10,
            )
            collision = scoring.exposure(o.T <= 0.5, so.T)
            for engine, criterion, sp in [(previous, g, a), (search, d, b)]:
                labels, stats, n = engine.beam(
                    axis, graph, np.zeros(3), 1, commands=[0.0], exhaustive=True
                )
                self.assertEqual(n, 64)
                close(labels[:, 0, 0], np.zeros(64), "station")
                t = int(criterion <= 0.5)
                close(labels[:, 0, 6], np.full(64, t), "first")
                gap = np.full((1, 64), d)
                exp = scoring.exposure(np.full((1, 64), bool(t)), gap)
                score = float(labels[-1, 0, 16] + 0.3 * track)
                close(score, scoring.total(collision, exp, 0.0)[0], "beam risk")
                rr = 3 * (1 - score / 5) - 2 * collision.risk[0] if t else 0.0
                close(rr, exp.risk[0], "road risk")
                out.append(
                    dict(
                        version="DE05" if engine is search else "DE04",
                        grid=g,
                        geom=d,
                        hit_r_grid=int(g <= 0.5),
                        hit_r_geom=int(d <= 0.5),
                        spatial_hit=sp["hit_road"],
                        tier=sp["tier"],
                        spatial_severity=sp["road"],
                        A=sp["A"],
                        J=sp["J"],
                        station=0,
                        first_cpp=labels[-1, 0, 6],
                        last_s=labels[-1, 0, 0],
                        L=axis.L,
                        first_c=labels[-1, 0, 5],
                        risk_c=collision.risk[0],
                        ticks_r=exp.ticks[0],
                        cpp_score_without_track=score,
                        cpp_risk_r=rr,
                        python_risk_r=exp.risk[0],
                    )
                )
            graph["rm"][0] = 6
            _, stats, n = search.beam(
                axis, graph, np.zeros(3), 1, commands=[0.0], exhaustive=True
            )
            self.assertEqual(n, 0)
            self.assertEqual(stats[0, 5], 1)
        save("internal.csv", out)
        bad = layer(0.5, 0.2)
        bad.valid[1] = False
        with self.assertRaises(spatial.Rejected):
            spatial.path_cost(path, layer(2.0, 2.0), bad)

    def test_unchanged_soft_score_and_obstacle(self):
        old = legacy("old_score", "scoring.py")
        f = inputs("D-S2_107")
        x, r = f["xyz"], f["rot"]
        progress = route_progress(f["route"], f["off"], x + r @ f["off"])
        grid = np.tile(np.array([0.5, 0.75] * 3)[:, None], (1, 64))
        d = np.where(grid == 0.5, 0.52, 0.496)
        obs = np.full_like(d, 2.0)
        obs[0, 12] = 0.5
        signed_o = obs.copy()
        signed_o[0, 12] = 0.52
        signed_o[1, 2] = 0.496
        args = (
            np.dstack((x[:, :, :2], angles(r))),
            Initial(*f["state"]),
            obs,
            grid,
            progress,
        )
        kw = dict(signed_o=signed_o, signed_r=d)
        a = old.score(*args, **kw)
        b = scoring.score(*args, **kw, road_hits=d <= 0.5)
        for k in ("q", "safety", "progress_term", "quality", "first_collision_tick"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        for k in ("ticks", "first", "risk", "peak_m", "integral_m_sec"):
            np.testing.assert_array_equal(
                getattr(a.obstacle, k), getattr(b.obstacle, k)
            )
        np.testing.assert_array_equal(a.dynamics.feasible, b.dynamics.feasible)
        self.assertEqual(b.first_road_tick.tolist(), [0, 1, 0, 1, 0, 1])
        self.assertEqual(b.first_collision_tick.tolist(), [13, 0, 0, 0, 0, 0])
        self.assertEqual(
            scoring.choose(b),
            max(
                range(6),
                key=lambda j: (bool(b.dynamics.feasible[j]), b.s[j], b.q[j], -j),
            ),
        )
        save(
            "six.csv",
            [
                dict(
                    k=j,
                    F=b.dynamics.feasible[j],
                    Q_old=a.q[j],
                    Q_new=b.q[j],
                    safety=b.safety[j],
                    first_c=b.first_collision_tick[j],
                    first_old=a.first_road_tick[j],
                    first_new=b.first_road_tick[j],
                    risk_c=b.obstacle.risk[j],
                    S_old=a.s[j],
                    S_new=b.s[j],
                )
                for j in range(6)
            ],
        )
        obs[1, 2] = 0
        with self.assertRaises(ValueError):
            scoring.score(*args, **kw, obstacle_hits=np.zeros_like(obs, bool))

    def test_prefix_and_trigger(self):
        self.assertEqual(gate(0, 1, 0.01), ())
        self.assertEqual(gate(64, 1, 0.5), ("future_road",))
        self.assertEqual(gate(0, 1, 0.0), ("current_contact",))
        self.assertEqual(
            gate(0, 0, 0.52, repair=True), ("dense_road", "all_infeasible")
        )
        s = np.arange(5.0)

        def legal(gap, rm):
            return legal_prefix((s, np.array(gap), np.array(rm)), s).tolist()

        check(
            legal([-0.1, 0, 0.01, 0.3, 1], [0] * 5) == [False, False, True, True, True],
            "recover",
        )
        check(
            legal([1, 0.49, 0, 0.51, 1], [0] * 5) == [True, True, False, False, False],
            "reentry",
        )
        check(
            legal([1] * 5, [0, 0, 5, 0, 0]) == [True, True, False, False, False],
            "unknown",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
