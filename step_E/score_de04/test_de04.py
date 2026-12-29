"""DE04 boundary, wire, unknown input, exposure and negative audit tests."""

from pathlib import Path
from types import SimpleNamespace as NS
import json
import os
import unittest
import numpy as np

import scoring
from decision import inputs
from independent import metrics, plans
from step_B.online_de04.pure import selected_plan
from step_C.online_c02.bridge import rank_for_shadow, ProtocolError
from step_C.online_c02.clock import Clock
from step_E.online_de03.conditional import gate
from step_E.online_de03.live_input import optimize_current
from step_E.online_de03.reference import local_arrays


class TestDE04(unittest.TestCase):
    def test_clock_and_wire(self):
        clock = Clock(1_000_000, 11_000_000, 11_000_000)
        self.assertTrue(clock.issue_control(clock.last - 100000))
        self.assertFalse(clock.issue_control(clock.last))
        self.assertEqual(
            tuple(clock.ticks(clock.last)),
            tuple(range(clock.last + 100000, 11000001, 100000)),
        )
        with self.assertRaisesRegex(ValueError, "terminal"):
            optimize_current(dict(t0=clock.last), None, None, scores=None, clock=clock)
        with self.assertRaisesRegex(ValueError, "terminal"):
            selected_plan(NS(terminal=True))

    def test_pure_even_if_all_infeasible(self):
        f = inputs("E-S4_106")
        self.assertFalse(f["F"].any())
        n = 6
        s = NS(dynamics=NS(traces=dict(v_mid=np.zeros((n, 64)), ax=np.zeros((n, 64)))))
        k = scoring.rank_index(f["F"], np.arange(6.0), np.zeros(n))
        sel = NS(
            terminal=False,
            xyz=f["xyz"],
            rot=f["rot"],
            winner=k,
            scores=s,
            future=NS(times=f["times"]),
        )
        d = selected_plan(sel)
        self.assertEqual(k, 5)
        self.assertEqual(d.method, "P")
        args = (
            int(f["times"][0]) - 100000,
            f["times"],
            d.vectors,
            d.output["plan_hash"],
        )
        t, x, _ = local_arrays(*args)
        self.assertEqual(len(t), 65)
        np.testing.assert_array_equal(x[1:], f["xyz"][k])
        with self.assertRaises(ValueError):
            local_arrays(args[0], args[1][1:], *args[2:])
        with self.assertRaises(ValueError):
            local_arrays(*args[:3], "0" * 64)

    def test_now_is_only_a_gate(self):
        self.assertEqual(gate(0, 1, -0.01), ("current_contact",))
        self.assertEqual(gate(0, 1, 0.2), ())
        self.assertEqual(gate(0, 1, 0.2, repair=True), ("all_infeasible",))
        x = np.ones((1, 65))
        x[0, 0] = -0.1
        self.assertEqual(scoring.exposure(x[:, 1:] <= 0.5, x[:, 1:]).first[0], 0)
        with self.assertRaises(ValueError):
            scoring.exposure(x <= 0.5, x)

    def test_reentry_and_geometry_not_dilated_twice(self):
        g = np.ones((3, 64))
        g[:, [0, 1, 17, 30]] = 0.5
        d = g.copy()
        d[0, 1] = 0.55
        d[1, 1] = 0.2
        d[2, 1] = -0.1
        e = scoring.exposure(g <= 0.5, d)
        self.assertTrue(np.all(e.ticks == 4))
        self.assertTrue(np.all(np.diff(e.risk) > 0))
        np.testing.assert_allclose(e.integral_m_sec, [0, 0.03, 0.06])
        g[1, 18:30] = 0.25
        d[1, 18:30] = 0.2
        z = dict(road=g, obs=g, box_o=d, box_r=d)
        m = metrics(z, np.ones(3))
        np.testing.assert_allclose(m["risk_c"], scoring.exposure(g <= 0.5, d).risk)
        self.assertGreater(m["risk_c"][1], m["risk_c"][2])

    def test_unknown_fails_closed(self):
        with self.assertRaisesRegex(ProtocolError, "unknown geometry"):
            rank_for_shadow(
                dict(scope="a", t_us=1, known=False),
                scope="a",
                t_us=1,
                edge_idx=1,
                initial=None,
                progress=None,
                scoring=scoring,
            )
        with self.assertRaises(ValueError):
            scoring.rank_index([True] * 6, [0] * 5 + [np.nan], [0] * 6)

    def test_partial_fitted_axis_and_tampering(self):
        folder = Path(os.environ["T"]) / "history"
        name = "E-S4_106"
        a = json.loads((folder / (name + ".json")).read_text())
        with np.load(folder / (name + ".npz")) as arch:
            tree = {n[5:]: arch[n] for n in arch.files if n.startswith("tree_")}
        six = dict(F=np.zeros(6, bool))
        for k, v in a["results"]["P"].items():
            if type(v) in (int, float):
                six[k.replace("hit_ticks", "ticks")] = np.repeat(v, 6)
        args = (
            tree,
            a["results"],
            a["pool"],
            2,
            six,
            a["calls"],
            1,
            a["reasons"],
            a["gap"],
            a["method"],
            a["branch"],
            a["status"],
        )
        self.assertGreater(plans(*args), 1)
        self.assertLess(a["results"]["OUT"]["end_s"], a["diagnostics"]["G"]["length"])
        tree["P_trace_hit_c"][0, 3] ^= True
        with self.assertRaises(ValueError):
            plans(*args)
        tree["P_trace_hit_c"][0, 3] ^= True
        a["pool"][0]["risk_r"] += 0.01
        with self.assertRaises(ValueError):
            plans(*args)

    def test_stop_and_last_success_are_different(self):
        from independent import stop_record

        ledger = [
            dict(timestamp_us=t, x=i, y=0, z=0, qx=0, qy=0, qz=0, qw=1)
            for i, t in enumerate((100000, 200000))
        ]
        choices = [
            dict(step=0, t0_us=100000, method="SEARCH"),
            dict(step=1, t0_us=200000, method="NO_VALID_OUTPUT"),
        ]
        search = dict(
            reasons=["all_infeasible"],
            metrics={"S_v2": dict(st_called=False)},
            results={"P": dict(reject="F")},
        )
        item = stop_record(choices[-1], choices, ledger, search)
        self.assertEqual(item["last_success"]["pose"][0], 0.0)
        self.assertEqual(item["stop_state"]["pose"][0], 1.0)
        with self.assertRaises(ValueError):
            stop_record(choices[-1], choices, ledger[:-1], search)


if __name__ == "__main__":
    unittest.main(verbosity=2)
