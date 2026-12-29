"""Test actual selector order and the same C++ geometry used by the two deployments."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from deploy import build
from release import ROOT, plan
from step_E.online_de06.order import winner, verify


def candidate(name, f, s, q=0.5, **flags):
    return dict(
        id=name,
        kind="P" if name == "p" else "OPT",
        F=f,
        S2=s,
        Q=q,
        hash=("0" if name == "p" else "1") * 64,
        **flags,
    )


class Selection(unittest.TestCase):
    def test_ties_and_rejected_candidates(self):
        p = candidate("p", 1, 50, road_ok=False)
        x = candidate("x", 1, 50, raw_c=True, introduced_raw=True, old_eligible=False)
        self.assertIs(winner([p, x]), p)
        x["Q"] += 1e-13
        self.assertIs(winner([p, x, x | {"id": "y"}]), x)
        self.assertIs(winner([p, candidate("b", 0, 99)]), p)
        self.assertEqual(winner([p, candidate("b", 1, 55, road_ok=False)])["id"], "b")

    def test_no_spurious_brake_or_stale_hash(self):
        p = candidate("p", 1, 1)
        r = dict(
            pool=[p],
            chosen_id="p",
            all_F0=False,
            brake_attempted=False,
            brake_error=None,
            parent_hash=p["hash"],
            out_hash=p["hash"],
        )
        self.assertIs(verify(r), p)
        for change in [
            dict(brake_attempted=True),
            dict(out_hash="b" * 64),
            dict(all_F0=True),
            dict(pool=[p, p]),
        ]:
            with self.assertRaises(ValueError):
                verify(r | change)

    def test_generations_do_not_share_claims(self):
        for g in "ABCDE":
            old = plan(g, "SMOKE", version="DE05")
            previous = plan(g, "SMOKE", version="DE06")
            current = plan(g, "SMOKE")
            self.assertEqual(old == previous, g in "ABC")
            self.assertEqual(previous == current, g == "A")
            for before, after, changed in (
                (old, previous, "DE"),
                (previous, current, "BCDE"),
            ):
                for a, b in zip(before, after, strict=True):
                    for key in ("seed", "protocol_id", "uuid", "asset_commit"):
                        self.assertEqual(a[key], b[key])
                    if g in changed:
                        self.assertNotEqual(a["key"], b["key"])
                        self.assertNotEqual(a["method_id"], b["method_id"])

    @unittest.skipUnless("AE01_NATIVE" in os.environ, "needs native checkout")
    def test_real_de06_kinematics(self):
        with tempfile.TemporaryDirectory() as d:
            ext = build(Path(d), Path(os.environ["AE01_NATIVE"]), "D")
            env = dict(os.environ, PYTHONPATH=str(ext), DE03_MODE="D", DE04_GROUP="D")
            env.update({k: str(ext) for k in "TWUXOK"})
            subprocess.run(
                [sys.executable, "-B", ROOT / "step_E/online_de06/boundary_cases.py"],
                env=env,
                cwd=ext,
                check=True,
            )
