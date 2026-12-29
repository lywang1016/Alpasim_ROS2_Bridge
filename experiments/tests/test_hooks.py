"""Apply the production hooks twice in a single process, with a disposable job tree."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from release import HERE, LOCK
from a_pilot.common import readj, savej


@unittest.skipUnless(
    "AE01_NATIVE" in os.environ, "set AE01_NATIVE to a pinned native checkout"
)
class Hooks(unittest.TestCase):
    def test_frozen_scoring_in_both_bundles(self):
        from deploy import build

        regression = """import numpy as np
import scoring
from step_E.online_de03.conditional import gate
import importlib.util
import os
assert bool(importlib.util.find_spec("step_C.online_c02.source")) == (os.environ["DE03_MODE"]=="E")
d = np.ones((3,64))
d[:,-1] = [0.4999, 0.5, 0.5001]
e = scoring.road_exposure(d,3)
np.testing.assert_array_equal(e.first,[64,64,0])
np.testing.assert_array_equal(e.ticks,[1,1,0])
np.testing.assert_allclose(e.peak_m,[.0001,0.,0.])
assert gate(e.first[2],1,.52) == ()
assert gate(e.first[1],1,.52) == ("future_road",)
assert gate(0,1,0) == ("current_contact",)
assert gate(0,0,.52,repair=True) == ("dense_road","all_infeasible")
f, q, s = np.zeros(6,bool), np.zeros(6), np.arange(6.)
assert scoring.rank_index(f,s,q,0) == 5
f[1]=True
assert scoring.rank_index(f,s,q,5) == 1
f[:]=True
s[:]=10
assert scoring.rank_index(f,s,q,4) == 4
q[[2,5]]=1
assert scoring.rank_index(f,s,q,4) == 2
"""
        with TemporaryDirectory() as work:
            for mode in "DE":
                with self.subTest(mode=mode):
                    ext = build(Path(work), Path(os.environ["AE01_NATIVE"]), mode)
                    subprocess.run(
                        [sys.executable, "-B", "-c", regression],
                        cwd=ext,
                        check=True,
                        env=dict(os.environ, PYTHONPATH=str(ext), DE03_MODE=mode),
                    )

    def test_sequential_native_overlays(self):
        import deploy, native_run

        native = Path(os.environ["AE01_NATIVE"])
        original = readj(HERE.parent / "step_A/config/reference.lock.json")[
            "home_overlay_digests"
        ]
        for g, m in zip("ABCDE", "ADEDE", strict=True):
            with self.subTest(group=g), TemporaryDirectory() as work:
                job = Path(work)
                (job / "setup").mkdir()
                (job / "native").mkdir()
                (job / "setup/compose-a.yaml").write_text(
                    "services: {runtime-0: {volumes: [], environment: []}, controller-0: {volumes: [], environment: []}}"
                )
                (job / "native/generated-user-config-0.yaml").write_text(
                    "max_rollout_retries: 1"
                )
                info = {
                    "overlays": native_run.overlay(native, job / "overlay"),
                    "configs": {},
                }
                savej(job / "setup/verified.json", info)
                if m != "A":
                    (job / ("bundle" + m)).mkdir()
                    savej(job / ("container_" + m + ".json"), dict(bundle={}))
                clock = dict.fromkeys(
                    "run asset_sha scene first source_last planned_last last nodes intervals tail dt".split(),
                    "1",
                )
                deploy.overlay(job, info, m, clock, g, native, job)
                self.assertEqual(LOCK["home_overlay_digests"], original)
                self.assertEqual(
                    native_run.load(job / "native/generated-user-config-0.yaml")[
                        "max_rollout_retries"
                    ],
                    0,
                )
                cfg = native_run.load(job / "setup/compose-a.yaml")["services"][
                    "runtime-0"
                ]
                self.assertEqual(
                    any(":/opt/de03:ro" in v for v in cfg["volumes"]), m != "A"
                )
                if m == "A":
                    self.assertNotIn(
                        "step_E",
                        (
                            job / "overlay" / deploy.RUNTIME / "event_loop.py"
                        ).read_text(),
                    )
                else:
                    self.assertEqual(
                        info["overlays"], readj(HERE / "contract/overlays.json")[m]
                    )
