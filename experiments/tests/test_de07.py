"""CPU release checks using only tracked sources and temporary directories."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from release import DE07, check_sources
from deploy import stage_sources
from step_E.online_de06.review import _timed_lengths, check_length_progress


class ProgressRelease(unittest.TestCase):
    def test_bundles_and_scoring(self):
        check_sources()
        for group in "BCDE":
            with self.subTest(group=group), TemporaryDirectory() as tmp:
                ext = stage_sources(Path(tmp), group)
                if group == "D":
                    # Keep the runtime's step_E separate from the host readback package.
                    env = dict(os.environ, PYTHONPATH=str(ext), CUDA_VISIBLE_DEVICES="")
                    env.update({key: str(ext) for key in "TWUXOK"})
                    subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            Path(__file__).with_name("de07_runtime.py"),
                            "-v",
                        ],
                        env=env,
                        cwd=ext,
                        check=True,
                    )

    def test_independent_readback(self):
        offset = np.array([1.5, -0.1, 0.0])
        dist = np.array([36.0, 38.0, 39.0, 39.0, 40.0, 60.0])
        xyz = np.zeros((6, 64, 3))
        xyz[:, :, 0] = dist[:, None] * np.arange(1, 65) / 64
        a = dict(
            sdk_xyz=xyz,
            sdk_rot=np.broadcast_to(np.eye(3), (6, 64, 3, 3)),
            advance=dist.copy(),
            progress=np.minimum(dist / 39.0, 1.0),
        )
        f = dict(progress_version=DE07["version"], p_ref=39.0, progress_ok=True)
        check_length_progress(a, f, offset)
        turning = np.tile(np.eye(3), (1, 64, 1, 1))
        turning[0, :, :2, :2] = [[0, -1], [1, 0]]
        np.testing.assert_allclose(
            _timed_lengths(np.zeros((1, 64, 3)), turning, offset),
            [np.hypot(*offset[:2]) * np.sqrt(2)],
        )
        a["advance"][0] += 1
        with self.assertRaisesRegex(ValueError, "original lengths"):
            check_length_progress(a, f, offset)


if __name__ == "__main__":
    unittest.main()
