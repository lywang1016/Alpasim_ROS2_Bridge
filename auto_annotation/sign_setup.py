# SPDX-License-Identifier: Apache-2.0
"""Install the US sign detector once. Only the ONNX graph is needed at inference."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from auto_annotation import sign_detector as det

HERE = Path(__file__).resolve().parent


def download(dst):
    if dst.exists() or dst.is_symlink():
        if det.sha(dst) != det.SHA:
            raise ValueError(
                f"Unrecognized checkpoint at {dst}. Move it aside before setup."
            )
        return
    if os.environ.get("HF_HUB_OFFLINE", "").lower() in {"true", "on", "1", "yes"}:
        raise ValueError(
            "Offline mode enabled and the pinned sign checkpoint is missing"
        )
    url = f"https://huggingface.co/{det.REPO}/resolve/{det.REV}/{det.FILE}"
    print("Downloading the pinned US traffic sign checkpoint", flush=True)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
                path = Path(tmp) / "weights"
                with urlopen(url, timeout=120) as stream, path.open("xb") as f:
                    while block := stream.read(1024 * 1024):
                        f.write(block)
                        if f.tell() > 24 * 1024 * 1024:
                            raise ValueError("Unexpected sign checkpoint size")
                if det.sha(path) != det.SHA:
                    raise ValueError("Unexpected sign checkpoint checksum")
                path.rename(dst)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def export(src, dest):
    print("Creating a temporary CPU environment to export YOLO11s to ONNX", flush=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=src.parent) as td:
        wd = Path(td)
        work = wd / "export"
        work.mkdir()
        spec = wd / "spec.json"
        spec.write_text(json.dumps(det.SPEC))
        graph = work / "signs.onnx"
        env = dict(
            os.environ,
            YOLO_CONFIG_DIR=td,
            YOLO_OFFLINE="True",
            YOLO_AUTOINSTALL="False",
            MPLCONFIGDIR=td,
        )
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        exe = wd / "build/bin/python"

        def call(cmd):
            subprocess.run(cmd, cwd=wd, check=True, env=env)

        call(
            [
                "uv",
                "--no-config",
                "venv",
                "--no-project",
                "--python",
                sys._base_executable,
                wd / "build",
            ]
        )
        call(
            [
                "uv",
                "--no-config",
                "pip",
                "install",
                "--torch-backend",
                "cpu",
                "--python",
                exe,
                "-r",
                HERE / "sign_export_requirements.txt",
            ]
        )
        call([exe, "-I", HERE / "sign_export.py", src, graph, spec])
        net = det.session(graph, 2)
        with np.load(spec.with_suffix(".npz"), allow_pickle=False) as test:
            pred = net.run(["boxes"], {"images": test["image"]})[0]
            diff = np.abs(test["expected"] - pred)
            dx, ds = float(diff[:, :4].max()), float(diff[:, 4:].max())
            if not (dx <= 0.05 and ds <= 1e-4):
                raise ValueError(
                    f"ONNX verification failed. Coordinate error {dx}, score error {ds}"
                )
        meta = dict(
            **det.SPEC,
            onnx_sha256=det.sha(graph),
            test_max_px=dx,
            test_max_score_delta=ds,
        )
        (work / "model.json").write_text(json.dumps(meta, indent=2) + "\n")
        det.Detector(work)
        work.rename(dest)


def main():
    folder = det.DIR
    if folder.resolve() != folder or folder.parent.resolve() != folder.parent:
        raise ValueError("Use a local sign model folder without symlinks")
    folder.parent.mkdir(exist_ok=True, parents=True)
    if not folder.exists():
        src = folder.parent / (det.REV + ".pt")
        download(src)
        export(src, folder)
    net = det.Detector()
    net(np.zeros((128, 256, 3), np.uint8))
    print(f"Ready · YOLO11s · {len(det.NAMES)} classes · CPU · {det.REV[:8]}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Sign setup stopped: {exc}")
