# SPDX-License-Identifier: Apache-2.0
"""Verified Autoware vehicular classifier. The setup entry point alone downloads files."""

import hashlib
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPOSITORY = "AutowareFoundation/traffic_light_classifier"
REVISION = "527c4905afd8f1bfcc03253529a105f7fa5a6d36"
MODEL = "traffic_light_classifier_mobilenetv2_batch_1.onnx"
LABELS = "lamp_labels.txt"
CHECKSUMS = {
    MODEL: "455b71b3b20d3a96aa0e49f32714ba50421f668a2f9b9907c30b1346ac8a3703",
    LABELS: "1a5a49eeec5593963eab8d70f48b8a01bfb07e753e9688eb1510ad26e803579d",
}
DIRECTORY = Path(__file__).resolve().parent / "models/autoware" / REVISION
RGB_MEAN = np.array([123.675, 116.28, 103.53], np.float32)
RGB_STD = np.array([58.395, 57.12, 57.375], np.float32)


def matches(path, expected):
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def download(folder=DIRECTORY):
    folder = Path(folder)
    if not folder.resolve().is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Expected an annotation-local model directory")
    folder.mkdir(parents=True, exist_ok=True)
    for filename, digest in CHECKSUMS.items():
        target = folder / filename
        if matches(target, digest):
            continue
        if target.exists() or target.is_symlink():
            raise ValueError(
                f"Unexpected file at {target}. Verify or move it before setup."
            )
        if os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on"):
            raise ValueError(f"Offline mode is enabled and {filename} is missing")
        url = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}/{filename}"
        print("Downloading", filename, flush=True)
        for retry in range(3):
            try:
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    part = Path(tmp) / filename
                    with urllib.request.urlopen(url, timeout=90) as response, part.open(
                        "xb"
                    ) as stream:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                            if stream.tell() > 16 * 1024 * 1024:
                                raise ValueError(f"Unexpected size for {filename}")
                    if not matches(part, digest):
                        raise ValueError(
                            f"Unexpected SHA256 for {filename}. File was not installed."
                        )
                    os.replace(part, target)
                break
            except OSError:
                if retry == 2:
                    raise
                time.sleep(2**retry)


def preprocess(rgb):
    """Autoware preprocess_opt. RGB, bilinear resize, pad bottom and right with black."""
    h, w = rgb.shape[:2]
    if min(h, w) < 1 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a nonempty 8-bit RGB crop")
    scale = np.float32(224 / max(h, w))
    tw, th = (max(1, min(224, int(np.float32(size) * scale))) for size in (w, h))
    plane = np.zeros((224, 224, 3), np.uint8)
    plane[:th, :tw] = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_LINEAR)
    norm = (plane.astype(np.float32) - RGB_MEAN) / RGB_STD
    return np.ascontiguousarray(norm.transpose(2, 0, 1)[None])


class Classifier:
    def __init__(self, folder=DIRECTORY, threads=2):
        for name, digest in CHECKSUMS.items():
            if not matches(folder / name, digest):
                raise ValueError(
                    f"Missing or invalid {name}. Run bash auto_annotation/run setup"
                )
        self.labels = (folder / LABELS).read_text(encoding="utf8").splitlines()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(folder / MODEL), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        (image,) = self.session.get_inputs()
        (result,) = self.session.get_outputs()
        if (
            image.shape != [1, 3, 224, 224]
            or result.shape != [1, len(self.labels)]
            or len(self.labels) != 11
        ):
            raise ValueError("Unexpected Autoware input dimensions or label count")
        self.image = image.name
        self.output = result.name
        self.metadata = dict(
            repo=REPOSITORY,
            revision=REVISION,
            files_sha256=CHECKSUMS,
            provider="CPUExecutionProvider",
            runtime=ort.__version__,
            opencv=cv2.__version__,
            label_order=self.labels,
            preprocessing="RGB, linear resize, black padding at bottom/right, normalized NCHW float32",
            rgb_mean=RGB_MEAN.tolist(),
            rgb_std=RGB_STD.tolist(),
        )

    def __call__(self, rgb):
        # The pinned ONNX graph already includes Softmax.
        probs = self.session.run([self.output], {self.image: preprocess(rgb)})[0][0]
        if (
            not np.isfinite(probs).all()
            or np.min(probs) < 0
            or np.max(probs) > 1
            or abs(probs.sum() - 1) > 1e-4
        ):
            raise ValueError("Invalid classifier probabilities")
        index = int(np.argmax(probs))
        return dict(
            label=self.labels[index],
            score=float(probs[index]),
            probabilities=probs.tolist(),
        )


def main():
    download()
    net = Classifier()
    test = net(np.zeros((64, 26, 3), np.uint8))
    print(
        f"Ready · {REPOSITORY}@{REVISION[:8]} · batch 1 · CPU · {len(test['probabilities'])} labels"
    )
    print("Weights and class order verified. Inference runs offline.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Model setup stopped: {exc}")
