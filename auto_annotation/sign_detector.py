# SPDX-License-Identifier: Apache-2.0
"""Full-frame sign inference in the same raw image coordinates as Step 6A."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = "cvtechniques/JC-Traffic-Sign-Detection"
REV = "2cb01e6788b82d904a1d1e35646e171a1b622fe7"
FILE = "trainv11/weights/best.pt"
SHA = "1d30b72bdedf8965df402db8c7d0e5d706bb3c24b7c143b604bab8e1a095706e"
DIR = Path(__file__).resolve().parent / "models" / "signs" / REV
SHAPE = [544, 960]
NAMES = (
    ["doNotEnter", "noLeftTurn", "noRightTurn", "pedestrianCrossing"]
    + ["speedLimit" + str(i) for i in range(15, 86, 5)]
    + ["stop", "yield"]
)
LABELS = (
    ["do_not_enter", "no_left_turn", "no_right_turn", "pedestrian_crossing"]
    + ["speed_limit_" + str(i) for i in range(15, 86, 5)]
    + ["stop", "yield"]
)
SPEC = dict(
    repo=REPO,
    revision=REV,
    file=FILE,
    checkpoint_sha256=SHA,
    input_hw=SHAPE,
    classes=NAMES,
    output_labels=LABELS,
    exporter="8.4.16",
    opset=17,
)
NMS_IOU = 0.45
SCORE_FLOOR = 0.20


def sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected local file {path}")
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def prepare(rgb):
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("Expected an 8-bit RGB image")
    height, width = SHAPE
    h, w = rgb.shape[:2]
    scale = min(width / w, height / h)
    tw, th = max(round(w * scale), 1), max(round(h * scale), 1)
    x, y = (width - tw) // 2, (height - th) // 2
    image = np.full((height, width, 3), 114, np.uint8)
    image[y : y + th, x : x + tw] = cv2.resize(
        rgb, (tw, th), interpolation=cv2.INTER_LINEAR
    )
    tensor = (
        np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32) / 255
    )
    return tensor, (x, y, tw, th, w, h)


def decode(raw, transform):
    """NMS applies across classes. Coordinates in returned records use original pixels."""
    x, y, tw, th, w, h = transform
    if raw.shape != (1, 4 + len(NAMES), 10710) or not np.isfinite(raw).all():
        raise ValueError(f"Invalid sign detector output {raw.shape}")
    scores = raw[0, 4:, :]
    conf = scores.max(0)
    ids = np.flatnonzero(conf >= SCORE_FLOOR)
    rects, values, records = [], [], []
    for k in ids:
        cx, cy, bw, bh = map(float, raw[0, :4, k])
        left = max(0.0, (cx - bw / 2 - x) * w / tw)
        top = max(0.0, (cy - bh / 2 - y) * h / th)
        right = min(float(w), (cx + bw / 2 - x) * w / tw)
        bottom = min(float(h), (cy + bh / 2 - y) * h / th)
        if right - left < 2 or bottom - top < 2:
            continue
        first, second = np.argsort(-scores[:, k], kind="stable")[:2]
        values.append(float(conf[k]))
        rects.append([left, top, right - left, bottom - top])
        records.append(
            dict(
                label=LABELS[first],
                score=float(conf[k]),
                runner_up=LABELS[second],
                runner_up_score=float(scores[second, k]),
                box=[round(z, 3) for z in (left, top, right, bottom)],
            )
        )
    if not records:
        return []
    keep = cv2.dnn.NMSBoxes(rects, values, 0.0, NMS_IOU)
    return [records[int(k)] for k in np.asarray(keep).ravel()]


def session(path, threads):
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = threads
    cfg.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=cfg, providers=["CPUExecutionProvider"]
    )


class Detector:
    def __init__(self, folder=DIR, threads=2):
        path = folder / "signs.onnx"
        data = folder / "model.json"
        if not data.is_file():
            raise ValueError(
                "Missing sign detector. Run bash auto_annotation/run setup"
            )
        meta = json.loads(data.read_text())
        if any(meta.get(k) != v for k, v in SPEC.items()) or sha(path) != meta.get(
            "onnx_sha256"
        ):
            raise ValueError(
                f"Unexpected sign detector in {folder}. Check this directory before setup."
            )
        self.net = session(path, threads)
        if self.net.get_inputs()[0].shape != [1, 3, *SHAPE] or self.net.get_outputs()[
            0
        ].shape != [1, len(NAMES) + 4, 10710]:
            raise ValueError("Unexpected detector dimensions")
        self.metadata = dict(
            **meta, runtime=ort.__version__, nms_iou=NMS_IOU, score_floor=SCORE_FLOOR
        )

    def __call__(self, rgb):
        data, transform = prepare(rgb)
        return decode(self.net.run(["boxes"], {"images": data})[0], transform)
