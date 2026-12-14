# SPDX-License-Identifier: Apache-2.0
"""One-time, offline export of one hash-pinned YOLO11s checkpoint on CPU."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn
from ultralytics.nn.modules.block import (
    C2PSA,
    DFL,
    SPPF,
    Attention,
    Bottleneck,
    C3k,
    C3k2,
    PSABlock,
)
from ultralytics.nn.modules.conv import Concat, Conv, DWConv
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel


def main(src, dest, metadata):
    blob = Path(src).read_bytes()
    spec = json.loads(Path(metadata).read_text())
    if hashlib.sha256(blob).hexdigest() != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    types = [
        DetectionModel,
        nn.Sequential,
        Conv,
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.SiLU,
        C3k2,
        nn.ModuleList,
        Bottleneck,
        C3k,
        SPPF,
        nn.Identity,
        nn.MaxPool2d,
        C2PSA,
        PSABlock,
        Attention,
        nn.Upsample,
        Concat,
        Detect,
        DWConv,
        DFL,
    ]
    torch.set_num_threads(2)
    with torch.serialization.safe_globals(types):
        ckpt = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    model = ckpt["model"].float().eval()
    names = [model.names[i] for i in range(len(model.names))]
    if names != spec["classes"] or ckpt["version"] != "8.4.16":
        raise ValueError(f"Unexpected detector labels/version: {names}")
    height, width = spec["input_hw"]
    x = torch.rand((1, 3, height, width), generator=torch.Generator().manual_seed(3))
    head = model.model[-1]
    with torch.no_grad():
        ref = model(x)[0]
        head.export, head.format, head.dynamic = True, "onnx", False
        if not torch.allclose(model(x), ref, atol=0.0002, rtol=0.0001):
            raise ValueError("Export mode changed detector output")
        torch.onnx.export(
            model,
            x,
            dest,
            opset_version=17,
            dynamo=False,
            input_names=["images"],
            output_names=["boxes"],
            verbose=False,
        )
    onnx.checker.check_model(dest)
    np.savez(Path(metadata).with_suffix(".npz"), image=x.numpy(), expected=ref.numpy())


if __name__ == "__main__":
    main(*sys.argv[1:])
