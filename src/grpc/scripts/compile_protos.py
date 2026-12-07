#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 NVIDIA Corporation

"""Compile proto files to Python modules."""
import os
from contextlib import chdir
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from typing import Optional, Union

from grpc_tools import command

PathLike = Union[str, os.PathLike[str]]


def _default_root() -> Path:
    return Path(__file__).resolve().parents[1]


def clean_proto_files(root: Optional[PathLike] = None) -> None:
    """Remove only generated protobuf bindings on explicit request."""
    root_path = Path(root).resolve() if root is not None else _default_root()
    proto_dir = root_path / "alpasim_grpc" / "v0"
    if not proto_dir.resolve().is_relative_to(root_path):
        raise ValueError(f"Proto directory is outside {root_path}")
    for file_path in proto_dir.rglob("*"):
        if file_path.is_file() and file_path.name.endswith(("_pb2.py", "_pb2_grpc.py", "_pb2.pyi", "_pb2_grpc.pyi")):
            if not file_path.parent.resolve().is_relative_to(root_path):
                raise ValueError(f"Generated path is outside {root_path}: {file_path}")
            file_path.unlink()


def compile_protos(root: Optional[PathLike] = None) -> None:
    """Generate bindings from this source tree and replace them after generation."""
    root_path = Path(root).resolve() if root is not None else _default_root()
    protos = sorted((root_path / "alpasim_grpc").rglob("*.proto"))
    if not protos:
        raise FileNotFoundError(f"No local .proto files under {root_path}")
    with TemporaryDirectory(prefix=".proto-build-", dir=root_path) as temp:
        stage = Path(temp)
        for proto in protos:
            if not proto.resolve().is_relative_to(root_path):
                raise ValueError(f"Proto source is outside {root_path}: {proto}")
            target = stage / proto.relative_to(root_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(proto, target)
        with chdir(stage):
            command.build_package_protos(".", strict_mode=True)
        outputs = sorted(path for path in stage.rglob("*") if path.name.endswith(
            ("_pb2.py", "_pb2_grpc.py", "_pb2.pyi", "_pb2_grpc.pyi")))
        for proto in protos:
            if not (stage / proto.relative_to(root_path)).with_name(f"{proto.stem}_pb2.py").is_file():
                raise RuntimeError(f"Missing generated Python bindings for {proto}")
        destinations = [root_path / path.relative_to(stage) for path in outputs]
        if any(not path.parent.resolve().is_relative_to(root_path) for path in destinations):
            raise ValueError(f"Generated proto destination is outside {root_path}")
        for source, target in zip(outputs, destinations, strict=True):
            source.replace(target)
    print(f"Compiled {len(protos)} local proto files under {root_path}")
