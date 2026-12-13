# SPDX-License-Identifier: Apache-2.0
"""Recover missing camera frames exclusively from the current Wizard rollout."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def extract(run, folder):
    """Run in AlpaSim's Python. Never import rclpy into this interpreter."""
    sys.path[:0] = [str(ROOT / "src/grpc"), str(ROOT / "ros2_ws/scripts")]
    from ros_step_report import entries

    request = json.loads((folder / "request.json").read_text())
    files = list(run.rglob("rollout.asl"))
    if len(files) != 1:
        raise ValueError(f"Expected a single ASL for {run.name}, found {len(files)}")
    path = files[0]
    if not path.resolve().is_relative_to(run.resolve()):
        raise ValueError("ASL outside the current Wizard directory")
    needed = {
        (logical, int(stamp))
        for logical, stamps in request["gaps"].items()
        for stamp in stamps
    }
    found = set()
    metadata = None
    for entry in entries(path):
        tag = entry.WhichOneof("log_entry")
        if tag == "rollout_metadata":
            if metadata is not None:
                raise ValueError("Duplicate rollout metadata")
            metadata = entry.rollout_metadata.session_metadata
        elif tag == "driver_camera_image":
            record = entry.driver_camera_image
            image = record.camera_image
            key = (image.logical_id, int(image.frame_end_us) * 1000)
            if key not in needed:
                continue
            if not record.session_uuid or record.session_uuid != path.parent.name:
                raise ValueError("ASL image session does not match its rollout")
            if key in found or not image.image_bytes:
                raise ValueError(f"Duplicate or empty ASL image {key}")
            if not re.fullmatch(r"camera_[a-z0-9_]+", key[0]):
                raise ValueError("Unexpected camera name")
            (folder / f"{key[0]}-{key[1]}.img").write_bytes(image.image_bytes)
            found.add(key)
    if (
        metadata is None
        or not metadata.session_uuid
        or metadata.session_uuid != path.parent.name
        or metadata.scene_id != request["scene_id"]
        or metadata.nre_uuid != request["artifact_uuid"]
        or metadata.control_timestep_us != 100000
    ):
        raise ValueError("ASL session, scene, artifact or time step mismatch")
    return metadata.session_uuid


def recover(session, summary, common, run_name):
    """The recording is closed. Stage and validate all edits before publishing rows."""
    from PIL import Image

    from .data_batch_recorder import ImageTask
    from .jepa_sync import CAMERAS, lines

    gaps = {
        logical: sorted(common.intersection(summary["missing_ns"][cam]))
        for cam, logical in CAMERAS.items()
    }
    count = sum(map(len, gaps.values()))
    result = dict(
        requested=count,
        recovered=0,
        by_camera={},
        before={k: summary[k] for k in ("matched", "coverage", "longest_run")},
    )
    if not count or not run_name:
        return result
    if not re.fullmatch(r"gt-ros-[a-z0-9_]{8}", run_name):
        raise ValueError("Expected a run from this checkout")
    run = ROOT / "runs" / run_name
    if run.resolve() != run or not run.is_dir():
        raise ValueError("Wizard run unavailable")
    ident = session.scene_identity
    with tempfile.TemporaryDirectory(
        prefix="asl-gaps-", dir=session.temporary_directory
    ) as temp:
        folder = Path(temp)
        request = dict(
            scene_id=ident["scene_id"], artifact_uuid=ident["artifact_uuid"], gaps=gaps
        )
        (folder / "request.json").write_text(json.dumps(request))
        try:
            completed = subprocess.run(
                [
                    str(ROOT / ".local/alpasim-venv/bin/python"),
                    "-Es",
                    str(Path(__file__).resolve()),
                    str(run),
                    str(folder),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return dict(result, error=str(exc))
        if completed.returncode:
            return dict(
                result, error=completed.stderr.strip()[-500:] or "ASL extraction failed"
            )
        result["session_uuid"] = completed.stdout.strip().splitlines()[-1]
        writes = []
        for cam, logical in CAMERAS.items():
            writer = session.camera_writers[cam]
            root = writer.output_directory
            index = root / "timestamps.jsonl"
            rows = list(lines(index))
            if not rows or not gaps[logical]:
                continue
            nxt = max(int(row["frame_index"]) for row in rows) + 1
            before = len(rows)
            for stamp in gaps[logical]:
                path = folder / f"{logical}-{stamp}.img"
                if not path.is_file():
                    continue
                with Image.open(path) as im:
                    if list(im.size) != summary["image_size_wh"][cam]:
                        raise ValueError(f"ASL dimension mismatch {cam} at {stamp}")
                    task = ImageTask(
                        frame_index=nxt,
                        stamp_ns=stamp,
                        frame_id=logical + "_optical",
                        width=im.width,
                        height=im.height,
                        encoding="rgb8",
                        step=im.width * 3,
                        data=im.convert("RGB").tobytes(),
                    )
                encoded = writer._jpeg(task)
                name = f"{nxt:06d}.jpg"
                if (root / name).exists():
                    raise ValueError(f"Would overwrite existing image {cam}/{name}")
                staged = folder / f"{cam}-{name}"
                staged.write_bytes(encoded)
                writes.append((staged, root / name))
                rows.append(
                    dict(
                        frame_index=nxt,
                        stamp_ns=stamp,
                        frame_id=task.frame_id,
                        width=task.width,
                        height=task.height,
                        encoding=task.encoding,
                        step=task.step,
                        image_path=name,
                        jpeg_bytes=len(encoded),
                        source="rollout.asl",
                    )
                )
                nxt += 1
            if len(rows) > before:
                added = len(rows) - before
                staged = folder / (cam + ".jsonl")
                staged.write_text(
                    "".join(
                        json.dumps(r, separators=(",", ":")) + "\n"
                        for r in sorted(rows, key=lambda r: r["stamp_ns"])
                    ),
                    encoding="utf8",
                )
                writes.append((staged, index))
                result["by_camera"][cam] = added
                result["recovered"] += added
        for staged, target in writes:
            staged.replace(target)
    return result


if __name__ == "__main__":
    print(extract(Path(sys.argv[1]), Path(sys.argv[2])))
