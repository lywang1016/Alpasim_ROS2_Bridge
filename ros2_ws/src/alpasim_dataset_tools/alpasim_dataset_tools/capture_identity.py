"""Scene identity shared by the serial GT batch runner and ROS recorder.

Pure standard library. Source identity is selected by the runner, checked
against the map response, and stored inside every completed clip. No path is
read from environment variables.
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
from pathlib import Path
import re
import time
import uuid

FORMAT = "alpasim_scene_identity_v1"
INDEX_FIELDS = (
    "clip_id",
    "scene_id",
    "artifact_uuid",
    "release",
    "source_name",
    "source_suite_id",
    "catalog_name",
    "recording_uuid",
    "hf_repo_id",
    "hf_revision",
    "usdz_filename",
    "first_sim_time_ns",
    "last_sim_time_ns",
)
SOURCE_FIELDS = (
    "scene_id",
    "artifact_uuid",
    "release",
    "source_name",
    "source_suite_id",
    "scene_index",
    "candidate_rank",
    "recording_uuid",
    "catalog_name",
    "hf_repo_id",
    "hf_revision",
    "usdz_filename",
)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path: Path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def canonical_uuid(value):
    return str(uuid.UUID(str(value)))


def scene_uuid(scene_id):
    if not isinstance(scene_id, str) or not scene_id.startswith("clipgt-"):
        raise ValueError("Expected a full clipgt-<UUID> scene_id")
    result = canonical_uuid(scene_id[7:])
    if scene_id != "clipgt-" + result:
        raise ValueError("scene_id must use the canonical lowercase UUID spelling")
    return result


def validate_identity(value):
    if not isinstance(value, dict) or value.get("identity_format") != FORMAT:
        raise ValueError("Missing or unsupported scene identity format")
    scene_uuid(value.get("scene_id"))
    for key in ("artifact_uuid", "recording_uuid"):
        if canonical_uuid(value.get(key)) != value.get(key):
            raise ValueError(f"{key} must be a canonical UUID")
    for key in ("release", "source_name", "source_suite_id"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f"Missing {key} in scene identity")
    return dict(value)


def source_fields(identity):
    if identity is None:
        return {}
    return {key: identity.get(key) for key in SOURCE_FIELDS}


def control_dir(output_root):
    return Path(output_root) / "capture_control"


def active_path(output_root):
    return control_dir(output_root) / "active_scene.json"


def receipt_path(output_root, recording_uuid):
    return (
        control_dir(output_root)
        / "receipts"
        / (canonical_uuid(recording_uuid) + ".json")
    )


class ExclusiveLease:
    """OS-owned lock; a process exit releases it even if the lock file remains."""

    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def acquire(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+")
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            stream.close()
            raise RuntimeError(f"Another process already owns {self.path}") from None
        self.stream = stream
        return self

    def close(self):
        if self.stream is not None:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *args):
        self.close()


def batch_is_running(output_root):
    lease = ExclusiveLease(control_dir(output_root) / "batch.lock")
    try:
        lease.acquire()
    except RuntimeError:
        return True
    lease.close()
    return False


def read_active_identity(output_root, recorder_instance):
    identity = validate_identity(read_json(active_path(output_root)))
    if identity.get("state") != "armed":
        raise ValueError("No armed scene; start the explicit-path GT batch runner")
    if identity.get("recorder_instance") != recorder_instance:
        raise ValueError(
            "Scene context targets another recorder instance; restart the batch runner"
        )
    if not batch_is_running(output_root):
        raise ValueError(
            "Scene context is stale: no batch process owns this output root"
        )
    return identity


def recorder_ready(output_root, max_age_s=10.0):
    value = read_json(control_dir(output_root) / "recorder_ready.json")
    if value.get("identity_format") != FORMAT:
        raise ValueError("Recorder does not support verified scene identities")
    if Path(value.get("output_root", "")).resolve() != Path(output_root).resolve():
        raise ValueError("Recorder and batch output_root differ")
    if value.get("status") != "ready":
        raise ValueError("Recorder is not idle and ready")
    age = time.time() - float(value.get("heartbeat_unix", 0))
    if age < -1 or age > max_age_s:
        raise ValueError(
            "Recorder heartbeat is stale; start data_batch_recorder with this output_root"
        )
    canonical_uuid(value.get("recorder_instance"))
    return value


def make_context(row, preflight, recorder_instance):
    expected = row["scene_id"].strip()
    artifact = canonical_uuid(row["uuid"])
    if preflight.get("uuid") != artifact or preflight.get("scene_id") != expected:
        raise ValueError(
            "Downloaded catalog row does not match the requested scene/artifact"
        )
    identity = {
        "identity_format": FORMAT,
        "state": "armed",
        "scene_id": expected,
        "artifact_uuid": artifact,
        "recording_uuid": str(uuid.uuid4()),
        "recorder_instance": recorder_instance,
        "release": row["release"].strip(),
        "source_name": row["source_name"].strip(),
        "source_suite_id": row["source_suite_id"].strip(),
        "scene_index": int(row["scene_index"]),
        "candidate_rank": int(row["candidate_rank"]),
        "catalog_name": Path(row["scenes_csv"]).name,
        "hf_repo_id": preflight.get("repo_id"),
        "hf_revision": preflight.get("revision"),
        "usdz_filename": preflight.get("filename"),
        "created_wall_time_unix": time.time(),
    }
    return validate_identity(identity)


def write_receipt(output_root, identity, status, **details):
    value = {
        "identity_format": FORMAT,
        "recording_uuid": identity["recording_uuid"],
        "scene_id": identity["scene_id"],
        "artifact_uuid": identity["artifact_uuid"],
        "status": status,
        "completed_wall_time_unix": time.time(),
        **details,
    }
    atomic_json(receipt_path(output_root, identity["recording_uuid"]), value)
    return value


def scan_complete_clips(
    output_root, *, clip_prefix="test_clip_", require_identity=True
):
    root = Path(output_root)
    pattern = re.compile(re.escape(clip_prefix) + r"\d+")
    results, seen, artifact_scenes = [], {}, {}
    if not root.is_dir():
        return results
    for clip in sorted(root.iterdir()):
        if not clip.is_dir() or not pattern.fullmatch(clip.name):
            continue
        path = clip / "scene_identity.json"
        if not path.is_file():
            if require_identity:
                raise ValueError(
                    f"{clip} has no scene_identity.json. Use an empty/new output_root for the new collection; old clips are not relabeled automatically."
                )
            continue
        identity = validate_identity(read_json(path))
        validation = read_json(clip / "validation.json")
        metadata = read_json(clip / "metadata.json")
        if (
            identity.get("state") != "complete"
            or identity.get("scene_verified") is not True
            or validation.get("valid") is not True
        ):
            raise ValueError(f"Final clip has incomplete/unverified identity: {clip}")
        if validation.get("map_scene_id") != identity["scene_id"]:
            raise ValueError(f"Map/source scene mismatch in {clip}")
        if (
            metadata.get("scene_id") != identity["scene_id"]
            or metadata.get("artifact_uuid") != identity["artifact_uuid"]
        ):
            raise ValueError(f"Metadata/source identity mismatch in {clip}")
        scene = identity["scene_id"]
        if scene in seen:
            raise ValueError(
                f"Duplicate logical scene {scene}: {seen[scene]} and {clip.name}"
            )
        previous_scene = artifact_scenes.setdefault(identity["artifact_uuid"], scene)
        if previous_scene != scene:
            raise ValueError(
                f"Artifact UUID is assigned to multiple logical scenes: {identity['artifact_uuid']}"
            )
        seen[scene] = clip.name
        results.append(
            {
                "clip_id": clip.name,
                **{
                    key: identity[key]
                    for key in INDEX_FIELDS
                    if key in identity and key != "clip_id"
                },
                "first_sim_time_ns": validation.get("first_sim_time_ns"),
                "last_sim_time_ns": validation.get("last_sim_time_ns"),
            }
        )
    return results


def write_scene_index(output_root, rows):
    seen = set()
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=INDEX_FIELDS)
    writer.writeheader()
    for row in sorted(rows, key=lambda item: item["clip_id"]):
        if row["scene_id"] in seen:
            raise ValueError(f"Duplicate logical scene {row['scene_id']}")
        seen.add(row["scene_id"])
        writer.writerow({key: row.get(key, "") for key in INDEX_FIELDS})
    path = Path(output_root) / "scene_index.csv"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(buffer.getvalue(), encoding="utf-8")
    temporary.replace(path)
    return path
