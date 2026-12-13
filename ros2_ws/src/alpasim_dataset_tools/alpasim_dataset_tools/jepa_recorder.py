# SPDX-License-Identifier: Apache-2.0
"""Six-camera extension of the batch recorder, used by the headless GT runner."""
import json
import shutil
import time

from . import capture_identity as ci
from . import data_batch_recorder as base
from . import jepa_map_store as maps
from .jepa_asl import recover
from .jepa_sync import CAMERAS, PROFILE, state_gaps, states, synchronize


class SixCameraRecorder(base.DatasetBatchRecorder):
    camera_names = tuple(CAMERAS)
    version = PROFILE
    request_filtered_static = False
    calibration_key = "all_six_calibrations"
    images_key = "all_six_cameras_saved_images"

    _state_topics = ("/clock", "/alpasim/ego_state", "/alpasim/actors/current")

    def _create_subscriptions(self):
        # Buffer a whole 200-step clip for the small state streams only. Avoid
        # imposing reliable DDS delivery of 6 x 1080p images on the bridge.
        self._state_qos = base.QoSProfile(
            reliability=base.ReliabilityPolicy.RELIABLE,
            durability=base.DurabilityPolicy.VOLATILE,
            history=base.HistoryPolicy.KEEP_LAST,
            depth=256,
        )
        self.sensor_qos.reliability = base.ReliabilityPolicy.BEST_EFFORT
        super()._create_subscriptions()

    def _stream_qos(self, topic):
        if topic in self._state_topics:
            return self._state_qos
        return super()._stream_qos(topic)

    def __init__(self):
        super().__init__()
        self.ended_at = None
        self.drain_timer = self.create_timer(0.25, self._check_finish)

    def _start_session(self):
        # A fresh sensor publisher is launched for each scene. Its first image
        # arrives after the driver opens the session.
        with self._lifecycle_lock:
            self._calibration_cache.clear()
            self._wizard_run = None
            self.ended_at = None
            super()._start_session()

    @classmethod
    def _counts(cls, session):
        return tuple(session.topic_counts.get(t, 0) for t in cls._state_topics)

    def _stop_session(self):
        # Session close may overtake queued state messages on other topics.
        if self._session is not None and self.ended_at is None:
            self.ended_at = time.monotonic()
            self._drain_counts = self._counts(self._session)
            self._last_progress = None

    def _draining(self, session):
        now = time.monotonic()
        counts = self._counts(session)
        if counts != self._drain_counts:
            self._drain_counts = counts
            self._last_progress = now
        since = self.ended_at if self._last_progress is None else self._last_progress
        if now - since >= 1.0:
            return False
        if now - self.ended_at >= 45.0:
            session.interrupted = True
            self.get_logger().warning(
                "Still receiving states after 45s. Rejecting this clip."
            )
            return False
        return True

    def _check_finish(self):
        session = self._session
        if session is None or not session.scene_identity:
            return
        sid = session.scene_identity["recording_uuid"]
        path = ci.control_dir(self.output_root) / "results" / (sid + ".json")
        if not path.is_file():
            return
        info = ci.read_json(path)
        if self.ended_at is None:
            if time.time() - info["wall_time"] < 8:
                return
            session.interrupted = True
        elif self._draining(session):
            return
        if info["recording_uuid"] != sid or info["exit_code"] != 0:
            session.interrupted = True
        self.ended_at = None
        self._wizard_run = info.get("wizard_run") if not session.interrupted else None
        self._last_clip_active = False
        super()._stop_session()

    def _build_validation(self, session):
        report = super()._build_validation(session)
        checks = report["checks"]
        extra = [
            "wizard_and_session_finished",
            "six_way_sync",
            "sufficient_coverage",
            "static_policy",
        ]
        report["required_checks"].extend(extra)
        checks.update(dict.fromkeys(extra, False))
        checks["wizard_and_session_finished"] = not session.interrupted
        ident = session.scene_identity or {}
        clip = session.temporary_directory
        try:
            if ident.get("profile") != PROFILE:
                raise ValueError(
                    "Run the six-camera collection command with a new output root"
                )
            messages = states(clip)
            rows, summary = synchronize(clip, messages)
            common = messages["ego"].keys() & messages["actors"].keys()
            if not session.interrupted and self._wizard_run:
                repair = recover(session, summary, common, self._wizard_run)
                report["camera_recovery"] = repair
                if repair.get("error"):
                    self.get_logger().warning(f"Cannot use ASL: {repair['error']}")
                if repair["recovered"]:
                    rows, summary = synchronize(clip, messages)
                self.get_logger().info(
                    f"Exact ASL images recovered {repair['recovered']}/{repair['requested']}"
                )
            report["state_pairs"] = len(common)
            report["state_gaps"] = state_gaps(summary)
            report["sync"] = summary
            with (clip / "frames.jsonl").open("w", encoding="utf8") as f:
                for row in rows:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
            checks["six_way_sync"] = len(rows) > 0
            checks["sufficient_coverage"] = (
                summary["coverage"] >= ident["min_coverage"]
                and summary["longest_run"] >= ident["min_run"]
                and len(rows) >= ident["min_frames"]
            )
            report["coverage_details"] = {
                k: dict(
                    value=summary[k],
                    minimum=ident[limit],
                    passed=summary[k] >= ident[limit],
                )
                for k, limit in (
                    ("coverage", "min_coverage"),
                    ("matched", "min_frames"),
                    ("longest_run", "min_run"),
                )
            }
            report["static_available"] = False
            if ident["has_static"]:
                store = (
                    ci.control_dir(self.output_root)
                    / "geometry"
                    / ident["recording_uuid"]
                )
                meta = ci.read_json(store / "metadata.json")
                if (
                    meta["scene_id"] != ident["scene_id"]
                    or meta["scene_uuid"] != ident["artifact_uuid"]
                    or meta["frame_id"] != "map"
                    or not (store / "columns.npz").is_file()
                ):
                    raise ValueError(
                        "Static geometry scene, frame or artifact mismatch"
                    )
                shutil.copytree(store, maps.destination(clip, "mesh"))
                report["static_available"] = True
            checks["static_policy"] = (
                report["static_available"] or not ident["require_static"]
            )
            if "bev_split" in ident:
                checks["map_raw_verified"] = False
                report["required_checks"].append("map_raw_verified")
                data = maps.publish(
                    maps.stage_path(self.output_root, ident),
                    clip,
                    ident,
                    ident["bev_split"],
                )
                report["map_raw"] = {
                    "format": data["format"],
                    "split": data["split"],
                    "map_status": data["map_status"],
                    "bytes": data["bytes"],
                }
                checks["map_raw_verified"] = True
            ci.atomic_json(
                clip / "capture.json",
                dict(
                    profile=PROFILE,
                    cameras=CAMERAS,
                    static_available=report["static_available"],
                    parameters=ident["parameters"],
                ),
            )
        except (OSError, KeyError, ValueError, TypeError, OverflowError) as exc:
            if checks.get("map_raw_verified") is False:
                report["map_error"] = str(exc)
            else:
                report["sync_error"] = str(exc)
                checks["six_way_sync"] = False
            self.get_logger().error(f"Clip rejected: {exc}")
        report["valid"] = all(checks[k] for k in report["required_checks"])
        self.get_logger().info(
            f"Six-camera match: {report.get('sync', {}).get('matched', 0)} frames"
        )
        return report


if __name__ == "__main__":
    if base.cv2 is not None:
        base.cv2.setNumThreads(1)
    base.main(recorder_class=SixCameraRecorder)
