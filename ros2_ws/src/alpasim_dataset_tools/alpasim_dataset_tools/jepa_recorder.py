# SPDX-License-Identifier: Apache-2.0
"""Six-camera extension of the batch recorder, used by the headless GT runner."""
import json
import shutil
import time

from . import capture_identity as ci
from . import data_batch_recorder as base
from .jepa_sync import CAMERAS, PROFILE, synchronize


class SixCameraRecorder(base.DatasetBatchRecorder):
    camera_names = tuple(CAMERAS)
    version = PROFILE
    request_filtered_static = False
    calibration_key = "all_six_calibrations"
    images_key = "all_six_cameras_saved_images"

    def __init__(self):
        super().__init__()
        self.ended_at = None
        self.drain_timer = self.create_timer(0.25, self._check_finish)

    def _start_session(self):
        # A fresh sensor publisher is launched for each scene. Its first image
        # arrives after the driver opens the session.
        with self._lifecycle_lock:
            self._calibration_cache.clear()
            self.ended_at = None
            super()._start_session()

    def _stop_session(self):
        # Do not accept a clip just because the RPC session closed.
        self.ended_at = time.monotonic()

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
        elif time.monotonic() - self.ended_at < 1.0:
            return
        if info["recording_uuid"] != sid or info["exit_code"] != 0:
            session.interrupted = True
        self.ended_at = None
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
            rows, summary = synchronize(clip)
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
                shutil.copytree(store, clip / "static_raw")
                report["static_available"] = True
            checks["static_policy"] = (
                report["static_available"] or not ident["require_static"]
            )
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
