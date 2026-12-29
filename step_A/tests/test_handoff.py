"""Small offline contracts. No external services or downloaded assets."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import assets
import environment
import experiment as exp
import native_run
import serial
from a_pilot.common import digest, savej, readj, table
from a_pilot.telemetry import expected_images
from tools import check_storage


class ArchiveFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = list(exp.inventory()[2].values())
        cls.task = exp.plan("P1")["tasks"][0]

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

    def job(self, task=None, flags=("offroad",), progress=1.0):
        t = task or self.task
        job = serial.begin(self.root, t, "software", "plan")
        scene = t["scene"]["scene_id"]
        key = scene + "@t0=AUTO"
        run = job.name
        asl = Path("native/rollouts") / key / "rollout/rollout.asl"
        for path in [
            asl,
            asl.with_name("metrics.parquet"),
            "native/eval-config.yaml",
            "setup/containers.json",
            "trace/evidence.json",
            "trace/model-loaded.json",
            "trace/sdk_0.npz",
            "report/aligned.npz",
            "qc/visibility.npz",
            "tables/resources.csv",
            "tables/runs.csv",
        ]:
            f = job / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(run.encode())
        asset = self.root / (t["scene"]["uuid"] + ".usdz")
        asset.write_bytes(b"fixture")
        savej(
            job / "setup/verified.json",
            {
                "cache": str(asset),
                "asset_sha256": digest(asset),
                "clip": scene,
                "expected": 1,
                "common": t["identity"]["protocol"],
                "replicate_id": t["identity"]["replicate_id"],
            },
        )
        savej(
            job / "launch.json",
            {"exit_code": 0, "expected_driven_steps": 1, "asset": {"sha256": digest(asset)}},
        )
        fields = {
            "collision_at_fault": float("collision_at_fault" in flags),
            "offroad": float("offroad" in flags),
            "left_corridor_laterally": float("left_corridor_laterally" in flags),
            "gt_dist_traveled_m": 10.0,
            "progress_clipped_rel": progress,
            "progress_rel": 1.0,
            "progress_score": min(1.0, progress / 0.8),
            "dist_to_gt_trajectory": 0.0,
            "lateral_dist_to_gt_trajectory": 0.0,
        }
        outcome = {
            "status": "fail" if flags else "pass",
            "passed": not flags,
            "failure_reason": flags[0] if flags else None,
            "score": 0.0 if flags else fields["progress_score"],
            "score_metrics": fields,
        }
        ids = {
            "rollout_id": "rollout",
            "scene_key": key,
            "run_uuid": hashlib.sha256(run.encode()).hexdigest(),
        }
        totals = {
            "dist_traveled_m": 100.0,
            "offroad_or_collision_at_fault": int(
                "offroad" in flags or "collision_at_fault" in flags
            ),
        }
        table(
            job / "report/windows.csv",
            [
                {"t_s": 0.0, "in_score": True, "dist_traveled_m": 0.0, "fault_or_off": 0},
                {
                    "t_s": 0.1,
                    "in_score": True,
                    "dist_traveled_m": 100.0,
                    "fault_or_off": totals["offroad_or_collision_at_fault"],
                },
            ],
        )
        native = {
            "schema_version": 1,
            "scene_score_enabled": True,
            "n_failed_rollouts": 0,
            "rollouts": [dict(**ids, **outcome, metrics=dict(**ids, **fields, **totals))],
        }
        for folder in ("native/aggregate", "aggregation"):
            (job / folder).mkdir(parents=True)
            savej(job / folder / "results-summary.json", native)
        savej(job / "report/official-original.json", native)
        savej(
            job / "report/sources.json",
            {
                "asl": {"sha256": digest(job / asl)},
                "parquet": {"sha256": digest(job / asl.with_name("metrics.parquet"))},
                "summary": {"sha256": digest(job / "native/aggregate/results-summary.json")},
                "run_file/eval-config.yaml": {"sha256": digest(job / "native/eval-config.yaml")},
                "trace_sha256": {p.name: digest(p) for p in (job / "trace").iterdir()},
            },
        )
        savej(
            job / "report/summary.json",
            {
                "score": {
                    "official_U": outcome["score"],
                    "recomputed_U": outcome["score"],
                    "checks": {"score_exact": True},
                    "score_frames": 2,
                    "official_end_s": 0.1,
                }
            },
        )
        savej(
            job / "qc/gate.json",
            {
                "passed": True,
                "failed": [],
                "report": "report",
                "review_sha256": digest(job / "report/summary.json"),
            },
        )
        status = outcome.pop("status")
        savej(
            job / "evaluation.json",
            dict(
                native_status=status,
                **outcome,
                **totals,
                n_failed_rollouts=0,
                recomputed_U=outcome["score"],
                score_frames=2,
                score_end_s=0.1,
                max_error=0.0,
                decisions=1,
                rng=1,
                selected=1,
                calibration_count=6,
                scene_id=scene,
                candidates=6,
                links=22,
                gate_sha256=digest(job / "qc/gate.json"),
                run_uuid=run,
                aggregate_run_uuid=ids["run_uuid"],
                rollout_id="rollout",
                asl_sha256=digest(job / asl),
            ),
        )
        return job


class HandoffTests(ArchiveFixture):
    def fixture(self, row):
        p = self.root / (row["uuid"] + ".usdz")
        with zipfile.ZipFile(p, "x") as z:
            z.writestr("scene.usda", "test layer")
            z.writestr("rig_trajectories.json", "[]")
            z.writestr("sequence_tracks.json", "{}")
            z.writestr(
                "metadata.yaml",
                json.dumps(
                    dict(scene_id=row["scene_id"], uuid=row["uuid"], version_string=row["nre_version"])
                ),
            )
        return p, dict(
            commit=exp.LOCK["scene_commits"][row["revision"]],
            path=row["hf_path"],
            uuid=row["uuid"],
            bytes=p.stat().st_size,
            sha256=digest(p),
        )

    def test_release_identity_and_cache_hit(self):
        for row in self.samples:
            p, proof = self.fixture(row)
            assets.validate(p, row, proof)
            with (
                patch("assets.catalog"),
                patch("assets.download", side_effect=AssertionError),
                patch("assets.remote_proof", return_value=proof) as remote,
            ):
                for fetch in [True, False]:
                    r = assets.acquire(None, self.root, row, fetch, lambda: None)
                    self.assertEqual(r["origin"], "HIT")
                remote.assert_called_once()
            with self.assertRaises(ValueError):
                assets.validate(p, row, dict(proof, commit="floating"))
            with self.assertRaises(ValueError):
                assets.validate(p, row, dict(proof, sha256="a" * 64))
            with self.assertRaises(ValueError):
                assets.validate(p, row, dict(proof, bytes=1))
            with self.assertRaises(ValueError):
                assets.validate(p, dict(row, nre_version="other"), proof)

    def test_corrupt_crc_despite_matching_digest(self):
        row = self.samples[1]
        p, proof = self.fixture(row)
        p.write_bytes(p.read_bytes().replace(b"test layer", b"lost layer"))
        with self.assertRaisesRegex(ValueError, "CRC"):
            assets.validate(p, row, dict(proof, sha256=digest(p)))

    def test_interrupted_download_never_published(self):
        row = self.samples[1]

        def broken(p, proof):
            p.write_bytes(b"partial")
            raise OSError("offline")

        with (
            patch("assets.catalog"),
            patch("assets.remote_proof", return_value={}),
            patch("assets.download", broken),
        ):
            with self.assertRaises(OSError):
                assets.acquire(None, self.root, row, True, lambda: None)
        self.assertFalse((self.root / (row["uuid"] + ".usdz")).exists())
        self.assertEqual(len(list(self.root.glob(".partial-*/*.usdz"))), 1)

    def test_full_plan_and_overlap(self):
        tasks = exp.plan("P6")["tasks"]
        self.assertEqual(
            [sum(t["phase"] == p for t in tasks) for p in exp.PHASES], [441, 702, 875, 875, 268, 268]
        )
        self.assertEqual(len({t["key"] for t in tasks}), 3429)
        self.assertEqual([t["key"] for t in exp.plan("P1")["tasks"]], [t["key"] for t in tasks[:441]])
        with self.assertRaises(ValueError):
            exp.smoke(self.task["scene"]["scene_id"])

    def test_cannot_resign_modified_plan(self):
        plan = exp.plan("P1")
        plan["tasks"][0]["rollouts"] = 3
        plan["sha256"] = exp.pin({k: v for k, v in plan.items() if k != "sha256"})
        path = self.root / "plan.json"
        savej(path, plan)
        with self.assertRaises(ValueError):
            exp.frozen(path, "P1")

    def test_generator_one_rollout_explicit_paths(self):
        args = native_run.wizard_args(self.root)
        self.assertIn("wizard.run_method=NONE", args)
        self.assertIn("runtime.simulation_config.n_rollouts=1", args)
        self.assertIn("driver.model.checkpoint_path=" + exp.CONTAINER_MODEL, args)
        self.assertTrue(all("runs/" not in a and "refs/main" not in a for a in args))

    def test_device_identity_cannot_change_policy(self):
        home = exp.COMMON["model"]
        self.assertEqual(exp.model_protocol(home), exp.model_protocol(dict(home, gpu="another device")))
        self.assertNotEqual(
            exp.model_protocol(home), exp.model_protocol(dict(home, model_dtype="float16"))
        )
        for free, busy in [(20999, ""), (50000, "1234"), (21000, "")]:
            with patch(
                "environment.output", side_effect=[f"GPU-cli,name,driver,99999,{free},10.0", busy]
            ) as call:
                if free < 21000 or busy:
                    with self.assertRaises(ValueError):
                        environment.device("7")
                else:
                    self.assertEqual(environment.device("7")["uuid"], "GPU-cli")
                self.assertIn("--id=7", call.call_args_list[0].args)
                self.assertIn("--id=GPU-cli", call.call_args_list[1].args)

    def test_no_future_exposure(self):
        ends = {k: list(range(0, 3000000, 100000)) for k in native_run.CAMERAS}
        links = expected_images(2000000, ends)
        self.assertEqual(len(links), 22)
        self.assertLessEqual(max(t for _, t in links), 2000000)
        ends["camera_front_wide_120fov"] = [2000001]
        with self.assertRaises(ValueError):
            expected_images(2000000, ends)

    def test_wrong_mount_never_writes(self):
        with patch.object(check_storage, "probe", side_effect=AssertionError):
            for p in [Path("/"), self.root]:
                with self.assertRaises(ValueError):
                    check_storage.inspect(dict(mount=p), True)
            if Path("/dev/shm").is_mount():
                with self.assertRaisesRegex(ValueError, "source"):
                    check_storage.inspect(dict(mount="/dev/shm", source="wrong"), True)

    def test_quota_enforced(self):
        cfg = dict(quota="user", source="/dev/disk")
        with patch(
            "tools.check_storage.subprocess.check_output", return_value=" /dev/disk 100 200 300 0 0 0"
        ):
            self.assertEqual(check_storage.quota(cfg, 10**9), 102400)
        with self.assertRaises(ValueError):
            check_storage.quota(dict(quota=""), 99999)

    def test_storage_probe_reopens_and_compares(self):
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            check_storage.probe(fd)
            self.assertFalse(list(self.root.iterdir()))
        finally:
            os.close(fd)

    def test_no_zero_event_dropping_or_partial_headline(self):
        rows = {
            ("a", rep): dict(
                dist_traveled_m=1000, score=rep / 4, offroad_or_collision_at_fault=int(rep != 1)
            )
            for rep in (1, 2, 3)
        }
        report = serial.aggregate(rows, ["a", "b"], ["a"])
        self.assertIsNone(report["PAI441"]["U"])
        self.assertIsNone(report["Edge875"]["mean"])
        self.assertEqual(len(report["Edge875"]["complete_rounds"]), 3)
        self.assertIsNone(report["Edge875"]["complete_rounds"][0]["km_per_incident"])
        self.assertEqual(serial.aggregate(rows, ["a"], ["a"])["PAI441"]["U"], 0.5)

    def test_complete_retry_resume_retains_driving_failure(self):
        first = serial.begin(self.root, self.task, "software", "plan")
        savej(first / "failure.json", dict(stage="asset"))
        self.assertFalse(serial.scan(self.root, [self.task])[0])
        job = self.job()
        self.assertEqual(readj(job / "attempt.json")["replaces"], first.name)
        serial.publish(job, self.task, lambda: None)
        done, issues = serial.scan(self.root, [self.task])
        self.assertEqual(done[self.task["key"]]["score"], 0)
        self.assertEqual(done[self.task["key"]]["native_status"], "fail")
        self.assertIs(done[self.task["key"]]["passed"], False)
        self.assertEqual(len(issues), 1)
        self.assertTrue((first / "failure.json").is_file())
        with self.assertRaises(ValueError):
            serial.begin(self.root, self.task, "software", "plan")
        with self.assertRaises(ValueError):
            serial.scan(self.root, [self.task], "other software")
        with self.assertRaises(ValueError):
            serial.scan(self.root, [self.task, self.task])
        shutil.copytree(job, job.parent / "attempt-z")
        with self.assertRaisesRegex(ValueError, "Duplicate accepted"):
            serial.scan(self.root, [self.task])

    def test_detached_during_publish(self):
        job = self.job()
        with self.assertRaises(OSError):
            serial.publish(
                job, self.task, unittest.mock.Mock(side_effect=[None, None, OSError("detached")])
            )
        self.assertFalse((job / "complete.json").exists())
        self.assertFalse(serial.scan(self.root, [self.task])[0])

    def test_tampering_blocks_resume(self):
        job = self.job()
        serial.publish(job, self.task, lambda: None)
        (job / "trace/sdk_0.npz").write_bytes(b"mutated")
        with self.assertRaisesRegex(ValueError, "Stored file"):
            serial.scan(self.root, [self.task])

    def test_missing_native_dependency(self):
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            environment.native_python(dict(native=self.root))

    def test_exclusive_lock(self):
        with serial.exclusive(self.root):
            with self.assertRaises(BlockingIOError):
                with serial.exclusive(self.root):
                    self.fail("overlapping launch")

    def test_phase_blocked_without_both_acceptances(self):
        health = {"mount+quota": {"mount_id": "m"}, "software": "pinned"}
        data = dict(storage=dict(archive=self.root))
        with patch("serial.inspect"), patch("serial.attempt", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "Both development"):
                serial.dispatch(data, health, "run", [self.task], "P1", "plan", False)
            with self.assertRaisesRegex(ValueError, "Accept 26.01"):
                serial.dispatch(
                    data, health, "smoke", [exp.smoke(self.samples[1]["scene_id"])], "smoke", "a", False
                )

    def test_resume_skips_accepted_and_pauses(self):
        job = self.job()
        serial.publish(job, self.task, lambda: None)
        tasks = exp.plan("P1")["tasks"][:3]
        health = {"mount+quota": {"mount_id": "m"}, "software": "software"}
        data = dict(storage=dict(archive=self.root))

        def scan(root, rows, software):
            if rows[0]["phase"] == "smoke":
                return {"one": 1, "two": 2}, []
            return actual(root, rows, software)

        def pause_after_one(*args):
            (self.root / ".pause-A").touch()

        actual = serial.scan
        with (
            patch("serial.inspect"),
            patch("serial.scan", scan),
            patch("serial.attempt", side_effect=pause_after_one) as attempt,
        ):
            serial.dispatch(data, health, "resume", tasks, "P1", "plan", False)
            self.assertEqual(attempt.call_count, 1)
            self.assertEqual(attempt.call_args.args[2], tasks[1])

    def test_readback_fails_if_size_changes_before_acceptance(self):
        job = self.job()
        calls = []

        def interrupted():
            calls.append(1)
            if len(calls) == 2:
                (job / "trace/sdk_0.npz").write_bytes(b"x")

        with self.assertRaisesRegex(ValueError, "Stored file"):
            serial.publish(job, self.task, interrupted)
        self.assertFalse((job / "complete.json").exists())
