"""Archive and dispatch regressions using private, synthetic attempts only."""

import io
import json
from contextlib import redirect_stdout
from itertools import product
from unittest.mock import patch

import experiment as exp
import run
import serial
from a_pilot.common import digest, readj, savej
from test_handoff import ArchiveFixture


def change(path, **fields):
    path.write_text(json.dumps(dict(readj(path), **fields)))


class AcceptanceTests(ArchiveFixture):
    def test_official_failure_matrix(self):
        from acceptance import scored_rollout
        from eval.aggregation.scene_score import score_rollout
        from eval.schema import SceneScoreConfig

        native = readj(self.job() / "native/aggregate/results-summary.json")
        r = native["rollouts"][0]
        flags = ("collision_at_fault", "offroad", "left_corridor_laterally")
        for bits in product((0.0, 1.0), repeat=3):
            for distance, progress in [(4.99, 0.0), (5.0, 0.0), (20.0, 0.4), (20.0, 0.8)]:
                with self.subTest(flags=bits, gt=distance, progress=progress):
                    fields = r["score_metrics"]
                    fields.update(zip(flags, bits, strict=True))
                    fields.update(gt_dist_traveled_m=distance, progress_clipped_rel=progress)
                    official = score_rollout(fields, SceneScoreConfig())
                    fields["progress_score"] = official.progress_score
                    r["metrics"].update(fields, offroad_or_collision_at_fault=max(bits[:2]))
                    passed = official.failure_reason is None
                    r.update(
                        score=official.score,
                        passed=passed,
                        failure_reason=official.failure_reason,
                        status="pass" if passed else "fail",
                    )
                    self.assertEqual(scored_rollout(native)["score"], official.score)

    def reject(self, job, message):
        with self.assertRaisesRegex(ValueError, message):
            serial.publish(job, self.task, lambda: None)
        self.assertFalse((job / "complete.json").exists())
        done, issues = serial.scan(self.root, [self.task])
        self.assertFalse(done)
        self.assertEqual(len(issues), 1)

    def invalid_native(self, message, *, summary=None, **fields):
        # Reseal source digests so a malformed driving outcome must fail on semantics.
        job = self.job()
        src = job / "native/aggregate/results-summary.json"
        native = readj(src)
        native["rollouts"][0].update(fields)
        native.update(summary or {})
        src.write_text(json.dumps(native))
        (job / "report/official-original.json").write_bytes(src.read_bytes())
        change(job / "report/sources.json", summary={"sha256": digest(src)})
        self.reject(job, message)

    def test_zero_rollouts(self):
        self.invalid_native("exactly one", summary={"rollouts": []})

    def test_multiple_rollouts(self):
        self.invalid_native("exactly one", summary={"rollouts": [{}, {}]})

    def test_nonzero_failed_count(self):
        self.invalid_native("n_failed_rollouts", summary={"n_failed_rollouts": 1})

    def test_boolean_failed_count(self):
        self.invalid_native("n_failed_rollouts", summary={"n_failed_rollouts": False})

    def test_missing_failed_count(self):
        from a_pilot.score import evaluate_official

        with self.assertRaisesRegex(ValueError, "n_failed_rollouts"):
            evaluate_official([], {"rollouts": []}, {})

    def test_native_error_row(self):
        self.invalid_native("technical failure row", metrics={"error": "runtime failed"})

    def test_unscored(self):
        self.invalid_native(
            "disabled scene score",
            summary={"scene_score_enabled": False},
            status="unscored",
            passed=None,
            score=None,
        )

    def test_unknown_status(self):
        self.invalid_native("Unknown native status", status="pending")

    def test_unknown_reason(self):
        self.invalid_native("failure_reason", failure_reason="unknown")

    def test_fail_without_reason(self):
        self.invalid_native("failure_reason", failure_reason=None)

    def test_wrong_failure_priority(self):
        job = self.job(flags=("offroad", "collision_at_fault"))
        self.reject(job, "failure_reason")

    def test_pass_with_failure_flags(self):
        self.invalid_native("Contradictory", status="pass", passed=True, failure_reason=None)

    def test_passed_contradicts_status(self):
        self.invalid_native("Contradictory", passed=True)

    def test_passed_is_not_boolean(self):
        self.invalid_native("Contradictory", passed=0)

    def test_missing_score(self):
        self.invalid_native("non-finite score", score=None)

    def test_nan_score(self):
        self.invalid_native("non-finite score", score=float("nan"))

    def test_infinite_score(self):
        self.invalid_native("non-finite score", score=float("inf"))

    def test_nonzero_hard_failure(self):
        self.invalid_native("Native score inconsistent", score=0.25)

    def test_missing_score_fields(self):
        self.invalid_native("score schema", score_metrics={})

    def test_independent_disagrees(self):
        job = self.job()
        summary = job / "report/summary.json"
        gate = job / "qc/gate.json"
        change(summary, score=dict(readj(summary)["score"], recomputed_U=1.0))
        change(gate, review_sha256=digest(summary))
        change(job / "evaluation.json", gate_sha256=digest(gate))
        self.reject(job, "Official score or distance mismatch")

    def test_reaggregation_disagrees(self):
        job = self.job()
        path = job / "aggregation/results-summary.json"
        rollouts = readj(path)["rollouts"]
        rollouts[0]["metrics"]["dist_traveled_m"] += 1
        change(path, rollouts=rollouts)
        self.reject(job, "Official score or distance mismatch")

    def test_local_outcome_disagrees(self):
        job = self.job()
        change(job / "evaluation.json", native_status="pass", passed=True, failure_reason=None)
        self.reject(job, "driving outcome differs")

    def test_zero_progress_pass(self):
        job = self.job(flags=(), progress=0.0)
        serial.publish(job, self.task, lambda: None)
        r = serial.verify(job, self.task)
        self.assertEqual((r["score"], r["native_status"], r["failure_reason"]), (0.0, "pass", None))

    def test_collision_priority(self):
        job = self.job(flags=("collision_at_fault", "offroad", "left_corridor_laterally"))
        serial.publish(job, self.task, lambda: None)
        r = serial.verify(job, self.task)
        self.assertEqual(
            (r["failure_reason"], r["offroad_or_collision_at_fault"]), ("collision_at_fault", 1)
        )

    def test_lateral_exit_only(self):
        job = self.job(flags=("left_corridor_laterally",))
        serial.publish(job, self.task, lambda: None)
        r = serial.verify(job, self.task)
        self.assertEqual(
            (r["score"], r["native_status"], r["offroad_or_collision_at_fault"]), (0.0, "fail", 0)
        )

    def test_failed_launch(self):
        job = self.job()
        change(job / "launch.json", exit_code=1)
        self.reject(job, "Native launch failed")

    def test_missing_asl(self):
        job = self.job()
        next(job.rglob("rollout.asl")).unlink()
        self.reject(job, "original ASL")

    def test_missing_parquet(self):
        job = self.job()
        next(job.rglob("metrics.parquet")).unlink()
        self.reject(job, "Missing data")

    def test_changed_parquet_before_manifest(self):
        job = self.job()
        next(job.rglob("metrics.parquet")).write_bytes(b"new")
        self.reject(job, "Native source digest")

    def test_corrupt_window(self):
        job = self.job()
        (job / "report/windows.csv").write_text("in_score\nFalse\n")
        self.reject(job, "Independent window mismatch")

    def test_changed_eval_config_before_manifest(self):
        job = self.job()
        (job / "native/eval-config.yaml").write_text("changed")
        self.reject(job, "changed native input")

    def test_missing_sdk(self):
        job = self.job()
        (job / "trace/sdk_0.npz").unlink()
        self.reject(job, "changed trace")

    def test_missing_candidates(self):
        job = self.job()
        change(job / "evaluation.json", candidates=5)
        self.reject(job, "Incomplete decisions")

    def test_wrong_protocol(self):
        job = self.job()
        change(job / "setup/verified.json", common="drift")
        self.reject(job, "protocol mismatch")

    def test_wrong_session(self):
        job = self.job()
        change(job / "evaluation.json", run_uuid="other")
        self.reject(job, "run_uuid mismatch")

    def test_wrong_scene(self):
        job = self.job()
        change(job / "evaluation.json", scene_id="other")
        self.reject(job, "identity or gate")

    def test_qc_rejected(self):
        job = self.job()
        change(job / "qc/gate.json", passed=False, failed=["clock"])
        self.reject(job, "QC gate")

    def test_completion_totals(self):
        job = self.job()
        serial.publish(job, self.task, lambda: None)
        change(job / "complete.json", files=1)
        with self.assertRaisesRegex(ValueError, "totals"):
            serial.scan(self.root, [self.task])

    def test_duplicate_publish(self):
        job = self.job()
        receipt = serial.publish(job, self.task, lambda: None)
        with self.assertRaisesRegex(ValueError, "Duplicate completion"):
            serial.publish(job, self.task, lambda: None)
        self.assertEqual(receipt, readj(job / "complete.json"))
        self.assertEqual(len(serial.scan(self.root, [self.task])[0]), 1)

    def test_contradictory_receipts(self):
        job = self.job()
        serial.publish(job, self.task, lambda: None)
        savej(job / "failure.json", {"stage": "storage"})
        with self.assertRaisesRegex(ValueError, "Technical failure"):
            serial.scan(self.root, [self.task])

    def test_only_diagnostic_receipt(self):
        job = serial.begin(self.root, self.task, "software", "plan")
        savej(job / "diagnostic_only.json", {"status": "DIAGNOSTIC_CAPTURE_VERIFIED"})
        status = serial.progress(self.root, [self.task], "P1")
        self.assertEqual(status["pending_keys"], [self.task["key"]])
        self.assertEqual(status["verified"], 0)

    def test_two_equal_scenes(self):
        tasks = exp.plan("P1")["tasks"][:2]
        for t, flags in zip(tasks, [(), ("offroad",)], strict=True):
            serial.publish(self.job(t, flags), t, lambda: None)
        ids = [t["scene"]["scene_id"] for t in tasks]
        with patch.object(serial, "inventory", return_value=(ids, ids, {})):
            state = serial.progress(self.root, tasks, "P1")
        self.assertEqual(state["verified"], 2)
        self.assertEqual(state["PAI441"]["U"], 0.5)
        r = state["Edge875"]["complete_rounds"][0]
        self.assertEqual((r["total_km"], r["incidents"], r["km_per_incident"]), (0.2, 1, 0.2))

    def test_complete_inventory_denominators(self):
        pai, edge, _ = exp.inventory()
        shared = sorted(pai.keys() & edge.keys())
        rows = {}
        for i in (1, 2, 3):
            for name in pai.keys() | edge.keys():
                collision = name == shared[0]
                offroad = name == shared[1]
                fail = collision or offroad
                rows[name, i] = {
                    "native_status": "fail" if fail else "pass",
                    "score": 0.0 if fail else 1.0,
                    "dist_traveled_m": 100.0 if fail else 1000.0,
                    "offroad_or_collision_at_fault": int(fail),
                }
        r = serial.aggregate(rows, pai, edge)
        self.assertEqual(len(rows), 3429)
        self.assertAlmostEqual(r["PAI441"]["U"], 439 / 441)
        self.assertEqual(len(r["Edge875"]["complete_rounds"]), 3)
        for row in r["Edge875"]["complete_rounds"]:
            self.assertEqual(row["incidents"], 2)
            self.assertAlmostEqual(row["total_km"], 873.2)
        self.assertAlmostEqual(r["Edge875"]["mean"], 436.6)
        self.assertEqual(r["Edge875"]["sample_std"], 0.0)
        del rows[shared[1], 1]
        partial = serial.aggregate(rows, pai, edge)
        self.assertNotIn(1, partial["PAI441"]["complete_rounds"])
        self.assertIsNone(partial["Edge875"]["mean"])

    def dispatch(self, tasks, command, action):
        data = {"storage": {"archive": self.root}}
        health = {"mount+quota": {"mount_id": "test"}, "software": "software"}
        with (
            patch("serial.inspect"),
            patch("serial.attempt", side_effect=action) as attempts,
            redirect_stdout(io.StringIO()),
        ):
            serial.dispatch(data, health, command, tasks, "P1", "plan", False)
        return [c.args[2]["key"] for c in attempts.call_args_list]

    def prepare_smokes(self):
        for sample in self.samples:
            t = exp.smoke(sample["scene_id"])
            serial.publish(self.job(t), t, lambda: None)

    def test_continue_then_resume_both_outcomes(self):
        self.prepare_smokes()
        tasks = exp.plan("P1")["tasks"][:2]

        def record(data, health, t, plan, guard, fetch):
            flags = ("offroad",) if t == tasks[0] else ()
            serial.publish(self.job(t, flags), t, guard)

        self.assertEqual(self.dispatch(tasks, "run", record), [t["key"] for t in tasks])
        self.assertEqual(self.dispatch(tasks, "resume", AssertionError), [])
        self.assertEqual(self.dispatch(tasks, "resume", AssertionError), [])
        self.assertEqual(serial.progress(self.root, tasks, "P1")["verified"], 2)

    def test_technical_failure_retry_only(self):
        self.prepare_smokes()
        first = serial.begin(self.root, self.task, "software", "plan")
        savej(first / "failure.json", {"stage": "native"})
        self.assertEqual(self.dispatch([self.task], "resume", None), [self.task["key"]])
        job = self.job(flags=())
        serial.publish(job, self.task, lambda: None)
        self.assertEqual(self.dispatch([self.task], "resume", AssertionError), [])
        status = serial.progress(self.root, [self.task], "P1")
        self.assertEqual(status["verified"], 1)
        self.assertEqual(status["attempt_issues"][0]["stage"], "native")
        self.assertEqual(readj(job / "attempt.json")["replaces"], first.name)

    def test_interrupted_before_rename(self):
        self.prepare_smokes()
        first = self.job()
        with (
            patch("pathlib.Path.rename", side_effect=OSError("interrupted")),
            self.assertRaisesRegex(OSError, "interrupted"),
        ):
            serial.publish(first, self.task, lambda: None)
        staged = first / ".complete.part"
        sha = digest(staged)
        self.assertEqual(self.dispatch([self.task], "resume", None), [self.task["key"]])
        new = self.job()
        serial.publish(new, self.task, lambda: None)
        self.assertEqual(self.dispatch([self.task], "resume", AssertionError), [])
        self.assertEqual(digest(staged), sha)
        self.assertEqual(readj(new / "attempt.json")["replaces"], first.name)
        state = serial.progress(self.root, [self.task], "P1")
        self.assertEqual(
            (state["verified"], state["attempt_issues"][0]["stage"]), (1, "incomplete")
        )

    def test_interrupted_after_rename(self):
        self.prepare_smokes()
        job = self.job()

        def lost_mount():
            if (job / "complete.json").exists():
                raise OSError("interrupted")

        with self.assertRaisesRegex(OSError, "interrupted"):
            serial.publish(job, self.task, lost_mount)
        self.assertEqual(self.dispatch([self.task], "resume", AssertionError), [])
        self.assertEqual(serial.verify(job, self.task)["score"], 0.0)

    def test_cli_report_preserves_failure(self):
        plan = exp.plan("P1")
        path = self.root / "plan.json"
        savej(path, plan)
        serial.publish(self.job(), self.task, lambda: None)
        report = self.root / "report.json"
        args = [
            "run.py",
            "report",
            "--config",
            "fixture",
            "--phase",
            "P1",
            "--plan",
            str(path),
            "--out",
            str(report),
        ]
        config = {"host": {}, "storage": {"archive": self.root}}
        with (
            patch("sys.argv", args),
            patch("run.env.config", return_value=config),
            patch("run.inspect", return_value={"mount_id": "test"}),
            patch("run.native_env", side_effect=AssertionError),
            redirect_stdout(io.StringIO()),
        ):
            run.main()
        state = readj(report)
        self.assertEqual((state["verified"], len(state["pending_keys"])), (1, 440))
        self.assertIsNone(state["PAI441"]["U"])
        self.assertNotIn(self.task["key"], state["pending_keys"])
        row = state["records"][self.task["key"]]
        self.assertEqual(
            (row["native_status"], row["failure_reason"], row["score"]), ("fail", "offroad", 0.0)
        )
