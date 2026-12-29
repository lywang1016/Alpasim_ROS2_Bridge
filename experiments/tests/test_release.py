"""No simulator. Exercise dispatch boundaries and failure recovery with disposable disks."""

import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import ledger
from release import plan, ROOT, COLUMNS, PROTOCOL_ID
from exporter import payload, write_zip, reduce_values
from check_package import check
from school import exclusive, smoke_groups
from synthetic import fixture
from tools.check_storage import inspect
from step_C.online_c02.clock import Clock
import verify_release as v


class Plans(unittest.TestCase):
    @patch("school.subprocess.run")
    def test_partial_smoke_still_checks_e_and_exits_nonzero(self, run):
        run.side_effect = [subprocess.CompletedProcess([], rc) for rc in (0, 0, 0, 2, 0)]
        with self.assertRaises(SystemExit) as stopped:
            smoke_groups(Path("test.toml"))
        self.assertEqual(stopped.exception.code, 2)
        self.assertEqual([c.args[0][2] for c in run.call_args_list], list("ABCDE"))
        self.assertTrue(all("--smoke" in c.args[0] for c in run.call_args_list))

    @patch("school.subprocess.run")
    def test_broken_smoke_launcher_aborts_the_batch(self, run):
        run.return_value = subprocess.CompletedProcess([], 1)
        with self.assertRaises(subprocess.CalledProcessError):
            smoke_groups(Path("test.toml"))
        run.assert_called_once()

    def test_real_rows_and_disjoint_modes(self):
        all_keys = set()
        for group in "ABCDE":
            current = plan(group, "FORMAL")
            cmd = ["bash", "experiments/run_full.sh", group, "--dry-run"]
            rows = v.as_csv(subprocess.check_output(cmd, cwd=ROOT))
            v.check_scenes(rows, v.reference()[1], group)
            self.assertEqual([r["key"] for r in current], [r["key"] for r in rows])
            self.assertEqual(len({r["uuid"] for r in rows}), 441)
            self.assertTrue(
                all(
                    r["protocol_id"] == PROTOCOL_ID and r["parent_results"] == "none"
                    for r in rows
                )
            )
            self.assertTrue(
                all(
                    r["world"] == dict(A="A", B="D", C="E", D="D", E="E")[group]
                    for r in rows
                )
            )
            all_keys.update(r["key"] for r in rows)
            self.assertFalse(
                all_keys.intersection(r["key"] for r in plan(group, "SMOKE"))
            )
        self.assertEqual(len(all_keys), 2205)

    def test_cli_rejects_revision_outside_smoke(self):
        p = subprocess.run(
            [
                "bash",
                "experiments/run_full.sh",
                "A",
                "--dry-run",
                "--revision",
                "26.04",
            ],
            cwd=ROOT,
            capture_output=True,
        )
        self.assertEqual(p.returncode, 2)

    def test_nonconstant_cutoff(self):
        c = Clock(1, 10000001, 14822222)
        self.assertEqual(c.last, 8400001)
        self.assertFalse(c.issue_control(c.last))
        self.assertTrue(c.issue_control(c.last - 100000))
        self.assertEqual(Clock(1, 10000001, 18000001).tail, 0)


class Disk(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.row = plan("C", "SMOKE")[0]
        self.count = 0

    def collect(self, fn):
        return ledger.collect(self.root, self.row, PROTOCOL_ID, lambda: None, fn)

    def drive(self, job, row):
        self.count += 1
        (job / "raw.txt").write_text("official U=0 / offroad")

    def test_reuse_zero_no_retry(self):
        a = self.collect(self.drive)
        b = self.collect(self.drive)
        self.assertEqual(a, b)
        self.assertEqual(self.count, 1)

    def test_recover_after_receipt(self):
        def f(job, row):
            self.drive(job, row)
            ledger.publish(job / "returned.json", dict(ns=1))
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.collect(f)
        self.assertEqual(self.collect(self.drive)[0][1]["state"], "CAPTURED")
        self.assertEqual(self.count, 1)

    def test_readback_cannot_finalize_an_active_drive(self):
        def interrupted(job, row):
            (job / "trace").mkdir()
            (job / "trace/sdk_42.npz").write_bytes(b"in progress")
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.collect(interrupted)
        folder = self.root / "scenes" / self.row["key"]
        with self.assertRaisesRegex(ValueError, "not sealed"):
            ledger.history(folder, self.row, PROTOCOL_ID, read_only=True)
        self.assertFalse(list(folder.glob("try-*/end.json")))
        self.assertEqual(self.collect(self.drive)[0][1]["state"], "REVIEW")
        self.assertEqual(self.count, 0)

    def test_interrupted_no_output_is_still_an_early_end(self):
        def interrupted(job, row):
            (job / "live").mkdir()
            ledger.publish(job / "live/no_output.json", dict(step=10))
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.collect(interrupted)
        self.assertEqual(self.collect(self.drive)[0][1]["state"], "NO_VALID_OUTPUT")
        self.assertEqual(self.count, 0)

    def test_real_interruption_without_release_receipt(self):
        def f(job, row):
            (job / "trace").mkdir()
            (job / "trace/model-1.jsonl").write_text("recording")
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.collect(f)
        self.assertEqual(self.collect(self.drive)[0][1]["state"], "REVIEW")
        self.assertEqual(self.count, 0)

    def test_no_valid_output_never_retried(self):
        def f(job, row):
            (job / "live").mkdir()
            (job / "live/no_output.json").write_text("{}")
            raise RuntimeError("no valid output")

        self.collect(f)
        self.assertEqual(self.collect(self.drive)[0][1]["state"], "NO_VALID_OUTPUT")
        self.assertEqual(self.count, 0)

    def test_bounded_technical_retry(self):
        def fail(job, row):
            self.count += 1
            raise RuntimeError("unavailable")

        self.collect(fail)
        self.assertEqual(len(self.collect(fail)), 2)
        self.assertEqual(self.count, 2)

    def test_retry_once_then_adopt(self):
        def fail(job, row):
            self.drive(job, row)
            if self.count == 1:
                raise RuntimeError("no camera")

        result = self.collect(fail)
        self.assertEqual([s["state"] for _, s in result], ["TECHNICAL", "CAPTURED"])
        self.assertEqual(self.collect(fail), result)

    def test_protocol_change_rejected(self):
        self.collect(self.drive)
        with self.assertRaises(ValueError):
            ledger.collect(self.root, self.row, "changed", lambda: None, self.drive)
        self.assertEqual(self.count, 1)

    def test_evidence_mutation(self):
        a = self.collect(self.drive)[0][0]
        (a / "raw/raw.txt").write_text("replaced")
        with self.assertRaisesRegex(ValueError, "Evidence changed"):
            self.collect(self.drive)

    def test_disappearing_attempt(self):
        a = self.collect(self.drive)[0][0]
        a.rename(self.root / "isolated")
        with self.assertRaisesRegex(ValueError, "Missing or altered"):
            self.collect(self.drive)

    def test_quarantine_duplicate(self):
        a = self.collect(self.drive)[0][0]
        (a.parent / "try-foreign").mkdir()
        with self.assertRaises(FileNotFoundError):
            self.collect(self.drive)

    def test_lock_exclusion(self):
        p = self.root / "run.lock"
        with exclusive(p), self.assertRaises(RuntimeError):
            with exclusive(p):
                self.fail("duplicate owner")
        with exclusive(p):
            pass

    def test_mount_missing(self):
        with self.assertRaisesRegex(ValueError, "dedicated mount"):
            inspect(dict(mount=self.root))

    def test_no_write_after_detach(self):
        calls = []

        def guard():
            calls.append(1)
            if len(calls) > 1:
                raise OSError("detached")

        with self.assertRaises(OSError):
            ledger.collect(self.root, self.row, "tag", guard, self.drive)
        self.assertEqual(self.count, 0)

    def test_synthetic_cannot_enter_native(self):
        self.row = plan("C", "SYNTHETIC")[0]
        with self.assertRaises(ValueError):
            self.collect(self.drive)


class Export(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "SYNTHETIC" / "A"
        self.root.mkdir(parents=True)

    def test_441_atomic_and_idempotent(self):
        _, files = payload(self.root, *self.data)
        target = self.root / "SYNTHETIC.zip"

        def write():
            return write_zip(
                target, files, lambda: None, lambda f: check(f, "SYNTHETIC")
            )

        one = write()
        self.assertEqual(write(), one)
        target.unlink()
        self.assertEqual(write(), one)
        self.assertEqual(check(target), "COMPLETE")
        with self.assertRaises(ValueError):
            check(target, "FORMAL")
        with zipfile.ZipFile(target) as z:
            r = v.parse(z.read("master_row.json"))
            self.assertEqual(set(r), COLUMNS)
            self.assertEqual(r["FH"], 1323)
            self.assertEqual(r["FI"], 588)
            self.assertEqual(r["FE"], 0)
            self.assertIsNone(r["V"])
            self.assertIsNone(r["EY"])
        target.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "differs"):
            write()
        self.assertEqual(target.read_bytes(), b"corrupt")

    def test_ranking_of_aggregate(self):
        data = [
            dict(cells={"CK": 1.0, "CF": 3, "BM": None, "DL": 0.0}),
            dict(cells={"CK": 5.0, "CF": 1, "BM": 0.0, "DL": 4.0}),
        ]
        self.assertEqual(reduce_values("CK", data)[0], 2.0)
        self.assertEqual(reduce_values("BM", data)[0], 0.0)
        self.assertEqual(reduce_values("DL", data)[0], 2.0)

    def test_source_mix(self):
        with self.assertRaisesRegex(ValueError, "namespace"):
            payload(self.root.parent.parent / "FORMAL" / "x" / "A", *self.data)

    def test_duplicate_scene(self):
        rows, sc, attempts, meta, issues = self.data
        with self.assertRaisesRegex(ValueError, "duplicate scene"):
            payload(self.root, rows, [*sc, sc[0]], attempts, meta, issues)

    def test_wrong_asset(self):
        rows, sc, attempts, meta, issues = self.data
        with self.assertRaisesRegex(ValueError, "identity"):
            payload(
                self.root,
                rows,
                [sc[0] | dict(uuid=sc[1]["uuid"]), *sc[1:]],
                attempts,
                meta,
                issues,
            )

    def test_missing_safety(self):
        rows, sc, attempts, meta, issues = self.data
        bad = sc[0] | dict(cells=sc[0]["cells"] | dict(AL=None))
        with self.assertRaisesRegex(ValueError, "missing critical"):
            payload(self.root, rows, [bad, *sc[1:]], attempts, meta, issues)

    def test_unscored_drive_counts_once_and_blocks_partial_mean(self):
        from exporter import aggregate, packed_cost

        rows, sc, attempts, meta, _ = self.data
        incomplete = sc[0] | dict(
            early_end=True,
            score_verified=False,
            official_u=None,
            collision=None,
            fault=None,
            offroad=None,
            cells=sc[0]["cells"] | dict(X=None, AL=None, AM=None, AN=None, AO=None),
        )
        records = [incomplete, sc[1]]
        chosen = [attempts[0] | dict(state="NO_VALID_OUTPUT"), attempts[1]]
        run, _ = payload(self.root, *self.data)
        row, fields = aggregate(
            run,
            records,
            chosen,
            packed_cost(records, chosen, meta["hardware"]),
            [dict(state="NO_VALID_OUTPUT")],
        )
        self.assertEqual(
            (row["N"] + row["O"], row["P"], row["R"], row["T"], row["Q"]),
            (2, 1, 1, 1, 0),
        )
        self.assertIsNone(row["X"])
        self.assertEqual(fields["AL"]["denominator"], 1)
        self.assertIn("reason", fields["X"])

    def test_mixed_grid(self):
        rows, sc, attempts, meta, issues = self.data
        with self.assertRaisesRegex(ValueError, "unscheduled"):
            payload(
                self.root,
                [rows[0] | dict(revision="26.99"), *rows[1:]],
                sc,
                attempts,
                meta,
                issues,
            )

    def test_interrupted_publish(self):
        _, files = payload(self.root, *self.data)
        target = self.root / "result.zip"

        def stop(_):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            write_zip(target, files, lambda: None, stop)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
