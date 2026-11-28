"""Synthetic scheduler/account fixtures; no network, GPU, or real submission."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("diagnostic_submission", ROOT / "scripts/submit_guidance_diagnostic.py")
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)

ACCOUNT_ROWS = "|Account|FY|Default|Allocation|Used & Pending SUs|Balance|PI|\n|123456|2027|N|20000.00|-19950.37|49.63|Example|\n|654321|2027|Y|70000.00|-100.00|69900.00|Example|\n"
RATE = "(CPU-billing + (GPU-billing * GPU-count)) * hours * nodes = SUs\n( 7 + ( 128 * 1)) * 1 * 1 = 135\n"


class DiagnosticSubmission(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "configs").mkdir()
        (self.root / "slurm").mkdir()
        (self.root / "slurm/guidance_diagnostic.sbatch").write_text("# synthetic fixture only\n")
        (self.root / "docs/environment").mkdir(parents=True)
        (self.root / "manifests/jobs").mkdir(parents=True)
        (self.root / "configs/local.yaml").write_text("account: 123456\nphase2_gpu_hours_cap: 8.0\n")
        self.config = dict(active_phase=2, split="dev", gpu_walltime_hours=1/3,
                           phase2_gpu_hours_cap=8.0, host_memory="24G", gpu_type="a100")
        self.write_config()
        (self.root / "docs/environment/guidance_gate.json").write_text('{"status":"passed"}')
        (self.root / "manifests/jobs/100.json").write_text(json.dumps(dict(job_id="100", reserved_gpu_hours=7.5)))
        self.accounts = ACCOUNT_ROWS
        self.active = ""
        self.commands = []

    def write_config(self):
        (self.root / "configs/diagnostic.yaml").write_text(yaml.safe_dump(self.config))

    def output(self, cmd, **kwargs):
        return {"squeue": self.active, "myproject": self.accounts, "maxconfig": RATE}[cmd[0]]

    def invoke(self, submit=False):
        def fake_run(cmd, **kwargs):
            self.commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        with mock.patch.object(submission, "ROOT", self.root), \
             mock.patch.object(submission, "source_digest", return_value="synthetic-source"), \
             mock.patch.object(submission.subprocess, "check_output", side_effect=self.output), \
             mock.patch.object(submission.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(submission, "submit_once", return_value="12345") as rpc, \
             mock.patch.dict(os.environ, {"USER": "synthetic"}), \
             contextlib.redirect_stdout(io.StringIO()):
            submission.main(["--config", "configs/diagnostic.yaml"] + (["--submit"] if submit else []))
            return rpc.call_args

    def test_original_account_selected_even_if_new_default_is_richer(self):
        self.assertEqual(submission.account_balance(ACCOUNT_ROWS, "123456"), 49.63)
        args = self.invoke(submit=True)
        self.assertIn("--account=123456", args.args[0])
        self.assertIn("--time=00:20:00", args.args[0])
        report = json.loads((self.root / "docs/environment/diagnostic_submission_preflight_20261127.json").read_text())
        self.assertEqual(report["maximum_requested_su"], 45)

    def test_insufficient_live_balance_blocks_before_scheduler(self):
        self.accounts = ACCOUNT_ROWS.replace("49.63", "44.99")
        with self.assertRaisesRegex(ValueError, "live SU balance"):
            self.invoke(submit=True)
        self.assertFalse(any(cmd[0] == "sbatch" for cmd in self.commands))

    def test_authorized_strict_retry_uses_updated_account_cap_and_separate_record(self):
        (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: 10.0\n")
        self.config.update(budget_policy="strict_retry_20261128", numerical_mode="strict_deterministic",
                           gpu_walltime_hours=.5, phase2_gpu_hours_cap=10,
                           submission_preflight_path="docs/environment/continuation_20261128/retry.json")
        self.write_config()
        old = self.root / "docs/environment/diagnostic_submission_preflight_20261127.json"
        old.write_text('{"historical":"preserve"}')
        args = self.invoke(submit=True)
        self.assertIn("--account=654321", args.args[0])
        self.assertIn("--time=00:30:00", args.args[0])
        self.assertEqual(old.read_text(), '{"historical":"preserve"}')
        record = json.loads((self.root / self.config["submission_preflight_path"]).read_text())
        self.assertEqual(record["maximum_requested_su"], 67.5)
        self.assertEqual(record["account"], "654321")

    def test_extended_time_requires_exact_retry_policy_and_stays_bounded(self):
        for change in (dict(gpu_walltime_hours=.5),
                       dict(gpu_walltime_hours=.5, budget_policy="strict_retry_20261128"),
                       dict(gpu_walltime_hours=1, budget_policy="strict_retry_20261128",
                            numerical_mode="strict_deterministic")):
            with self.subTest(change=change):
                self.config.update(change); self.write_config()
                with self.assertRaisesRegex(ValueError, "bounded allocation"):
                    self.invoke(submit=True)
        self.assertFalse(any(cmd[0] == "sbatch" for cmd in self.commands))

    def test_preflight_record_cannot_escape_evidence_directory(self):
        for path in ("/tmp/record.json", "docs/environment/../../STATUS.json", "configs/local.json",
                     "docs/environment/record.txt"):
            with self.subTest(path=path):
                self.config["submission_preflight_path"] = path; self.write_config()
                with self.assertRaisesRegex(ValueError, "JSON path"):
                    self.invoke(submit=True)

    def test_unknown_or_duplicate_account_fails_closed(self):
        for output in ("", ACCOUNT_ROWS + ACCOUNT_ROWS):
            with self.subTest(output=output):
                with self.assertRaisesRegex(ValueError, "not uniquely"):
                    submission.account_balance(output, "123456")

    def test_unknown_charge_format_fails_closed(self):
        self.assertEqual(submission.su_hourly_rate(RATE), 135)
        for output in ("Must use option -t", RATE + RATE):
            with self.assertRaisesRegex(ValueError, "Cannot verify"):
                submission.su_hourly_rate(output)

    def test_existing_project_cap_cannot_be_raised_in_diagnostic_config(self):
        self.config["phase2_gpu_hours_cap"] = 100
        self.write_config()
        (self.root / "manifests/jobs/101.json").write_text('{"job_id":"101","reserved_gpu_hours":0.3}')
        with self.assertRaisesRegex(ValueError, "reservation cap"):
            self.invoke(submit=True)

    def test_invalid_historical_reservation_cannot_bypass_cap(self):
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value):
                (self.root / "manifests/jobs/101.json").write_text(json.dumps(dict(job_id="101", reserved_gpu_hours=value)))
                with self.assertRaisesRegex(ValueError, "Invalid historical"):
                    self.invoke(submit=True)

    def test_unresolved_attempt_blocks_even_different_source(self):
        folder = self.root / "manifests/submission_attempts"
        folder.mkdir()
        (folder / "prior.json").write_text('{"reserved_gpu_hours":0.1,"status":"ambiguous"}')
        with self.assertRaisesRegex(ValueError, "Unresolved Slurm"):
            self.invoke(submit=True)

    def test_active_project_job_blocks(self):
        self.active = "123|cs689-guidance\n"
        with self.assertRaisesRegex(ValueError, "Another project"):
            self.invoke(submit=True)

    def test_plan_does_not_submit(self):
        self.assertIsNone(self.invoke())
        self.assertTrue(any("--test-only" in cmd for cmd in self.commands))


if __name__ == "__main__":
    unittest.main()
