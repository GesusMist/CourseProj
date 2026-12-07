"""Synthetic submission fixtures; no real scheduler, GPU or account calls."""
import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

import test_diagnostic_submission as base

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("further_submission", ROOT / "scripts/submit_further_study.py")
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)


class FurtherStudySubmission(unittest.TestCase):
    def setUp(self):
        self.fixture = base.DiagnosticSubmission(methodName="test_plan_does_not_submit")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: 14.0\n")
        for name in ("precision_diagnostic", "strict_pilot", "gradient_modes", "long_rollout", "user_background", "user_mask_long_video", "final_mask_bridge"):
            (self.root / ("slurm/" + name + ".sbatch")).write_text("# synthetic fixture\n")
        self.fixture.config.update(budget_policy="precision_additivity_20261128",
            numerical_mode="strict_deterministic", gpu_walltime_hours=.5,
            phase2_gpu_hours_cap=14,
            submission_preflight_path="docs/environment/further_study_20261128/test.json")
        self.fixture.write_config()

    def invoke(self, **kwargs):
        with mock.patch.object(base, "submission", submission):
            return self.fixture.invoke(**kwargs)

    def test_each_policy_dispatches_pinned_runner_and_slurm(self):
        for policy, (runner, slurm, name) in submission.POLICIES.items():
            with self.subTest(policy=policy):
                self.fixture.config["budget_policy"] = policy
                self.fixture.write_config()
                call = self.invoke(submit=True)
                self.assertIn(slurm, call.args[0])
                self.assertIn("--time=00:30:00", call.args[0])
                self.assertTrue(any(runner in c for c in self.fixture.commands))
                self.assertIn("DIAGNOSTIC_EXPECTED_SOURCE_DIGEST", call.args[1])
                self.assertIn("DIAGNOSTIC_EXPECTED_CONFIG_SHA256", call.args[1])
                self.assertEqual(call.args[4]["name"], name)

    def test_unknown_policy_nonstrict_or_excess_resource_block(self):
        original = dict(self.fixture.config)
        for update in ({"budget_policy": "arbitrary"}, {"numerical_mode": "historical_defaults"},
                       {"gpu_walltime_hours": .51}, {"gpu_walltime_hours": float("nan")},
                       {"phase2_gpu_hours_cap": 15}, {"host_memory": "48G"}):
            with self.subTest(update=update):
                self.fixture.config = dict(original, **update)
                self.fixture.write_config()
                with self.assertRaises(ValueError):
                    self.invoke(submit=True)

    def test_local_cap_and_live_account_are_enforced(self):
        (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: 7.9\n")
        with self.assertRaisesRegex(ValueError, "reservation cap"):
            self.invoke(submit=True)
        (self.root / "configs/local.yaml").write_text("account: 123456\nphase2_gpu_hours_cap: 14\n")
        with self.assertRaisesRegex(ValueError, "live SU balance"):
            self.invoke(submit=True)

    def test_duplicate_or_unresolved_submission_never_retries(self):
        self.invoke()
        record = json.loads((self.root / self.fixture.config["submission_preflight_path"]).read_text())
        prior = self.root / "manifests/jobs/101.json"
        prior.write_text(json.dumps(dict(job_id="101", reserved_gpu_hours=.5,
                                        submission_key=record["submission_key"])))
        with self.assertRaisesRegex(ValueError, "already submitted"):
            self.invoke(submit=True)
        prior.unlink()
        attempts = self.root / "manifests/submission_attempts"
        (attempts / "unresolved.json").write_text('{"reserved_gpu_hours":0.5,"status":"ambiguous"}')
        with self.assertRaisesRegex(ValueError, "Unresolved Slurm"):
            self.invoke(submit=True)

    def test_requested_long_video_policy_one_hour_without_relaxing_old_limits(self):
        self.fixture.config.update(budget_policy="user_mask_long_video_20261130",
                                   gpu_walltime_hours=1.0, phase2_gpu_hours_cap=15.0)
        (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: 15.0\n")
        for p in (self.root / "manifests/jobs").glob("*.json"):
            p.unlink()
        (self.root / "manifests/jobs/prior.json").write_text(json.dumps({"reserved_gpu_hours":14.0}))
        self.fixture.write_config()
        call = self.invoke(submit=True)
        self.assertIn("--time=01:00:00", call.args[0])
        preflight=json.loads((self.root / self.fixture.config["submission_preflight_path"]).read_text())
        self.assertEqual(preflight["maximum_requested_su"],135.0)
        self.assertEqual(preflight["reserved_gpu_hours_before"],14.0)
        self.assertEqual(preflight["cap_gpu_hours"],15.0)
        for update in ({"gpu_walltime_hours":1.01}, {"phase2_gpu_hours_cap":15.01},
                       {"gpu_walltime_hours":float("inf")}, {"numerical_mode":"historical_defaults"},
                       {"budget_policy":"user_background_20261130"}):
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    submission.execution_policy(dict(self.fixture.config, **update))

    def test_requested_long_video_policy_still_obeys_local_cap(self):
        self.fixture.config.update(budget_policy="user_mask_long_video_20261130",
                                   gpu_walltime_hours=1.0, phase2_gpu_hours_cap=15.0)
        for p in (self.root / "manifests/jobs").glob("*.json"):
            p.unlink()
        (self.root / "manifests/jobs/prior.json").write_text(json.dumps({"reserved_gpu_hours":14.0}))
        self.fixture.write_config()
        with self.assertRaisesRegex(ValueError,"reservation cap"):
            self.invoke(submit=True)

    def test_final_mask_bridge_is_bounded_to_one_half_hour(self):
        self.fixture.config.update(budget_policy="final_mask_bridge_20261206",
                                   gpu_walltime_hours=.5, phase2_gpu_hours_cap=15.5)
        (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: 15.5\n")
        for path in (self.root / "manifests/jobs").glob("*.json"):
            path.unlink()
        (self.root / "manifests/jobs/prior.json").write_text(json.dumps({"reserved_gpu_hours":15.0}))
        self.fixture.write_config()
        call = self.invoke(submit=True)
        self.assertIn("slurm/final_mask_bridge.sbatch", call.args[0])
        self.assertIn("--time=00:30:00", call.args[0])
        record = json.loads((self.root / self.fixture.config["submission_preflight_path"]).read_text())
        self.assertEqual(record["maximum_requested_su"], 67.5)
        self.assertEqual(record["reserved_gpu_hours_before"], 15.0)
        self.assertEqual(record["cap_gpu_hours"], 15.5)
        for update in ({"gpu_walltime_hours":.51}, {"phase2_gpu_hours_cap":15.51},
                       {"budget_policy":"user_mask_long_video_20261130"},
                       {"budget_policy":"user_background_20261130"}):
            with self.subTest(update=update):
                with self.assertRaises(ValueError):
                    submission.execution_policy(dict(self.fixture.config, **update))

    def test_final_mask_bridge_still_requires_local_budget_capacity(self):
        self.fixture.config.update(budget_policy="final_mask_bridge_20261206",
                                   gpu_walltime_hours=.5, phase2_gpu_hours_cap=15.5)
        (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: 15.0\n")
        for path in (self.root / "manifests/jobs").glob("*.json"):
            path.unlink()
        (self.root / "manifests/jobs/prior.json").write_text(json.dumps({"reserved_gpu_hours":15.0}))
        self.fixture.write_config()
        with self.assertRaisesRegex(ValueError, "reservation cap"):
            self.invoke(submit=True)

    def test_invalid_local_cap_fails_closed(self):
        for cap in ("nan", "inf", "-1"):
            (self.root / "configs/local.yaml").write_text("account: 654321\nphase2_gpu_hours_cap: " + cap + "\n")
            with self.assertRaisesRegex(ValueError, "local project cap"):
                self.invoke(submit=True)


if __name__ == "__main__":
    unittest.main()
