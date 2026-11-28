"""CPU-only guards for the reviewed-cohort CLI; no model or scheduler calls."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from causal_guidance import cli


class TestReviewedLocalityPlanning(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "docs/environment").mkdir(parents=True)
        self.cases = [dict(case_id=f"case{i}", scene_id=f"label{i}", mask_coverage=.02)
                      for i in range(3)]
        (self.root / "cohort.json").write_text(json.dumps({"cases": self.cases}))
        self.config = dict(experiment="locality_pilot", cohort="cohort.json",
                           case_ids=[c["case_id"] for c in self.cases],
                           methods=["M0", "B_anchor", "M2"], seeds=[0, 1],
                           gpu_walltime_hours=.75, config_path="fixture.yaml")

    def plan(self):
        with mock.patch.object(cli, "ROOT", self.root):
            return cli.plan(self.config)

    def test_counts_do_not_promote_scene_labels_or_enable_action_guidance(self):
        result = self.plan()
        self.assertEqual(result["paired_runs"], 18)
        self.assertEqual(result["human_assigned_scene_labels"], 3)
        self.assertFalse(result["physical_site_independence_verified"])
        self.assertFalse(result["action_guidance_enabled"])

    def test_real_gate_is_required(self):
        self.assertTrue(self.plan()["blockers"])
        gate = self.root / "docs/environment/guidance_gate.json"
        gate.write_text(json.dumps({"status": "failed"}))
        self.assertTrue(self.plan()["blockers"])
        gate.write_text(json.dumps({"status": "passed"}))
        self.assertEqual(self.plan()["blockers"], [])

    def test_missing_case_and_duplicate_replicates_are_rejected(self):
        self.config["case_ids"].append("absent")
        with self.assertRaisesRegex(ValueError, "missing"):
            self.plan()
        self.config["case_ids"].pop()
        for key in ("methods", "seeds"):
            self.config[key].append(self.config[key][0])
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Duplicate"):
                self.plan()
            self.config[key].pop()

    def test_run_never_starts_without_allocation_or_with_failed_gate(self):
        for environment in ({}, {"SLURM_JOB_ID": "fixture", "SLURM_JOB_GPUS": "0"}):
            with self.subTest(environment=environment), mock.patch.dict(cli.os.environ, environment, clear=True), \
                    mock.patch.object(cli, "ROOT", self.root), mock.patch.object(cli.subprocess, "call") as launch, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.run(self.config, resume=False), 2)
                launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
