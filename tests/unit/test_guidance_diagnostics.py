"""Synthetic CPU tests for diagnostics; not model-efficacy evidence."""
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from causal_guidance.diagnostics.guidance import (
    tensor_fingerprint, tensor_comparison, gradient_geometry,
    decoder_vjp, denoiser_vjp, loss_cotangents,
    load_fixed_state, initialize_fixed_scheduler,
)
from causal_guidance.sampling.guided import staged_latent_gradient
from causal_guidance.sampling.scheduler_adapter import predict_clean_latent


class DiagnosticAlgebra(unittest.TestCase):
    def test_fixed_state_requires_exact_hash_keys_shapes_and_native_dtype(self):
        values = {}
        for branch in range(2):
            for name in ("current_latent", "model_output", "clean"):
                values[f"branch{branch}_{name}"] = torch.zeros((1, 5, 4, 72, 40), dtype=torch.float32 if name == "clean" else torch.bfloat16)
            values[f"branch{branch}_decoded_view1"] = torch.zeros((5, 3, 192, 320))
        manifest = {k: tensor_fingerprint(v) for k, v in values.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.pt"; torch.save(values, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = load_fixed_state(path, digest, manifest, 1)
            self.assertEqual(set(loaded), set(values))
            with self.assertRaises(ValueError): load_fixed_state(path, "wrong", manifest, 1)
            with self.assertRaises(ValueError): load_fixed_state(path, digest, manifest, 0)
            values["branch0_current_latent"] = values["branch0_current_latent"].float()
            torch.save(values, path); changed = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError): load_fixed_state(path, changed, manifest, 1)

    def test_fixed_scheduler_restores_step_without_advancing_solver(self):
        from diffusers import EulerDiscreteScheduler
        scheduler = EulerDiscreteScheduler(prediction_type="v_prediction")
        scheduler.set_timesteps(50)
        sample = torch.tensor([.2, .4]); before = sample.clone()
        sigma = float(scheduler.sigmas[30])
        result = initialize_fixed_scheduler(scheduler, sample, 30, sigma)
        self.assertEqual(result["solver_advances"], 0)
        self.assertEqual(scheduler.step_index, 30)
        self.assertEqual(scheduler.begin_index, 30)
        torch.testing.assert_close(scheduler.scale_model_input(sample, scheduler.timesteps[30]), sample / (sigma ** 2 + 1) ** .5)
        self.assertTrue(torch.equal(sample, before))
        self.assertEqual(scheduler.step_index, 30)
        with self.assertRaises(ValueError): initialize_fixed_scheduler(scheduler, sample, 30, sigma)
        other = EulerDiscreteScheduler(); other.set_timesteps(50)
        with self.assertRaises(ValueError): initialize_fixed_scheduler(other, sample, 30, sigma + 1)

    def test_native_dtype_hash_retains_bfloat16_and_detects_change(self):
        value = torch.tensor([1., 2., 3.], dtype=torch.bfloat16)
        self.assertEqual(tensor_fingerprint(value), tensor_fingerprint(value.clone()))
        self.assertNotEqual(tensor_fingerprint(value)["sha256"], tensor_fingerprint(value.float())["sha256"])
        changed = value.clone(); changed[1] += 1
        self.assertFalse(tensor_comparison(value, changed)["exact_equal"])
        self.assertEqual(tensor_comparison(value, changed)["max_abs"], 1.)

    def test_zero_gradient_geometry_does_not_claim_alignment(self):
        result = gradient_geometry(torch.zeros(3), torch.ones(3))
        self.assertIsNone(result["cosine"])
        self.assertIsNone(result["opposite_sign_fraction_joint_nonzero"])
        self.assertAlmostEqual(gradient_geometry(torch.ones(3), -torch.ones(3))["cosine"], -1.)

    def test_nonfinite_comparisons_fail(self):
        for function, args in ((tensor_fingerprint, (torch.tensor([float("nan")]),)),
            (tensor_comparison, (torch.ones(1), torch.tensor([float("inf")]))),
            (gradient_geometry, (torch.ones(1), torch.tensor([float("nan")])))):
            with self.assertRaises(FloatingPointError): function(*args)

    def test_decoder_repeats_fixed_cotangent_and_preserves_inputs(self):
        clean = torch.tensor([.2, .4, -.3]); before = clean.clone()
        cotangent = {0: torch.tensor([2., -1., .5])}
        def decode(z): return {0: z.square()}
        first, decoded = decoder_vjp(decode, clean, cotangent)
        second, _ = decoder_vjp(decode, clean, cotangent)
        torch.testing.assert_close(first, 2 * clean * cotangent[0])
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(clean, before))
        self.assertFalse(first.requires_grad)
        self.assertFalse(decoded[0].requires_grad)

    def test_denoiser_split_matches_historical_exact_and_full_derivative(self):
        sample = torch.tensor([.2, -.3, .5])
        def forward(z): return torch.sin(z) + z.square() * .2
        clean_gradient = torch.tensor([.3, -.1, .7])
        result = denoiser_vjp(forward, sample, clean_gradient, .8)
        historical = staged_latent_gradient(sample, sample, clean_gradient, forward, .8)
        torch.testing.assert_close(result["latent_gradient"], historical, atol=0, rtol=0)
        leaf = sample.clone().requires_grad_(True)
        objective = (predict_clean_latent(leaf, forward(leaf), .8) * clean_gradient).sum()
        expected, = torch.autograd.grad(objective, leaf)
        torch.testing.assert_close(result["latent_gradient"], expected)
        torch.testing.assert_close(result["direct_gradient"] + result["model_gradient"], expected)

    def test_objective_decomposition_zero_pair_and_linearity(self):
        videos = [{0: torch.full((5, 3, 2, 2), .2)}, {0: torch.full((5, 3, 2, 2), .8)}]
        initial = torch.zeros(3, 3, 2, 2); masks = {0: torch.ones(2, 2)}
        gradients = {name: loss_cotangents(videos, initial, masks, 0, name)[0][0]
            for name in ("anchor", "pair", "combined", "zero_pair")}
        torch.testing.assert_close(gradients["anchor"], gradients["zero_pair"], atol=0, rtol=0)
        torch.testing.assert_close(gradients["combined"], gradients["anchor"] + gradients["pair"])
        self.assertEqual(float(gradients["combined"][0].abs().sum()), 0.)
        self.assertLess(gradient_geometry(gradients["anchor"], gradients["pair"])["cosine"], 0.)


class DiagnosticPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "scripts/diagnose_guidance.py"
        spec = importlib.util.spec_from_file_location("diagnose_guidance_script", path)
        cls.runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.runner)

    def retry_fixture(self, root):
        """Synthetic completion/failure records; no actual model tensors or jobs."""
        reference = root / "results/milestone2/pilot_a7a01624017344a5e44d"
        inputs = reference / "inputs/official_899_start8_seed0"; inputs.mkdir(parents=True)
        np.savez(inputs / "inputs.npz", initial=np.zeros(1))
        digest = self.runner.sha(inputs / "inputs.npz")
        (inputs / "provenance.json").write_text(json.dumps({"inputs_sha256": digest,
            "case": {"case_id": "official_899_start8", "selected_view": 1}}))
        (reference / "run.json").write_text(json.dumps({"status": "completed", "frozen_state_unchanged": True}))
        fixed = root / "results/milestone2/synthetic_fixed_source"; fixed.mkdir()
        (fixed / "fixed_state.pt").write_bytes(b"synthetic test artifact; not model tensors")
        config = {"active_phase": 2, "split": "dev", "case_id": "official_899_start8", "seed": 0,
            "reference_campaign": reference.name, "reference_inputs_sha256": digest, "step": 30,
            "repeats": 3, "soft_budget_seconds": 500, "gpu_walltime_hours": 1 / 6,
            "numerical_mode": "strict_deterministic", "cublas_workspace_config": ":4096:8",
            "fixed_state_run": fixed.name, "fixed_state_sha256": self.runner.sha(fixed / "fixed_state.pt"),
            "cleanup_reserve_seconds": 20, "deterministic_probe": False, "phase2_gpu_hours_cap": 8.,
            "host_memory": "24G", "gpu_type": "a100", "output_prefix": "synthetic_old"}
        (fixed / "run.json").write_text(json.dumps({"config": dict(config), "status": "completed",
            "frozen_state_unchanged": True, "sources_unchanged": True,
            "specification": {"inputs_sha256": digest, "selected_view": 1}, "sigma": 1.,
            "state_snapshot": {"sha256": config["fixed_state_sha256"], "tensors": {}}}))
        config["fixed_state_run_sha256"] = self.runner.sha(fixed / "run.json")
        failed = root / "results/milestone2" / self.runner.STRICT_FAILED_RUN; failed.mkdir()
        failed_record = {"run_id": failed.name, "config": dict(config), "status": "failed",
            "sources_unchanged": True, "completed_stages": [], "branches": {}, "reason": "wrapped Signal 15"}
        (failed / "run.json").write_text(json.dumps(failed_record))
        retry = {**config, "budget_policy": self.runner.STRICT_RETRY_POLICY, "retry_of": failed.name,
            "retry_of_run_sha256": self.runner.sha(failed / "run.json"), "soft_budget_seconds": 1500,
            "gpu_walltime_hours": .5, "cleanup_reserve_seconds": 90, "phase2_gpu_hours_cap": 10.,
            "output_prefix": "guidance_diagnostic_strict_retry_20261128",
            "submission_preflight_path": "docs/environment/continuation_20261128/submission_preflight_retry.json"}
        return retry, config, failed / "run.json", failed_record

    def test_bounded_retry_preserves_legacy_limits_and_scientific_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, legacy, _, _ = self.retry_fixture(root)
            with patch.object(self.runner, "ROOT", root):
                result = self.runner.plan(config)
                self.assertTrue(result["retry_source"]["scientific_settings_unchanged"])
                self.assertEqual(result["budget_policy"], "strict_retry_20261128")
                self.assertFalse(result["holdout_consumed"])
                self.runner.plan(legacy)
                for changed in ({"soft_budget_seconds": 501}, {"gpu_walltime_hours": .5}, {"cleanup_reserve_seconds": 90}):
                    with self.subTest(legacy=changed), self.assertRaises(ValueError):
                        self.runner.plan({**legacy, **changed})
                changes = ({"budget_policy": "unknown"}, {"budget_policy": None}, {"retry_of": "another_run"},
                    {"retry_of_run_sha256": "wrong"}, {"phase2_gpu_hours_cap": 100.}, {"gpu_walltime_hours": .51},
                    {"soft_budget_seconds": 1501}, {"gpu_walltime_hours": .4}, {"cleanup_reserve_seconds": 20},
                    {"numerical_mode": "historical_defaults"}, {"repeats": 2}, {"fixed_state_run": "changed"},
                    {"cublas_workspace_config": ":16:8"}, {"deterministic_probe": True}, {"host_memory": "48G"},
                    {"submission_preflight_path": "docs/environment/diagnostic_submission_preflight_20261127.json"})
                for changed in changes:
                    with self.subTest(retry=changed), self.assertRaises(ValueError):
                        self.runner.plan({**config, **changed})

    def test_retry_rejects_nonfailure_partial_evidence_or_changed_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config, _, path, original = self.retry_fixture(root)
            with patch.object(self.runner, "ROOT", root):
                for changes in ({"status": "completed"}, {"sources_unchanged": False},
                    {"completed_stages": ["model_loaded"]}, {"branches": {"0": {"decoder_repeats": [{}]}}},
                    {"reason": "different error"}):
                    path.write_text(json.dumps({**original, **changes}))
                    with self.subTest(changes=changes):
                        with self.assertRaises(ValueError): self.runner.plan(config)
                        repinned = {**config, "retry_of_run_sha256": self.runner.sha(path)}
                        with self.assertRaises(ValueError): self.runner.plan(repinned)

    def test_measurement_counts_do_not_treat_startup_as_gradients(self):
        self.assertEqual(self.runner.diagnostic_measurement_counts({}),
            {"decoder_vjp_repeats": 0, "denoiser_vjp_repeats": 0, "objective_gradient_decompositions": 0})
        branches = {"0": {"decoder_repeats": [{}, {}], "denoiser_repeats": [{}], "objective_gradients": {"anchor": {}}},
                    "1": {"decoder_repeats": [{}]}}
        self.assertEqual(self.runner.diagnostic_measurement_counts(branches),
            {"decoder_vjp_repeats": 3, "denoiser_vjp_repeats": 1, "objective_gradient_decompositions": 1})

    def test_pinned_input_validation_and_case_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "results/milestone2/pilot_a7a01624017344a5e44d"
            inputs = reference / "inputs/official_899_start8_seed0"
            inputs.mkdir(parents=True)
            np.savez(inputs / "inputs.npz", initial=np.zeros(1))
            digest = self.runner.sha(inputs / "inputs.npz")
            (inputs / "provenance.json").write_text(json.dumps({"inputs_sha256": digest,
                "case": {"case_id": "official_899_start8", "selected_view": 1}}))
            (reference / "run.json").write_text(json.dumps({"status": "completed", "frozen_state_unchanged": True}))
            config = {"active_phase": 2, "split": "dev", "case_id": "official_899_start8", "seed": 0,
                "reference_campaign": reference.name, "reference_inputs_sha256": digest, "step": 30,
                "repeats": 3, "soft_budget_seconds": 1000, "gpu_walltime_hours": 1 / 3}
            with patch.object(self.runner, "ROOT", root):
                result = self.runner.plan(config)
                self.assertFalse(result["holdout_consumed"])
                for change in ({"split": "test"}, {"step": 45}, {"seed": 1}, {"soft_budget_seconds": 1100},
                    {"gpu_walltime_hours": .5}, {"reference_inputs_sha256": "wrong"}):
                    with self.assertRaises(ValueError): self.runner.plan({**config, **change})
                (inputs / "inputs.npz").write_bytes(b"changed")
                with self.assertRaises(ValueError): self.runner.plan(config)

    def test_launch_rejects_missing_or_changed_source_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / "src").mkdir(); (root / "scripts").mkdir()
            code = root / "src/example.py"; code.write_text("x = 1\n")
            config = root / "config.yaml"; config.write_text("active_phase: 2\n")
            with patch.object(self.runner, "ROOT", root), patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(RuntimeError): self.runner.verify_launch_snapshot(config)
                os.environ["DIAGNOSTIC_EXPECTED_SOURCE_DIGEST"] = self.runner.source_digest(root)
                os.environ["DIAGNOSTIC_EXPECTED_CONFIG_SHA256"] = self.runner.sha(config)
                self.runner.verify_launch_snapshot(config)
                code.write_text("x = 2\n")
                with self.assertRaises(RuntimeError): self.runner.verify_launch_snapshot(config)
                os.environ["DIAGNOSTIC_EXPECTED_SOURCE_DIGEST"] = self.runner.source_digest(root)
                config.write_text("active_phase: 3\n")
                with self.assertRaises(RuntimeError): self.runner.verify_launch_snapshot(config)

    def test_strict_environment_is_set_before_cuda_and_rejects_conflict(self):
        config = {"numerical_mode": "strict_deterministic", "cublas_workspace_config": ":4096:8"}
        with patch.dict(os.environ, {}, clear=True), patch.object(torch.cuda, "is_initialized", return_value=False):
            self.assertEqual(self.runner.configure_launch_environment(config), "strict_deterministic")
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            with self.assertRaises(ValueError): self.runner.configure_launch_environment(config)
        with patch.dict(os.environ, {}, clear=True), patch.object(torch.cuda, "is_initialized", return_value=True):
            with self.assertRaises(RuntimeError): self.runner.configure_launch_environment(config)


if __name__ == "__main__":
    unittest.main()
