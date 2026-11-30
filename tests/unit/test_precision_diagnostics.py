"""Scientific invariants for the bounded native-precision diagnostic, CPU only."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from causal_guidance.diagnostics.guidance import denoiser_vjp, tensor_fingerprint
from causal_guidance.diagnostics.precision import (load_artifact, fp32_sum,
    residual_decomposition, accumulation_comparison, one_step_response)


class PrecisionAlgebra(unittest.TestCase):
    def test_residual_partition_uses_common_fp64_reference_and_records_cancellation(self):
        anchor = torch.tensor([1., 2.]); pair = torch.tensor([3., -1.])
        summed = torch.tensor([5., 1.]); combined = torch.tensor([4.5, 1.])
        summary, saved = residual_decomposition(combined, summed, anchor, pair)
        self.assertEqual(summary['closure_max_abs'], 0.)
        self.assertEqual(summary['upstream_response_cosine'], -1.)
        self.assertAlmostEqual(summary['total_over_sum_component_norms'], 1 / 3)
        self.assertEqual(summary['reference_l2'], float(torch.tensor([4., 1.]).double().norm()))
        for name in ('total', 'upstream_input', 'response_additivity'):
            self.assertAlmostEqual(summary['components'][name]['relative_to_separate_fp64_sum'],
                summary['components'][name]['l2'] / summary['reference_l2'])
        self.assertTrue(torch.equal(saved['total_residual_fp64'], saved['upstream_input_residual_fp64'] + saved['response_additivity_residual_fp64']))
        self.assertTrue(all(value.dtype == torch.float64 for value in saved.values()))

    def test_fp32_sum_rounding_is_visible_and_nonfinite_inputs_rejected(self):
        anchor, pair = torch.tensor([1.]), torch.tensor([2. ** -25])
        native = fp32_sum(anchor, pair)
        self.assertEqual(float(native), 1.)
        summary, _ = residual_decomposition(native, native, anchor, pair)
        self.assertEqual(summary['components']['upstream_input']['l2'], 0.)
        self.assertGreater(summary['native_output_sum_vs_fp64_sum']['max_abs'], 0.)
        self.assertGreater(summary['components']['response_additivity']['l2'], 0.)
        with self.assertRaises(ValueError): fp32_sum(anchor.bfloat16(), pair)
        with self.assertRaises(ValueError): fp32_sum(anchor, torch.ones(2))
        with self.assertRaises(FloatingPointError): residual_decomposition(torch.tensor([float('nan')]), native, anchor, pair)
        zeros, _ = residual_decomposition(torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1))
        self.assertIsNone(zeros['components']['total']['relative_to_separate_fp64_sum'])
        self.assertIsNone(zeros['upstream_response_cosine'])

    def test_native_vjp_repetition_and_linear_fp32_control(self):
        sample = torch.tensor([.2, -.3, .5])
        anchor, pair = torch.tensor([.3, -.1, .7]), torch.tensor([-.2, .2, .1])
        def forward(x): return x * 2.
        gradients = [anchor, pair, fp32_sum(anchor, pair)]
        terms = [denoiser_vjp(forward, sample, g, .8) for g in gradients]
        repeated = denoiser_vjp(forward, sample, gradients[-1], .8)
        for key in repeated: self.assertTrue(torch.equal(repeated[key], terms[-1][key]))
        summary, _ = residual_decomposition(terms[-1]['latent_gradient'], repeated['latent_gradient'], terms[0]['latent_gradient'], terms[1]['latent_gradient'])
        self.assertEqual(summary['components']['upstream_input']['l2'], 0.)
        self.assertLess(summary['components']['response_additivity']['relative_to_separate_fp64_sum'], 1e-6)

    def test_higher_precision_final_addition_retains_native_rounding_evidence(self):
        direct = torch.tensor([1., 2.], dtype=torch.bfloat16)
        model = torch.tensor([.003, -1.99], dtype=torch.bfloat16)
        terms = {'direct_gradient': direct, 'model_gradient': model, 'latent_gradient': (direct + model).float()}
        result = accumulation_comparison(terms)
        self.assertTrue(result['native_sum_reconstructs_total'])
        self.assertGreater(result['fp64_sum_vs_native']['max_abs'], 0.)
        self.assertEqual(result['fp64_sum_vs_fp32_addition']['max_abs'], 0.)
        terms['latent_gradient'] = torch.zeros(2)
        with self.assertRaises(ValueError): accumulation_comparison(terms)

    def test_pinned_artifact_rejects_native_dtype_hash_and_path_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.pt'; value = torch.tensor([.1, .3], dtype=torch.bfloat16)
            torch.save({'g': value}, path)
            entry = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'tensors': {'g': tensor_fingerprint(value)}}
            self.assertTrue(torch.equal(load_artifact(directory, entry)['g'], value))
            with self.assertRaises(ValueError): load_artifact(directory, {**entry, 'path': '../data.pt'})
            torch.save({'g': value.float()}, path)
            with self.assertRaises(ValueError): load_artifact(directory, entry)
            entry['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaises(ValueError): load_artifact(directory, entry)

    def test_clone_response_uses_realized_delta_and_separates_total_predictions(self):
        sample = torch.ones(3, dtype=torch.bfloat16); original = sample.clone()
        anchor, pair = torch.ones(3), torch.ones(3) * 2
        combined = torch.ones(3) * 4  # deliberately nonadditive numerical derivative
        before = {'anchor': 3., 'pair': 6., 'total': 9.}
        calls = []
        def evaluate(updated):
            calls.append(updated)
            energy = float(updated.float().square().sum())
            return {'anchor': energy, 'pair': 2*energy, 'total': 3*energy}, {'decoded': updated.float()}
        result, tensors = one_step_response(sample, combined, evaluate, before, anchor, pair, combined)
        self.assertTrue(torch.equal(sample, original)); self.assertEqual(len(calls), 1)
        delta = tensors['updated_latent'].float() - sample.float()
        self.assertTrue(torch.equal(delta, tensors['realized_delta_fp32']))
        projection = result['first_order_predicted_changes']
        self.assertEqual(projection['total_from_separate_gradients'], float(((anchor+pair).double()*delta.double()).sum()))
        self.assertEqual(projection['total_from_combined_gradient'], float((combined.double()*delta.double()).sum()))
        self.assertFalse(result['sampler_update_applied'])
        self.assertLessEqual(result['correction']['realized_delta_rms'], result['correction']['trust_bound'] * (1+1e-6))
        self.assertEqual(result['losses']['total']['actual_change'], result['losses']['total']['after'] - 9.)


class PrecisionPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location('precision_runner_test', root/'scripts/diagnose_precision.py')
        cls.runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.runner)
        cls.config = yaml.safe_load((root/'configs/milestone2/precision_diagnostic_20261128.yaml').read_text())

    def test_policy_is_bounded_and_requires_native_precision_and_exact_case(self):
        self.runner.validate_config(self.config)
        for change in ({'split':'test'}, {'step':45}, {'case_id':'other'}, {'seed':1},
                       {'budget_policy':'unknown'}, {'phase2_gpu_hours_cap':15.}, {'host_memory':'48G'},
                       {'soft_budget_seconds':1501}, {'gpu_walltime_hours':.51}, {'gpu_walltime_hours':.4},
                       {'network_precision':'float32'}, {'sum_repeats':3}, {'response_step_size':.01},
                       {'response_probe':False}, {'reference_strict_run_sha256':'wrong'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.runner.validate_config({**self.config, **change})

    def test_plan_verifies_reference_completion_and_artifact_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); run = root/'results/milestone2'/self.runner.REFERENCE_RUN; run.mkdir(parents=True)
            artifact = run/'state.pt'; artifact.write_bytes(b'synthetic manifest fixture')
            entry = {'path':artifact.name, 'sha256':self.runner.sha(artifact), 'tensors':{}}
            branch = {'status':'completed', 'current_latent_unchanged':True, 'scheduler_step_index':30,
                'decoder_repeats':[entry], 'denoiser_repeats':[entry],
                'objective_gradients':{name:entry for name in ('anchor','pair')},
                'cotangents':{name:entry for name in ('combined','anchor','pair')}}
            record = {'run_id':run.name, 'status':'completed', 'frozen_state_unchanged':True,
                'sources_unchanged':True, 'config':self.config, 'state_snapshot':entry, 'branches':{'0':branch,'1':branch}}
            path = run/'run.json'; path.write_text(json.dumps(record)); digest=self.runner.sha(path)
            config={**self.config,'reference_strict_run_sha256':digest}
            with patch.object(self.runner,'ROOT',root), patch.object(self.runner,'REFERENCE_RUN_SHA256',digest), patch.object(self.runner,'reference_plan',return_value={'holdout_consumed':False}):
                self.assertEqual(self.runner.plan(config)['denoiser_vjp_measurements_planned'],10)
                artifact.write_bytes(b'changed')
                with self.assertRaises(ValueError): self.runner.plan(config)
                artifact.write_bytes(b'synthetic manifest fixture')
                path.write_text(json.dumps({**record,'status':'running'}))
                with self.assertRaises(ValueError): self.runner.plan(config)
                changed=self.runner.sha(path)
                with patch.object(self.runner,'REFERENCE_RUN_SHA256',changed):
                    with self.assertRaises(ValueError): self.runner.plan({**config,'reference_strict_run_sha256':changed})


if __name__ == '__main__':
    unittest.main()
