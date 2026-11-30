"""Focused CPU fixtures for strict rollout scope, exact caching, and controls."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('strict_pilot_runner', ROOT / 'scripts/run_strict_pilot.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class StrictPilotControls(unittest.TestCase):
    def config(self, role='sentinel'):
        return yaml.safe_load((ROOT / f'configs/milestone2/strict_{role}_20261128.yaml').read_text())

    def test_configs_preserve_scientific_settings_and_separate_control(self):
        for role in runner.ROLES:
            self.assertEqual(runner.validate_configuration(self.config(role)), role)
        first, second = self.config(), self.config('process_repeat')
        self.assertEqual({key for key in first if first[key] != second[key]},
                         {'control_role', 'submission_preflight_path'})
        zero = self.config('zero_pair')
        self.assertGreater(zero['guidance']['step_size'], 0)
        self.assertGreater(zero['guidance']['anchor_weight'], 0)
        self.assertEqual(zero['guidance']['pair_weight'], 0)

    def test_scope_settings_order_and_resource_bounds_fail_closed(self):
        original = self.config()
        changes = ({'split': 'test'}, {'case_ids': ['another']}, {'seeds': [False]},
            {'methods': ['B_anchor', 'M0', 'M2']}, {'reference_inputs_sha256': 'changed'},
            {'numerical_mode': 'historical_defaults'}, {'cublas_workspace_config': ':16:8'},
            {'gpu_walltime_hours': .51}, {'gpu_walltime_hours': .4}, {'soft_budget_seconds': 1501},
            {'soft_budget_seconds': float('nan')}, {'phase2_gpu_hours_cap': 100},
            {'cleanup_reserve_seconds': 0}, {'host_memory': '48G'},
            {'submission_preflight_path': 'docs/environment/old.json'})
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                runner.validate_configuration({**original, **change})
        altered = copy.deepcopy(original)
        altered['guidance']['pair_weight'] = .25
        with self.assertRaises(ValueError):
            runner.validate_configuration(altered)

    def cached_fixture(self, root):
        unit = root / 'reference/inputs' / (runner.CASE + '_seed0')
        unit.mkdir(parents=True)
        case = {'case_id': runner.CASE, 'selected_view': 1, 'mask_path': 'mask.npy'}
        np.save(root / 'mask.npy', np.ones((2, 2), dtype=np.uint8))
        case['mask_sha256'] = runner.sha(root / 'mask.npy')
        arrays = dict(condition_latents=np.array([.5, 1.], dtype=np.float32),
            history_latents=np.array([.5, 1.], dtype=np.float32), raw_noise=np.array([-1., 2.], dtype=np.float32),
            initial=np.zeros((1,), dtype=np.float32), mask=np.ones((2, 2), dtype=bool),
            replay_requested_poses=np.array([[0., 1.]]), hold_requested_poses=np.array([[0., 0.]]),
            replay_effective_poses=np.array([[0., 1.]]), hold_effective_poses=np.array([[0., 0.]]))
        np.savez(unit / 'inputs.npz', **arrays)
        provenance = dict(case=case, encoding_seed=123, noise_seed=456,
                          original_instruction='fixture', inputs_sha256=runner.sha(unit / 'inputs.npz'))
        (unit / 'provenance.json').write_text(json.dumps(provenance))
        agent = SimpleNamespace(device='cpu', dtype=torch.bfloat16, state_p01=None, state_p99=None,
                                normalize_bound=lambda values, *_: values.copy())
        specification = {'inputs': str(unit), 'reference': str(root / 'reference')}
        return unit, arrays, agent, specification

    def test_cache_copy_restores_exact_values_without_encoding_or_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            unit, arrays, agent, specification = self.cached_fixture(root)
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'INPUT_SHA', runner.sha(unit / 'inputs.npz')), \
                 patch.object(runner, 'PROVENANCE_SHA', runner.sha(unit / 'provenance.json')), \
                 patch('validate_pilot_artifacts.verify_inputs', return_value=(arrays, {'fixture': 'hash'})), \
                 patch.object(torch, 'randn', side_effect=AssertionError('Must reuse cached noise')):
                restored, _ = runner.prepare_cached_inputs(agent, specification, root / 'output')
            self.assertTrue(torch.equal(restored['noise'].float(), torch.from_numpy(arrays['raw_noise'])))
            self.assertEqual((root / 'output/inputs.npz').read_bytes(), (unit / 'inputs.npz').read_bytes())
            provenance = json.loads((root / 'output/provenance.json').read_text())
            self.assertFalse(provenance['observation_reencoded'])
            self.assertFalse(provenance['noise_resampled'])

    def test_cache_rejects_changed_archive_lossy_cast_and_action_mapping(self):
        for problem in ('archive', 'cast', 'actions'):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                unit, arrays, agent, specification = self.cached_fixture(root)
                expected_input = runner.sha(unit / 'inputs.npz')
                if problem == 'archive':
                    (unit / 'inputs.npz').write_bytes(b'changed')
                elif problem == 'cast':
                    arrays['raw_noise'][0] = .123456789
                else:
                    agent.normalize_bound = lambda values, *_: values + 1
                with patch.object(runner, 'ROOT', root), patch.object(runner, 'INPUT_SHA', expected_input), \
                     patch.object(runner, 'PROVENANCE_SHA', runner.sha(unit / 'provenance.json')), \
                     patch('validate_pilot_artifacts.verify_inputs', return_value=(arrays, {})), self.assertRaises(ValueError):
                    runner.prepare_cached_inputs(agent, specification, root / 'output')
                self.assertFalse((root / 'output').exists())

    def test_plan_rechecks_source_archive_before_model_work(self):
        config = self.config()
        with patch.object(runner, 'sha', return_value='changed'), self.assertRaisesRegex(ValueError, 'Pinned baseline'):
            runner.plan(config)

    def test_zero_pair_checks_arrays_gradients_and_scientific_records(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            left, right = root / 'anchor', root / 'pair'
            for folder, method, seconds in ((left, 'B_anchor', 1.), (right, 'M2', 2.)):
                folder.mkdir()
                np.savez(folder / 'arrays.npz', latents=np.array([.5], dtype=np.float32))
                np.savez(folder / 'gradient_evidence.npz', gradient=np.array([.25], dtype=np.float32))
                (folder / 'guidance_diagnostics.json').write_text(json.dumps(
                    dict(method=method, denoising_seconds=seconds, pair_weight=0., guidance_records=[{'loss': .1}])))
            self.assertTrue(runner.compare_zero_pair(left, right)['passed'])
            np.savez(right / 'gradient_evidence.npz', gradient=np.array([.5], dtype=np.float32))
            self.assertFalse(runner.compare_zero_pair(left, right)['passed'])

    def test_weight_policy_is_separate_and_matrix_is_prespecified(self):
        for role, weight in runner.WEIGHT_ROLES.items():
            config = self.config(role)
            self.assertEqual(runner.validate_configuration(config), role)
            self.assertEqual(config['case_ids'], runner.WEIGHT_CASES)
            self.assertEqual(config['seeds'], [0, 1])
            self.assertEqual(config['guidance']['pair_weight'], weight)
            for change in ({'case_ids': [runner.CASE]}, {'seeds': [0]},
                           {'budget_policy': runner.POLICY}, {'cache_manifest_sha256': 'changed'}):
                with self.subTest(role=role, change=change), self.assertRaises(ValueError):
                    runner.validate_configuration({**config, **change})
        for role in runner.ROLES:
            self.assertEqual(runner.validate_configuration(self.config(role)), role)

    def test_weight_plan_rejects_changed_manifest_before_array_loading(self):
        with patch.object(runner, 'sha', return_value='changed'), self.assertRaisesRegex(ValueError, 'cache manifest'):
            runner.plan(self.config('weight_baseline'))

    def test_source_guard_detects_modified_deleted_and_new_python_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'src').mkdir(); (root / 'scripts').mkdir()
            path = root / 'src/example.py'; path.write_text('x = 1\n')
            digest = runner.source_digest(root)
            manifest = {'src/example.py': runner.sha(path)}
            self.assertTrue(runner.executed_sources_unchanged(root, manifest, digest))
            extra = root / 'scripts/extra.py'; extra.write_text('y = 2\n')
            self.assertFalse(runner.executed_sources_unchanged(root, manifest, digest))
            extra.unlink(); path.write_text('x = 2\n')
            self.assertFalse(runner.executed_sources_unchanged(root, manifest, digest))
            path.unlink()
            self.assertFalse(runner.executed_sources_unchanged(root, manifest, digest))


if __name__ == '__main__':
    unittest.main()
