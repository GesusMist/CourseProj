"""Post-selection source-mask diagnostics, with no generated or future snapshot data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("audit_factual_masks", ROOT / "scripts/audit_factual_masks.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class FactualMaskTests(unittest.TestCase):
    def test_exact_uint8_metric_excludes_current_and_outside_mask(self):
        frames = np.full((5, 8, 9, 3), 100, np.uint8)
        mask = np.zeros((8, 9), np.uint8)
        mask[:, :3] = 1
        for slot, change in enumerate([-10, 20, -30, 40], 1):
            frames[slot, :, :3] = 100 + change
            frames[slot, :, 3:] = 255
        result = audit.source_mask_l1(frames, mask)
        np.testing.assert_allclose(result['per_slot_source_l1_rgb01'], np.array([10, 20, 30, 40]) / 255, rtol=0, atol=1e-15)
        self.assertAlmostEqual(result['mean_source_l1_rgb01'], 25 / 255)
        self.assertEqual(result['masked_pixel_count'], 24)
        self.assertEqual(result['future_slots'], [1, 2, 3, 4])

    def test_bad_mask_or_nonoriginal_pixels_are_rejected(self):
        frames = np.zeros((5, 8, 9, 3), np.uint8)
        with self.assertRaises(ValueError):
            audit.source_mask_l1(frames, np.zeros((8, 9)))
        with self.assertRaises(ValueError):
            audit.source_mask_l1(frames, np.full((8, 9), .5))
        with self.assertRaises(ValueError):
            audit.source_mask_l1(frames.astype(float), np.ones((8, 9)))

    def test_seeds_methods_deduplicate_without_imputing_snapshot_scores(self):
        case = {'case_id': 'recorded', 'episode_id': 'one', 'start_idx': 0, 'selected_view': 0,
                'scene_id': 'scene', 'mask_sha256': 'a' * 64}
        contract = {'factual_reference_validated': True, 'source_role': 'recorded_droid_trajectory', 'action_family': 'replay_hold'}
        source = np.zeros((5, 192, 320, 3), np.uint8)
        source[1:] = 10
        mask = np.ones((192, 320), np.uint8)
        records = {}
        for seed in range(2):
            for method in ('M0', 'M2'):
                audit.add_unique(records, audit.measured_record(case, contract, source, mask, {'seed': seed, 'method': method}))
        snapshot = dict(case, case_id='snapshot', episode_id='0001')
        ineligible = dict(contract, factual_reference_validated=False, source_role='official_new_setup_initial_snapshot', action_family='opposite_native_x')
        audit.add_unique(records, audit.measured_record(snapshot, ineligible, source[:1], mask, {'cohort': 'snapshot'}))
        result = audit.summarize(records)
        self.assertEqual(result['unique_case_source_mask_units'], 2)
        self.assertEqual(result['scored_units'], 1)
        self.assertEqual(result['unavailable_units'], 1)
        self.assertAlmostEqual(result['case_equal_weight_mean_source_l1_rgb01'], 10 / 255)
        row = next(r for r in result['rows'] if r['status'] == 'unavailable')
        self.assertIsNone(row['per_slot_source_l1_rgb01'])
        self.assertIsNone(row['mean_source_l1_rgb01'])
        self.assertEqual(len(next(r for r in result['rows'] if r['status'] == 'scored')['origins']), 4)

    def test_unavailable_cohort_uses_only_initial_png_and_refuses_promotion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.fromarray(np.zeros((192, 320, 3), np.uint8)).save(root / 'initial.png')
            mask = np.zeros((192, 320), np.uint8); mask[20:100, 5:40] = 1
            np.save(root / 'mask.npy', mask)
            case = {'case_id': 'snapshot', 'episode_id': '0001', 'start_idx': 0, 'scene_id': 'shared_setup',
                    'source_role': 'official_new_setup_initial_snapshot', 'factual_reference_validated': False,
                    'action_family': 'opposite_native_x', 'translation_magnitude_m': .03,
                    'branch_labels': {'a': 'positive native x', 'b': 'negative native x'},
                    'selected_view': 0, 'initial_image_paths': ['initial.png'] * 3,
                    'initial_image_sha256s': [audit.file_hash(root / 'initial.png')] * 3,
                    'mask_path': 'mask.npy', 'mask_sha256': audit.file_hash(root / 'mask.npy')}
            path = root / 'cohort.json'; path.write_text(json.dumps({'cases': [case]}))
            with mock.patch.object(audit, 'ROOT', root):
                records = {}; audit.audit_unavailable_cohort(path, records)
                self.assertEqual(next(iter(records.values()))['status'], 'unavailable')
                case['factual_reference_validated'] = True
                path.write_text(json.dumps({'cases': [case]}))
                with self.assertRaises(ValueError):
                    audit.audit_unavailable_cohort(path, {})


if __name__ == '__main__':
    unittest.main()
