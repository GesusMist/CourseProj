"""Atlas provenance/rendering checks; synthetic fixtures are not model evidence."""
import importlib.util
import json
import hashlib
import io
import tarfile
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2] / 'scripts/build_case_atlas.py'
spec = importlib.util.spec_from_file_location('case_atlas', SCRIPT)
atlas = importlib.util.module_from_spec(spec)
spec.loader.exec_module(atlas)


class CaseAtlasContracts(unittest.TestCase):
    def test_campaign_and_strength_do_not_collide(self):
        metadata = {'case_id': 'same_case', 'seed': 0, 'method': 'M2', 'settings': {'step_size': .001}}
        original = atlas.pair_identity('baseline', metadata)
        added_campaign = atlas.pair_identity('sensitivity', metadata)
        weaker = atlas.pair_identity('baseline', {**metadata, 'settings': {'step_size': .0001}})
        self.assertEqual(len({atlas.digest(x) for x in (original, added_campaign, weaker)}), 3)
        other_method = atlas.pair_identity('baseline', {**metadata, 'method': 'B_anchor'})
        self.assertEqual(atlas.group_identity(original), atlas.group_identity(other_method))

    def test_snapshot_policy_cannot_inherit_factual_or_human_claim(self):
        policy = atlas.review_and_source(
            {'factual_reference_validated': False, 'input_review_type': 'assistant_input_only',
             'nominal_source_fps': 4.0, 'branch_labels': {'a': 'positive native x', 'b': 'negative native x'}},
            {'factual_reference_validated': True, 'input_review_type': 'human_reviewed'}, {})
        self.assertFalse(policy['factual_reference_validated'])
        self.assertFalse(policy['physical_timing_verified'])
        self.assertEqual(policy['input_review_type'], 'assistant_input_only')
        self.assertEqual(policy['branch_labels']['b'], 'negative native x')
        unknown = atlas.review_and_source({'nominal_source_fps': 4.}, {}, {})
        self.assertFalse(unknown['factual_reference_validated'])
        self.assertEqual(unknown['branch_labels'], {'a': 'Branch A', 'b': 'Branch B'})

    def test_unverified_reference_is_not_displayed_even_when_array_exists(self):
        initial = np.zeros((3, 3, 12, 12), dtype=np.float32)
        arrays = {'initial': initial, 'factual_reference': np.ones((3, 5, 3, 12, 12), dtype=np.float32)}
        rows = atlas.source_rows(arrays, 0, {'factual_reference_validated': False})
        self.assertEqual([row[2] for row in rows], ['input'])
        with self.assertRaisesRegex(ValueError, 'differs'):
            atlas.source_rows(arrays, 0, {'factual_reference_validated': True})
        arrays['factual_reference'][:, 0] = initial
        rows = atlas.source_rows(arrays, 0, {'factual_reference_validated': True})
        self.assertEqual([row[2] for row in rows], ['input', 'factual'])

    def test_input_contour_does_not_mutate_original_or_generated_pixels(self):
        initial = np.full((3, 12, 12), .4, dtype=np.float32)
        original = initial.copy()
        mask = np.zeros((12, 12), dtype=bool)
        mask[2:10, 2:10] = True
        display = np.asarray(atlas.input_with_contour(initial, mask))
        self.assertTrue(np.array_equal(initial, original))
        self.assertTrue(np.array_equal(display[2, 2], [0, 255, 0]))
        self.assertTrue(np.array_equal(np.asarray(atlas.rgb_image(initial)), np.full((12, 12, 3), 102)))

    def test_saved_video_hash_and_path_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            video = folder / 'a_view0.mp4'
            video.write_bytes(b'synthetic artifact integrity fixture')
            metadata = {'artifacts': [{'path': video.name, 'sha256': atlas.file_hash(video)}]}
            self.assertEqual(atlas.checked_artifact(folder, metadata, video.name), video)
            video.write_bytes(b'changed fixture')
            with self.assertRaisesRegex(ValueError, 'mismatched'):
                atlas.checked_artifact(folder, metadata, video.name)
            with self.assertRaisesRegex(ValueError, 'escapes'):
                atlas.checked_artifact(folder, metadata, '../outside.mp4')

    def test_embedded_labels_cannot_close_script_tag(self):
        attack = '</script><script>alert(1)</script>'
        page = atlas.html_page({'title': attack, 'groups': [], 'campaigns': [], 'counts': {}})
        self.assertNotIn('<title>' + attack, page)
        self.assertIn('\\u003c/script>', page)
        self.assertEqual(page.count('<script>'), 1)

    def test_review_provenance_is_bound_to_the_executed_cohort(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            case = {'case_id': 'case', 'input_review_type': 'assistant_input_only'}
            payload = json.dumps({'cases': [case]}).encode()
            member = 'annotations/cohort.json'
            with tarfile.open(run / 'source_snapshot.tar.gz', 'w:gz') as archive:
                info = tarfile.TarInfo(member)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            record = {'config': {'cohort': member}, 'cohort_sha256': hashlib.sha256(payload).hexdigest()}
            cases, provenance = atlas.archived_cohort(run, record)
            folder = run / 'inputs/case_seed0'
            folder.mkdir(parents=True)
            path = folder / 'provenance.json'
            path.write_text(json.dumps({'case': case}))
            actual, _ = atlas.load_case(run, 'case', 0, {}, cases)
            self.assertEqual(actual['input_review_type'], 'assistant_input_only')
            path.write_text(json.dumps({'case': {**case, 'input_review_type': 'human_reviewed'}}))
            with self.assertRaisesRegex(ValueError, 'archived cohort'):
                atlas.load_case(run, 'case', 0, {}, cases)
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                atlas.archived_cohort(run, {**record, 'cohort_sha256': '0' * 64})

    def test_metric_summary_cannot_mix_runs_or_duplicate_matched_units(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            summary = base / 'summary.json'
            row = {'case_id': 'case', 'seed': 0, 'method': 'M2', 'analysis_status': 'valid'}
            campaign = {'analysis_summary': str(summary)}
            summary.write_text(json.dumps({'source_runs': str(base / 'other'), 'rows': [row]}))
            with self.assertRaisesRegex(ValueError, 'different campaign'):
                atlas.metric_lookup(campaign, base)
            summary.write_text(json.dumps({'source_runs': str(base), 'rows': [row, row]}))
            with self.assertRaisesRegex(ValueError, 'repeats a valid'):
                atlas.metric_lookup(campaign, base)
            summary.write_text(json.dumps({'source_runs': str(base), 'rows': [row]}))
            rows, _, provenance = atlas.metric_lookup(campaign, base)
            self.assertEqual(len(rows), 1)
            self.assertEqual(provenance['sha256'], atlas.file_hash(summary))

    def test_source_contract_distinguishes_snapshot_from_recorded_replay(self):
        snapshot = {'source_role': 'official_new_setup_initial_snapshot',
                    'factual_reference_validated': False, 'action_family': 'opposite_native_x',
                    'translation_magnitude_m': .03,
                    'branch_labels': {'a': 'positive native x', 'b': 'negative native x'},
                    'nominal_source_fps': 4., 'physical_timing_verified': False}
        self.assertNotEqual(atlas.source_contract(snapshot), atlas.source_contract({}))
        with self.assertRaisesRegex(ValueError, 'factual replay'):
            atlas.source_contract({**snapshot, 'factual_reference_validated': True})

    def test_presentation_selection_cannot_silently_relabel_a_unit(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            items = [{'unit_id': 'missing', 'view': 0, 'rationale': 'fixture'} for _ in range(5)]
            with self.assertRaisesRegex(ValueError, 'existing composite unit'):
                atlas.presentation_pages({'groups': []}, {'selections': items}, output)
            with self.assertRaisesRegex(ValueError, '5--7'):
                atlas.presentation_pages({'groups': []}, {'selections': []}, output)
            self.assertEqual(list(output.iterdir()), [])

    def test_atlas_refuses_synthetic_campaign_before_rendering(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            run = base / 'run'
            run.mkdir()
            (run / 'run.json').write_text(json.dumps({'evidence_type': 'synthetic_test_only'}))
            manifest = base / 'campaigns.json'
            manifest.write_text(json.dumps({'campaigns': [{'campaign_id': 'fixture', 'run_path': str(run)}]}))
            with self.assertRaisesRegex(ValueError, 'synthetic'):
                atlas.build(manifest, base / 'atlas')
            self.assertFalse((base / 'atlas').exists())


if __name__ == '__main__':
    unittest.main()
