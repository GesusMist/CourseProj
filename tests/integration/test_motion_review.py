"""Measurement review integrity; synthetic responses are never model results."""
import copy
from pathlib import Path
import sys

import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from prepare_motion_review import CASES, empty_task, fixed_selection, validate_responses


def fixture():
    cohort = {'split': 'dev', 'held_out_test_used': False, 'cases': [
        {'case_id': name, 'selected_view': view, 'start_idx': start}
        for name, view, start in zip(CASES, (1, 0, 0), (8, 23, 14))]}
    selected = fixed_selection(cohort)
    return cohort, selected, {'schema_version': 1, 'usage': 'development_evaluation_only',
                              'tasks': [empty_task(s) for s in selected]}


class MotionReviewIntegrity(unittest.TestCase):
    def test_fixed_review_keeps_every_original_case_method_and_branch(self):
        _, selected, doc = fixture()
        assert len(selected) == 30
        for name in CASES:
            rows = [r for r in selected if r['case_id'] == name]
            assert len(rows) == 10
            assert sum(r['source_kind'] == 'observed_initial' for r in rows) == 1
            assert {r['slot'] for r in rows if r['array_key'] == 'factual_reference'} == {1, 2, 4}
            assert {(r['method'], r['array_key']) for r in rows if r['source_kind'].startswith('generated')} == {
                (m, 'generated_' + b) for m in ('M0', 'B_anchor', 'M2') for b in ('a', 'b')}
        assert validate_responses(doc, doc)['human_reviewed'] == 0
        assert validate_responses(doc, doc)['direction_scoring_validated'] is False
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            validate_responses(doc, doc, require_complete=True)


    def test_review_refuses_holdout_and_wrist(self):
        cohort, _, _ = fixture()
        cohort['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'development'):
            fixed_selection(cohort)
        cohort['split'] = 'dev'
        cohort['cases'][0]['selected_view'] = 2
        with self.assertRaisesRegex(ValueError, 'external'):
            fixed_selection(cohort)


    def test_review_does_not_promote_unreviewed_coordinates(self):
        _, _, doc = fixture()
        changed = copy.deepcopy(doc)
        changed['tasks'][0]['gripper_xy'] = [10, 20]
        with self.assertRaisesRegex(ValueError, 'empty labels'):
            validate_responses(changed, doc)


    def test_review_refuses_changed_identity_and_duplicate_tasks(self):
        _, _, doc = fixture()
        changed = copy.deepcopy(doc)
        changed['tasks'][0]['image_path'] = 'another_frame.png'
        with self.assertRaisesRegex(ValueError, 'source or identity'):
            validate_responses(changed, doc)
        changed = copy.deepcopy(doc)
        changed['tasks'][1] = copy.deepcopy(changed['tasks'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_responses(changed, doc)


    def test_visible_labels_need_human_provenance_bounds_and_uncertainty(self):
        _, _, doc = fixture()
        changed = copy.deepcopy(doc)
        row = changed['tasks'][0]
        row.update(review_status='human_reviewed', visibility='visible', multiple_grippers='single',
                   gripper_xy=[10, 20], uncertainty_radius_pixels=2, reviewer='synthetic_test_only',
                   reviewed_at='2026-11-27T00:00:00Z')
        assert validate_responses(changed, doc)['human_reviewed'] == 1
        row['gripper_xy'] = [320, 20]
        with self.assertRaisesRegex(ValueError, 'bounds'):
            validate_responses(changed, doc)
        row['gripper_xy'] = [10, 20]
        row['uncertainty_radius_pixels'] = 0
        with self.assertRaisesRegex(ValueError, 'uncertainty'):
            validate_responses(changed, doc)
        row['uncertainty_radius_pixels'] = 2
        row['reviewer'] = None
        with self.assertRaisesRegex(ValueError, 'reviewer identity'):
            validate_responses(changed, doc)


    def test_ambiguous_landmarks_cannot_invent_coordinates(self):
        _, _, doc = fixture()
        changed = copy.deepcopy(doc)
        row = changed['tasks'][0]
        row.update(review_status='human_reviewed', visibility='ambiguous', multiple_grippers='multiple',
                   reviewer='synthetic_test_only', reviewed_at='2026-11-27T00:00:00Z')
        assert validate_responses(changed, doc)['human_reviewed'] == 1
        row['gripper_xy'] = [10, 20]
        with self.assertRaisesRegex(ValueError, 'cannot carry coordinates'):
            validate_responses(changed, doc)


if __name__ == "__main__":
    unittest.main()
