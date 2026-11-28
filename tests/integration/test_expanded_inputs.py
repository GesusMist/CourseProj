"""Input-only expansion safeguards: no synthetic factual targets or future leaks."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prepare_expanded_cases", ROOT / "scripts/prepare_expanded_cases.py")
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)


class InitialOnlyStates:
    def __getitem__(self, key):
        if key != 0:
            raise AssertionError("Exploratory control accessed a future state")
        return [.46, .02, .44, 3.0, .02, .01, 0.0]


class ExpandedInputTests(unittest.TestCase):
    def setUp(self):
        self.lo = np.asarray([0., -1., 0., -3.2, -3.2, -3.2, 0.])
        self.hi = np.asarray([1., 1., 1., 3.2, 3.2, 3.2, 1.])

    def test_synthetic_control_reads_initial_state_only_and_is_opposite(self):
        value = prepare.make_actions({"states": InitialOnlyStates()}, 0, "opposite_native_x", self.lo, self.hi)
        a, b = np.asarray(value["requested_a"]), np.asarray(value["requested_b"])
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_allclose(a[:, 0] - a[0, 0], -(b[:, 0] - b[0, 0]), atol=1e-15)
        np.testing.assert_allclose(a[-1, 0] - a[0, 0], .03)
        np.testing.assert_array_equal(a[:, 1:], b[:, 1:])
        self.assertFalse(value["calibrated_action_guidance_validated"])

    def test_wrapped_replay_is_rejected(self):
        states = np.tile([.46, .02, .44, 3.0, .02, .01, 0.], (5, 1))
        states[2:, 3] = -3.0
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            prepare.make_actions({"states": states.tolist()}, 0, "replay_hold", self.lo, self.hi)

    def test_clipped_opposite_control_is_rejected(self):
        states = [[.99, .02, .44, 3.0, .02, .01, 0.]]
        with self.assertRaisesRegex(ValueError, "clipping"):
            prepare.make_actions({"states": states}, 0, "opposite_native_x", self.lo, self.hi)

    def test_masks_exclude_boundary_and_have_useful_coverage(self):
        mask = prepare.mask_from_polygon(prepare.NEW_REGION[1])
        self.assertEqual(mask.shape, (192, 320))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertGreater(mask.mean(), .01)
        self.assertEqual(mask[20, 5], 0)
        self.assertEqual(mask[24, 9], 1)

    def test_real_prepared_cohorts_preserve_scope_and_sources(self):
        self.assertEqual(prepare.verify()["cases"], 12)
        original = json.loads((ROOT / "annotations/expanded_review/cohort.json").read_text())
        exploratory = json.loads((ROOT / "annotations/exploratory_initials/cohort.json").read_text())
        self.assertEqual(len(original["cases"]), 7)
        self.assertEqual(len(exploratory["cases"]), 5)
        self.assertEqual(len({x["scene_id"] for x in exploratory["cases"]}), 1)
        for case in original["cases"]:
            self.assertTrue(case["factual_reference_validated"])
            self.assertEqual(case["action_family"], "replay_hold")
            self.assertEqual(case["nominal_source_fps"], 5.)
            self.assertEqual(len(case["prediction_indices"]), 5)
            self.assertTrue(case["parent_human_task_ids"])
            self.assertFalse(case["parent_human_review_applies_to_current_window"])
        for case in exploratory["cases"]:
            self.assertFalse(case["factual_reference_validated"])
            self.assertEqual(case["start_idx"], 0)
            self.assertEqual(case["factual_reference_indices"], [])
            self.assertIsNone(case["prediction_indices"])
            self.assertEqual(case["action_family"], "opposite_native_x")
            self.assertEqual(case["nominal_source_fps"], 4.)
            self.assertEqual({x["processed_frame_index"] for x in case["allowed_observed_history"]}, {0})
            self.assertTrue(case["episode_id"].startswith("00"))
            self.assertFalse(case["human_reviewed"])
        with self.assertRaises(FileExistsError):
            prepare.prepare()


if __name__ == "__main__":
    unittest.main()
