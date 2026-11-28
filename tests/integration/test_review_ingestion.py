"""Synthetic contracts for lossless source review normalization and fixed masks."""
import copy
import importlib.util
from pathlib import Path
import unittest
import tempfile

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("import_review_test", ROOT / "scripts/import_review.py")
ingestion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingestion)


def task_fixture(task_id="official_1799_start23__view0", frame=23):
    return {"task_id": task_id, "review_status": "unreviewed", "reviewer": {"type": "human", "name_or_id": 0},
            "scene_identity_basis": "synthetic_test_only", "static_camera_confirmed": True,
            "static_camera_evidence": {"kind": "observed_history", "frame_indices": [0, 8],
                                       "reference": f"annotations/observed_prefix_sheets/{task_id}.png"},
            "allowed_observed_history": [{"processed_frame_index": 0}, {"processed_frame_index": frame}],
            "background": {"polygons_xy": [[1, 1], [8, 1], [8, 8], [1, 8]],
                           "source_rgb_sha256": "synthetic-pinned-source", "usage_status": "proposal_only"},
            "initial_gripper_landmark": {"xy": [4, 5], "definition": "synthetic landmark"}}


class ReviewIngestionContracts(unittest.TestCase):
    def test_normalization_preserves_original_and_measurements(self):
        task = task_fixture()
        before = copy.deepcopy(task)
        normalized, audit = ingestion.normalize_tasks([task], all_completed=True)
        self.assertEqual(task, before)
        actual = normalized[0]
        self.assertEqual(actual["reviewer"]["name_or_id"], "0")
        self.assertEqual(actual["background"]["polygons_xy"], [before["background"]["polygons_xy"]])
        self.assertEqual(actual["initial_gripper_landmark"], before["initial_gripper_landmark"])
        self.assertEqual(actual["background"]["source_rgb_sha256"], before["background"]["source_rgb_sha256"])
        self.assertEqual(actual["background"]["usage_status"], "proposal_only")
        self.assertEqual(actual["review_status"], "human_reviewed")
        self.assertEqual(actual["static_camera_evidence"]["frame_indices"], [0, 23])
        self.assertTrue(actual["static_camera_confirmed"])
        self.assertEqual(len(audit), 4)

    def test_completion_cannot_be_invented_without_user_attestation(self):
        normalized, _ = ingestion.normalize_tasks([task_fixture()])
        self.assertEqual(normalized[0]["review_status"], "unreviewed")
        self.assertEqual(normalized[0]["static_camera_evidence"]["frame_indices"], [0, 8])

    def test_ambiguous_geometry_requires_specific_user_clarification(self):
        task = task_fixture("official_18599_start14__view1", 14)
        task["background"]["polygons_xy"] = [[230, 0], [319, 191], [319, 191], [230, 191]]
        normalized, _ = ingestion.normalize_tasks([task], all_completed=True)
        self.assertEqual(normalized[0]["background"]["polygons_xy"][0][1], [319, 191])
        approved, audit = ingestion.normalize_tasks([task], all_completed=True, approved_18599_rectangle=True)
        self.assertEqual(approved[0]["background"]["polygons_xy"], [[[230, 0], [319, 0], [319, 191], [230, 191]]])
        self.assertTrue(any("explicitly clarified" in record["reason"] for record in audit))
        task["background"]["polygons_xy"][1] = [300, 100]
        with self.assertRaisesRegex(ValueError, "does not match"):
            ingestion.normalize_tasks([task], approved_18599_rectangle=True)

    def test_unknown_evidence_reference_is_not_silently_rewritten(self):
        task = task_fixture()
        task["static_camera_evidence"]["reference"] = "unknown_source.png"
        actual, _ = ingestion.normalize_tasks([task], all_completed=True)
        self.assertEqual(actual[0]["static_camera_evidence"], task["static_camera_evidence"])

    def test_subset_and_erosion_are_exact_and_never_expand_human_region(self):
        import numpy as np
        human = [[[1, 1], [18, 1], [18, 18], [1, 18]]]
        selection = [[3, 3], [12, 3], [12, 12], [3, 12]]
        actual = ingestion.conservative_mask(human, selection, [20, 20], erosion_pixels=2)
        expected = np.zeros((20, 20), dtype=np.uint8)
        expected[5:11, 5:11] = 1
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.uint8)
        with self.assertRaisesRegex(ValueError, "entirely inside"):
            ingestion.conservative_mask(human, [[0, 0], [10, 0], [10, 10], [0, 10]], [20, 20])

    def test_negligible_mask_cannot_satisfy_measurement_gate(self):
        human = [[[0, 0], [99, 0], [99, 99], [0, 99]]]
        with self.assertRaisesRegex(ValueError, "negligible"):
            ingestion.conservative_mask(human, [[3, 3], [8, 3], [8, 8], [3, 8]], [100, 100], erosion_pixels=2)

    def test_frozen_mask_reuse_rejects_silent_geometry_changes(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixed.npy"
            mask = np.zeros((10, 10), dtype=np.uint8)
            mask[2:8, 2:8] = 1
            ingestion.save_fixed_mask(path, mask)
            original = path.read_bytes()
            ingestion.save_fixed_mask(path, mask.copy())
            self.assertEqual(path.read_bytes(), original)
            modified = mask.copy()
            modified[0, 0] = 1
            with self.assertRaisesRegex(ValueError, "fixed mask differs"):
                ingestion.save_fixed_mask(path, modified)
            self.assertEqual(path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
