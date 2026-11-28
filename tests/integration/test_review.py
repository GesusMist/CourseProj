"""synthetic_test_only: annotation provenance/geometry, no real human reviews."""
import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prepare_review", ROOT / "scripts/prepare_review.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def fixture(view=0):
    name = "wrist_left" if view == 2 else "exterior_1_left"
    candidate = {"case_id": "synthetic_only", "episode_id": "fixture", "observed_initial_index": 8,
        "observed_history_indices": [8], "native_history_conditioning_indices": [8] * 6, "image_size_hw": [10, 20],
        "videos": [{"view_index": view, "semantic_camera_name": name, "path": "not_a_real_video.mp4", "sha256": "a" * 64}]}
    frame = {"case_id": "synthetic_only", "view_index": view, "processed_frame_index": 8,
             "source_video_sha256": "a" * 64, "decoded_rgb_sha256": "b" * 64}
    initial = dict(review.source_for(candidate, frame), image_path="not_a_real_image.png", image_sha256="c" * 64)
    prefix = dict(initial, kind="observed_prefix", processed_frame_index=0, decoded_rgb_sha256="d" * 64,
                  image_path="not_a_real_prefix.png", image_sha256="e" * 64)
    frame["allowed_observed_history"] = [prefix, initial]
    task = review.make_task(candidate, frame, "not_a_real_image.png", "c" * 64)
    return task, candidate, frame


def completed_fixture(task):
    task = copy.deepcopy(task)
    task.update(scene_id="synthetic_scene", scene_identity_basis="synthetic_test_only",
        camera_id="synthetic_camera", static_camera_confirmed=False,
        review_status="human_reviewed", reviewer={"type": "human", "name_or_id": "synthetic_fixture_not_a_person"},
        reviewed_at="2026-10-01T12:00:00-05:00")
    task["background"].update(decision="unusable", polygons_xy=[], reason="synthetic_test_only")
    task["initial_gripper_landmark"].update(visibility="occluded", xy=None)
    return task


class ManualReviewContracts(unittest.TestCase):
    def test_templates_preserve_unknowns_and_do_not_promote_eligibility(self):
        task, candidate, frame = fixture()
        self.assertTrue(review.validate_task(task, candidate, frame, check_files=False))
        for key in ("scene_id", "camera_id", "static_camera_confirmed", "reviewed_at"):
            self.assertIsNone(task[key])
        self.assertIsNone(task["background"]["polygons_xy"])
        self.assertIsNone(task["initial_gripper_landmark"]["xy"])
        self.assertEqual(task["review_status"], "unreviewed")
        self.assertEqual(task["eligibility"], "pending")
        self.assertFalse(task["action_guidance_validated"])

    def test_claimed_human_review_requires_provenance_and_resolved_decisions(self):
        task, candidate, frame = fixture()
        task["review_status"] = "human_reviewed"
        with self.assertRaisesRegex(ValueError, "human reviewer"):
            review.validate_task(task, candidate, frame, check_files=False)
        task = completed_fixture(task)
        self.assertTrue(review.validate_task(task, candidate, frame, check_files=False))
        task["reviewer"]["type"] = "model"
        with self.assertRaisesRegex(ValueError, "human reviewer"):
            review.validate_task(task, candidate, frame, check_files=False)
        task = completed_fixture(task)
        task["reviewed_at"] = "2026-10-01T12:00:00"
        with self.assertRaisesRegex(ValueError, "timezone"):
            review.validate_task(task, candidate, frame, check_files=False)

    def test_future_frame_mask_and_changed_candidate_provenance_rejected(self):
        original, candidate, frame = fixture()
        for changes in ({"source_kind": "recorded_future"}, {"source_frame_index": 9}, {"source_rgb_sha256": "d" * 64}):
            task = copy.deepcopy(original)
            task["background"].update(changes)
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "pinned initial"):
                review.validate_task(task, candidate, frame, check_files=False)
        task = copy.deepcopy(original)
        task["source_frame"]["processed_frame_index"] = 9
        with self.assertRaisesRegex(ValueError, "provenance"):
            review.validate_task(task, candidate, frame, check_files=False)
        candidate["observed_initial_index"] = 9
        with self.assertRaisesRegex(ValueError, "observed initial"):
            review.validate_task(original, candidate, frame, check_files=False)

    def test_polygons_bounds_nonfinite_self_crossing_and_zero_area(self):
        self.assertEqual(review.validate_polygon([[1, 1], [5, 1], [5, 4], [1, 4]], [10, 20]), 12.)
        invalid = [[[1, 1], [20, 1], [5, 5]], [[1, 1], [float("nan"), 1], [5, 5]],
                   [[1, 1], [5, 5], [1, 5], [5, 1]], [[1, 1], [2, 2], [3, 3]],
                   [[1, 1], [5, 1], [1, 1]]]
        for polygon in invalid:
            with self.subTest(polygon=polygon), self.assertRaises(ValueError):
                review.validate_polygon(polygon, [10, 20])

    def test_landmark_bounds_and_visibility_do_not_fabricate_missing_location(self):
        original, candidate, frame = fixture()
        for visibility, xy in (("visible", [20, 2]), ("visible", None), ("occluded", [2, 2]), ("absent", [0, 0])):
            task = copy.deepcopy(original)
            task["initial_gripper_landmark"].update(visibility=visibility, xy=xy)
            with self.subTest(visibility=visibility, xy=xy), self.assertRaises(ValueError):
                review.validate_task(task, candidate, frame, check_files=False)

    def test_one_frame_or_future_frames_cannot_establish_static_camera(self):
        task, candidate, frame = fixture()
        task["static_camera_confirmed"] = True
        for indices in ([8], [8, 9]):
            task["static_camera_evidence"] = {"kind": "observed_history", "frame_indices": indices, "reference": "synthetic_test_only"}
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                review.validate_task(task, candidate, frame, check_files=False)

    def test_wrist_cannot_receive_static_background_proposal(self):
        task, candidate, frame = fixture(view=2)
        task["static_camera_confirmed"] = True
        task["static_camera_evidence"] = {"kind": "camera_metadata", "reference": "synthetic_test_only"}
        with self.assertRaisesRegex(ValueError, "wrist"):
            review.validate_task(task, candidate, frame, check_files=False)

    def test_missing_image_and_mutated_annotation_are_not_overwritten(self):
        task, candidate, frame = fixture()
        with self.assertRaisesRegex(ValueError, "image is missing"):
            review.validate_task(task, candidate, frame, check_files=True)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.jsonl"
            review.write_templates([task], path)
            review.write_templates([task], path)
            initial = path.read_text()
            task["review_status"] = "in_progress"
            with self.assertRaisesRegex(ValueError, "overwrite"):
                review.write_templates([task], path)
            self.assertEqual(path.read_text(), initial)


    def test_two_allowed_prefix_frames_support_review_without_changing_conditioning(self):
        task, candidate, frame = fixture()
        task["static_camera_confirmed"] = True
        task["static_camera_evidence"] = {"kind": "observed_history", "frame_indices": [0, 8],
                                           "reference": "synthetic_test_only_observed_prefix"}
        self.assertTrue(review.validate_task(task, candidate, frame, check_files=False))
        self.assertEqual(task["schema_version"], 2)
        self.assertEqual([h["processed_frame_index"] for h in task["allowed_observed_history"]], [0, 8])
        self.assertEqual(task["native_history_conditioning_indices"], [8] * 6)
        self.assertEqual(candidate["observed_history_indices"], [8])
        self.assertEqual(task["history_usage"], "annotation_evidence_only_not_added_to_model_conditioning")
        self.assertEqual(task["review_status"], "unreviewed")

    def test_allowed_history_metadata_is_immutable_even_if_local_hash_is_recomputed(self):
        task, candidate, frame = fixture()
        task["allowed_observed_history"][0]["processed_frame_index"] = 9
        task["allowed_observed_history_sha256"] = review.digest_json(task["allowed_observed_history"])
        with self.assertRaisesRegex(ValueError, "Immutable"):
            review.validate_task(task, candidate, frame, check_files=False)
        self.assertEqual(frame["allowed_observed_history"][0]["processed_frame_index"], 0)

    def test_v1_upgrade_archives_exact_untouched_template_and_rejects_edits(self):
        task, candidate, frame = fixture()
        old = review.make_task_v1(candidate, frame, task["source_frame"]["image_path"], task["source_frame"]["image_sha256"])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "review_tasks.jsonl"
            review.write_templates([old], output)
            old_bytes = output.read_bytes()
            review.write_templates([task], output, previous_templates=[old])
            self.assertEqual(output.with_name("review_tasks.v1.jsonl").read_bytes(), old_bytes)
            self.assertEqual(review.read_jsonl(output)[0]["schema_version"], 2)
            other = Path(temporary) / "edited.jsonl"
            edited = copy.deepcopy(old)
            edited["scene_id"] = "human_work_in_progress"
            review.write_templates([edited], other)
            preserved = other.read_bytes()
            with self.assertRaisesRegex(ValueError, "overwrite"):
                review.write_templates([task], other, previous_templates=[old])
            self.assertEqual(other.read_bytes(), preserved)


if __name__ == "__main__":
    unittest.main()
