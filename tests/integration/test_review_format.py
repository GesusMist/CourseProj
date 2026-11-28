"""synthetic_test_only: lossless editable review formatting, no real annotations."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("prepare_review_format_under_test", ROOT / "scripts/prepare_review.py")
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)

EDITABLE_FIRST = [
    "task_id", "case_id", "episode_id", "review_status", "scene_id",
    "scene_identity_basis", "camera_id", "static_camera_confirmed",
    "static_camera_evidence", "background", "initial_gripper_landmark",
    "reviewer", "reviewed_at", "review_notes",
]
BACKGROUND_FIRST = [
    "decision", "polygons_xy", "excludes_arm_objects_reflections_shadows", "reason",
]


def fixture_tasks():
    # Intentionally put provenance first so the ordering test exercises a change.
    template = {
        "schema_version": 2,
        "candidate_sha256": "a" * 64,
        "source_frame": {"kind": "observed_initial", "image_path": "synthetic/initial.png", "processed_frame_index": 8},
        "history_usage": "annotation_evidence_only_not_added_to_model_conditioning",
        "native_history_conditioning_indices": [8, 8, 8, 8, 8, 8],
        "task_id": "synthetic_a__view0",
        "case_id": "synthetic_a",
        "episode_id": "synthetic_episode",
        "review_status": "unreviewed",
        "scene_id": None,
        "scene_identity_basis": None,
        "camera_id": None,
        "static_camera_confirmed": None,
        "static_camera_evidence": None,
        "background": {
            "source_kind": "observed_initial",
            "source_frame_index": 8,
            "source_rgb_sha256": "b" * 64,
            "usage_status": "proposal_only_requires_action_pair_swept_region_review",
            "decision": None,
            "polygons_xy": None,
            "excludes_arm_objects_reflections_shadows": None,
            "reason": None,
        },
        "initial_gripper_landmark": {"visibility": None, "xy": None, "definition": "synthetic only", "notes": None},
        "reviewer": {"type": None, "name_or_id": None},
        "reviewed_at": None,
        "review_notes": None,
        "eligibility": "pending",
        "action_guidance_validated": False,
        "calibration_id": None,
        "extra_provenance": {"integer": 1, "float": 1.0, "boolean": False, "null": None, "ordered_list": [3, 1, 2]},
    }
    second = copy.deepcopy(template)
    second["task_id"] = "synthetic_b__view0"
    second["case_id"] = "synthetic_b"
    return [template, second]


def canonical(value):
    # Unlike Python's ==, this also distinguishes 1, 1.0, and true.
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class ReviewEditableFormatting(unittest.TestCase):
    def test_jsonl_with_blank_lines_and_indented_json_array_parse_identically(self):
        tasks = fixture_tasks()
        with tempfile.TemporaryDirectory(prefix="cs689_review_format_") as temporary:
            root = Path(temporary)
            lines = root / "tasks.jsonl"
            array = root / "tasks.json"
            lines.write_text("\n\n" + "\n\n".join(json.dumps(t) for t in tasks) + "\n\n")
            array.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n")
            self.assertEqual(canonical(review.read_jsonl(lines)), canonical(tasks))
            self.assertEqual(canonical(review.read_jsonl(array)), canonical(tasks))

    def test_human_edits_types_and_source_bytes_survive_conversion(self):
        tasks = fixture_tasks()
        task = tasks[0]
        task.update(review_status="in_progress", scene_id="synthetic_scene", camera_id="synthetic_camera",
                    static_camera_confirmed=False, review_notes="仅为测试：保留中文、引号\"与换行\n第二行")
        task["scene_identity_basis"] = "synthetic_test_only，尚未确认跨 episode 对应"
        task["background"].update(decision="unusable", polygons_xy=[], reason="synthetic only")
        task["initial_gripper_landmark"].update(visibility="visible", xy=[12.25, 8.0], notes="synthetic coordinate")
        task["reviewer"] = {"type": "human", "name_or_id": "synthetic_fixture_not_a_person"}
        with tempfile.TemporaryDirectory(prefix="cs689_review_edits_") as temporary:
            root = Path(temporary)
            original = root / "reviewed_tasks.jsonl"
            original_bytes = ("\r\n".join(json.dumps(t, ensure_ascii=False) for t in tasks) + "\r\n\r\n").encode("utf-8")
            original.write_bytes(original_bytes)
            parsed = review.read_jsonl(original)
            output = root / "reviewed_tasks.json"
            review.write_editable_tasks(parsed, output)
            self.assertEqual(original.read_bytes(), original_bytes)
            self.assertEqual(canonical(review.read_jsonl(output)), canonical(tasks))
            self.assertEqual(canonical(parsed), canonical(tasks))
            self.assertIn("\n", output.read_text())
            self.assertIs(review.read_jsonl(output)[0]["extra_provenance"]["boolean"], False)

    def test_editable_fields_first_preserves_task_array_order_and_all_values(self):
        tasks = fixture_tasks()
        before = canonical(tasks)
        original_key_orders = [list(task) for task in tasks]
        text = review.serialize_editable_tasks(tasks)
        decoded = json.loads(text)
        self.assertEqual([task["task_id"] for task in decoded], [task["task_id"] for task in tasks])
        self.assertEqual(canonical(decoded), before)
        self.assertEqual(canonical(tasks), before)
        self.assertEqual([list(task) for task in tasks], original_key_orders)
        self.assertIn("\n", text)
        for task in decoded:
            self.assertEqual(list(task)[:len(EDITABLE_FIRST)], EDITABLE_FIRST)
            self.assertEqual(list(task["background"])[:len(BACKGROUND_FIRST)], BACKGROUND_FIRST)
            self.assertGreater(list(task).index("source_frame"), list(task).index("review_notes"))
            self.assertGreater(list(task["background"]).index("source_kind"), list(task["background"]).index("reason"))

    def test_malformed_array_and_nonobject_records_raise_without_changing_input(self):
        cases = ("[{\"task_id\": \"broken\"},]", "[{\"task_id\": \"broken\"}",
                 '[{"task_id":"synthetic"},42]', '[null]', '42\n', '{"task_id":"synthetic"}\n[]\n')
        with tempfile.TemporaryDirectory(prefix="cs689_review_parse_") as temporary:
            root = Path(temporary)
            for index, content in enumerate(cases):
                with self.subTest(content=content):
                    source = root / ("bad_" + str(index) + ".json")
                    source.write_text(content)
                    before = source.read_bytes()
                    with self.assertRaises(ValueError):
                        review.read_jsonl(source)
                    self.assertEqual(source.read_bytes(), before)

    def test_writer_requires_json_and_preserves_existing_different_content(self):
        tasks = fixture_tasks()
        with tempfile.TemporaryDirectory(prefix="cs689_review_write_") as temporary:
            root = Path(temporary)
            invalid = root / "reviewed_tasks.jsonl"
            with self.assertRaises(ValueError):
                review.write_editable_tasks(tasks, invalid)
            self.assertFalse(invalid.exists())
            output = root / "reviewed_tasks.json"
            review.write_editable_tasks(tasks, output)
            original_bytes = output.read_bytes()
            review.write_editable_tasks(copy.deepcopy(tasks), output)
            self.assertEqual(output.read_bytes(), original_bytes)
            changed = copy.deepcopy(tasks)
            changed[0]["review_notes"] = "Keep existing human work"
            with self.assertRaises((ValueError, FileExistsError)):
                review.write_editable_tasks(changed, output)
            self.assertEqual(output.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
