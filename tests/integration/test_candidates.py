"""Candidate inventory checks against downloaded official metadata; no model."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_manifests", ROOT / "scripts/build_manifests.py")
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class CandidateInventory(unittest.TestCase):
    def test_official_records_preserve_unknowns_and_exclude_current_slot(self):
        candidates = builder.inventory(ROOT / "third_party/Ctrl-World")
        self.assertEqual(len(candidates), 4)
        for case in candidates:
            self.assertEqual(case["eligibility"], "pending")
            self.assertEqual(case["review_status"], "unreviewed")
            for field in ("scene_id", "calibration_id", "mask_ids", "initial_gripper_landmark", "split"):
                self.assertIsNone(case[field])
            self.assertTrue(all(index > case["observed_initial_index"] for index in case["future_indices"]))
            self.assertEqual(case["action_pairs"], [])

    def test_refuses_to_overwrite_eligible_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            for name in ("dev_cases.jsonl", "test_cases.jsonl"):
                path = Path(td) / name
                path.write_text("existing content\n")
                with self.assertRaises(ValueError): builder.write_candidates([], path)
                self.assertEqual(path.read_text(), "existing content\n")

    def test_candidate_serialization_is_deterministic_and_strict_json(self):
        candidates = builder.inventory(ROOT / "third_party/Ctrl-World")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "candidates.jsonl"
            builder.write_candidates(candidates, path)
            first = path.read_bytes()
            builder.write_candidates(candidates, path)
            self.assertEqual(first, path.read_bytes())
            self.assertEqual([json.loads(line) for line in path.read_text().splitlines()], candidates)


if __name__ == "__main__": unittest.main()
