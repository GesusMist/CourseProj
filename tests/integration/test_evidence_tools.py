"""Accounting and figure algebra checks; fixtures are not model results."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

collector = load_script("collect_evidence")
figures = load_script("native_figures")


class EvidenceTools(unittest.TestCase):
    def test_gpu_tres_does_not_double_count_typed_and_aggregate_entries(self):
        self.assertEqual(collector.gpu_count("cpu=8,gres/gpu=2,gres/gpu:a100=2"), 2)
        self.assertEqual(collector.gpu_count("gres/gpu:a100=1,gres/gpu:a40=2"), 3)
        self.assertEqual(collector.gpu_count("cpu=4,mem=24G,node=1"), 0)
        with self.assertRaises(ValueError): collector.gpu_count("gres/gpu=unknown")

    def test_accounting_keeps_only_requested_allocations_and_active_cost_provisional(self):
        text = "42|cs689-native|RUNNING|0:0|1800|gres/gpu=2,gres/gpu:a100=2|8|start|Unknown\n"
        text += "42.batch|batch|RUNNING|0:0|1800|gres/gpu=2|8|start|Unknown\n"
        records = collector.parse_accounting(text, {"42"})
        self.assertEqual(set(records), {"42"})
        self.assertEqual(records["42"]["allocated_gpu_hours"], 1.0)
        self.assertFalse(records["42"]["accounting_final"])
        self.assertIsNone(records["42"]["application_success"])

    def test_failed_and_unverified_attempts_survive_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            entries = [
                {"run_id":"failed", "status":"oom", "reason":"CUDA out of memory"},
                {"run_id":"false_complete", "status":"completed", "evidence_type":"model_native_smoke"},
                {"run_id":"stale", "status":"running", "slurm_job_id":"42"},
            ]
            for entry in entries:
                directory = root / entry["run_id"]; directory.mkdir()
                (directory / "run.json").write_text(json.dumps(entry))
            jobs = [{"job_id":"42", "accounting":{"scheduler_state":"FAILED"}}]
            ledger = collector.collect_runs(root, jobs, root / "ledger.jsonl")
            by_id = {record["run_id"]: record for record in ledger}
            self.assertEqual(by_id["failed"]["status"], "oom")
            self.assertEqual(by_id["false_complete"]["status"], "artifact_validation_failed")
            self.assertEqual(by_id["stale"]["status"], "incomplete_after_job_termination")
            self.assertEqual(by_id["false_complete"]["reported_status"], "completed")
            self.assertEqual(len(ledger), 3)

    def test_decoder_table_excludes_current_and_uses_both_same_latent_decodes(self):
        import numpy as np
        legacy = np.zeros((3,5,3,2,2), dtype=np.float32)
        safe = np.full_like(legacy, .2)
        safe[:,0] = 100.0
        rows, _, _ = figures.decoder_rows(legacy, safe, np.arange(8,13))
        self.assertEqual(len(rows), 12)
        self.assertEqual({row["slot"] for row in rows}, {1,2,3,4})
        for row in rows:
            self.assertAlmostEqual(row["mae_raw_vae"], .2, places=6)
            self.assertAlmostEqual(row["mae_clamped_float01"], .1, places=6)


if __name__ == "__main__": unittest.main()
