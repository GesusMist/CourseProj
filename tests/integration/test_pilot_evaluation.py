"""Synthetic-only checks for saved-result metrics, matching and provenance."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("evaluate_pilot", ROOT / "scripts/evaluate_pilot.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def fixture_pair(root, method="M0", case="toy_case", scene="toy_scene", seed=0):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    a = np.full((3,5,3,12,14), .2, np.float32)
    b = np.full_like(a, .4)
    initial = np.zeros((3,3,12,14), np.float32)
    mask = np.zeros((12,14), bool)
    mask[:, :7] = True
    np.savez_compressed(root/"arrays.npz", generated_a=a, generated_b=b,
        initial=initial, mask=mask, factual_reference=a.copy())
    meta = {"evidence_type": "synthetic_test_only", "status": "completed", "run_id": root.name,
        "case_id": case, "scene_id": scene, "seed": seed, "method": method, "split": "dev",
        "selected_view": 0, "decoder_policy": "sequence_safe", "future_slots": [1,2,3,4],
        "arrays_file": "arrays.npz", "arrays_sha256": ev.file_hash(root/"arrays.npz"),
        "source_digest": "a"*64, "matched_inputs": {key: "b"*64 for key in ev.MATCH_FIELDS},
        "timing": {"pair_seconds": 10., "peak_allocated_bytes": 100, "peak_reserved_bytes": 200}}
    (root/"pair.json").write_text(json.dumps(meta))
    return meta


def metric_row(method, case, scene, seed, value):
    return {"run_id": f"{case}_{method}_{seed}", "case_id": case, "scene_id": scene, "seed": seed,
        "method": method, "selected_view": 0, "analysis_status": "valid", "reported_status": "completed",
        "matched_inputs": {key: "a"*64 for key in ev.MATCH_FIELDS},
        **{key: value for key in ev.METRICS}}


class PilotMetrics(unittest.TestCase):
    def setUp(self):
        self.initial = np.zeros((3,12,14), np.float32)
        self.mask = np.zeros((12,14), bool)
        self.mask[:, :7] = True

    def test_current_slot_excluded_and_selected_pixels_normalized(self):
        a = np.full((5,3,12,14), .2, np.float32)
        b = np.full_like(a, .4)
        a[0] = 1.
        b[0] = .9
        a[1:,...,7:] = .8
        scores, frames = ev.measure_pair(a,b,self.initial,self.mask)
        self.assertAlmostEqual(scores["background_drift_mean"], .3, places=6)
        self.assertAlmostEqual(scores["pair_background_difference"], .2, places=6)
        self.assertAlmostEqual(scores["outside_mask_change_a"], .8, places=6)
        self.assertEqual(scores["outside_mask_temporal_a"], 0.)
        self.assertEqual({r["slot"] for r in frames}, {1,2,3,4})

    def test_static_control_cannot_claim_action_accuracy(self):
        frozen = np.broadcast_to(self.initial,(5,*self.initial.shape))
        scores,_ = ev.measure_pair(frozen,frozen,self.initial,self.mask)
        self.assertEqual(scores["background_drift_mean"], 0.)
        self.assertEqual(scores["outside_mask_change_mean"], 0.)
        self.assertIsNone(scores["action_endpoint_error_pixels"])
        self.assertIn("No calibrated targets", scores["action_metric_reason"])

    def test_factual_psnr_and_gaussian_ssim_analytic_constants(self):
        a = np.full((4,3,12,14), .2, np.float32)
        b = np.full_like(a,.4)
        scores,_ = ev.factual_metrics(a,b)
        expected = (2*.2*.4+.01**2)/(.2**2+.4**2+.01**2)
        self.assertAlmostEqual(scores["factual_replay_ssim"],expected,places=6)
        self.assertAlmostEqual(scores["factual_replay_psnr_db"],-10*math.log10(.04),places=5)
        exact,_ = ev.factual_metrics(a,a)
        self.assertEqual(exact["factual_replay_ssim"],1.)
        self.assertIsNone(exact["factual_replay_psnr_db"])
        self.assertEqual(exact["factual_replay_psnr_reason"],"exact_match_infinite_psnr")
        json.dumps(exact,allow_nan=False)

    def test_ssim_channels_and_frames_never_smooth_into_each_other(self):
        rng = np.random.default_rng(7)
        a = rng.random((4,3,13,17)).astype(np.float32)
        b = a.copy(); b[2,1] = 0
        score = ev.ssim_per_frame(a,b)
        self.assertTrue(np.array_equal(score[[0,1,3]],np.ones(3)))
        self.assertLess(score[2],1.)
        self.assertAlmostEqual(score[2],ev.ssim_per_frame(a[2:3],b[2:3])[0])

    def test_bad_pixels_and_masks_are_rejected(self):
        a = np.zeros((5,3,12,14),np.float32)
        for mask in [np.zeros_like(self.mask), np.ones_like(self.mask), np.full(self.mask.shape,.5)]:
            with self.assertRaises(ValueError): ev.measure_pair(a,a,self.initial,mask)
        with self.assertRaises(ValueError): ev.measure_pair(a.astype(np.uint8),a,self.initial,self.mask)
        a[2,0,0,0] = float("nan")
        with self.assertRaises(ValueError): ev.measure_pair(a,a,self.initial,self.mask)


class PilotAggregation(unittest.TestCase):
    def test_scene_equal_weight_not_seed_or_frame_pseudoreplication(self):
        rows = []
        for seed in range(5):
            rows.extend([metric_row("B_anchor","case_a","scene_a",seed,10),
                         metric_row("M2","case_a","scene_a",seed,11)])
        rows.extend([metric_row("B_anchor","case_b","scene_b",0,20),
                     metric_row("M2","case_b","scene_b",0,25)])
        result = ev.aggregate(rows)
        self.assertEqual(result["contrast"]["background_drift_mean"]["mean"],3.)
        self.assertEqual(result["contrast"]["background_drift_mean"]["n"],2)
        self.assertIsNone(result["contrast"]["background_drift_mean"]["descriptive_declared_scene_bootstrap_95_percent"])

    def test_changed_noise_or_mask_refuses_controlled_comparison(self):
        rows = [metric_row("M0","case","scene",0,1),metric_row("B_anchor","case","scene",0,2)]
        rows[1]["matched_inputs"]["noise_sha256"] = "c"*64
        with self.assertRaisesRegex(ValueError,"Unmatched inputs"):
            ev.aggregate(rows)

    def test_failures_preserved_and_successful_retry_not_double_counted(self):
        row = metric_row("M2","case","scene",0,1)
        failed = copy.deepcopy(row)
        failed.update(analysis_status="failed_or_incomplete", reported_status="oom")
        result = ev.aggregate([failed,row])
        self.assertEqual(result["methods"]["M2"]["attempted"],2)
        self.assertEqual(result["methods"]["M2"]["valid_completed"],1)
        with self.assertRaisesRegex(ValueError,"Multiple completed"):
            ev.aggregate([row,row])

    def test_bootstrap_is_deterministic_and_cluster_level(self):
        rows=[]
        for n in range(3):
            rows.extend([metric_row("B_anchor",str(n),str(n),0,.4),metric_row("M2",str(n),str(n),0,.1*n)])
        a=ev.aggregate(rows,analysis_seed=4,bootstrap_draws=100)
        b=ev.aggregate(rows,analysis_seed=4,bootstrap_draws=100)
        self.assertEqual(a,b)
        self.assertEqual(a["contrast"]["background_drift_mean"]["n"],3)
        self.assertIsNone(a["verified_independent_physical_scenes"])


class PilotProvenance(unittest.TestCase):
    def test_snapshot_only_source_has_no_factual_scores(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/'runs'/'snapshot';meta=fixture_pair(path,method='M2')
            with np.load(path/'arrays.npz',allow_pickle=False) as saved:
                arrays={k:saved[k] for k in saved.files if k!='factual_reference'}
            np.savez_compressed(path/'arrays.npz',**arrays)
            meta.update(arrays_sha256=ev.file_hash(path/'arrays.npz'),factual_reference_validated=False,
                source_role='official_new_setup_initial_snapshot',action_family='opposite_native_x',
                branch_labels={'a':'positive native x','b':'negative native x'},translation_magnitude_m=.03,
                nominal_source_fps=4.,physical_timing_verified=False)
            (path/'pair.json').write_text(json.dumps(meta))
            summary=ev.evaluate_pilot(root/'runs',root/'analysis',allow_synthetic=True)
            self.assertEqual(summary['factual_reference_pairs'],0)
            self.assertEqual(summary['action_families'],['opposite_native_x'])
            self.assertIsNone(summary['rows'][0]['factual_replay_psnr_db'])
            self.assertIn('snapshot',summary['rows'][0]['factual_reference_reason'])

    def test_unvalidated_reference_arrays_are_rejected_even_if_well_formed(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);meta=fixture_pair(path)
            meta['factual_reference_validated']=False
            (path/'pair.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'must not supply factual'):
                ev.load_pair(path/'pair.json',allow_synthetic=True)

    def test_explicit_verified_source_requires_actual_reference(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);meta=fixture_pair(path)
            with np.load(path/'arrays.npz',allow_pickle=False) as saved:
                arrays={k:saved[k] for k in saved.files if k!='factual_reference'}
            np.savez_compressed(path/'arrays.npz',**arrays)
            meta.update(arrays_sha256=ev.file_hash(path/'arrays.npz'),factual_reference_validated=True)
            (path/'pair.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'missing its reference'):
                ev.load_pair(path/'pair.json',allow_synthetic=True)

    def test_guidance_summary_reports_nonmonotonic_steps_and_pins_trace(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);meta=fixture_pair(path,method='M2')
            meta['metadata_path']=str(path/'pair.json')
            branch={'gradient_rms':.1,'realized_delta_rms':.001,'trust_bound':.002,
                    'status':'applied','gradient_nonzero':True}
            steps=[{'step':step,'sigma':1.,'loss_before':{'total':before},'loss_after':{'total':after},
                    'branches':[branch,branch]} for step,before,after in [(30,.4,.3),(40,.3,.35),(45,.2,.2)]]
            trace=path/'guidance_diagnostics.json'
            trace.write_text(json.dumps({'gradient_mode':'exact_current_step','guidance_records':steps}))
            meta['artifacts']=[{'path':trace.name,'sha256':ev.file_hash(trace)}]
            rows=ev.guidance_trace(meta)
            result=ev.summarize_guidance(rows)['methods']['M2']
            self.assertEqual(result['local_total_loss_decreased'],1)
            self.assertEqual(result['local_total_loss_increased'],1)
            self.assertEqual(result['local_total_loss_unchanged'],1)
            self.assertEqual(result['applied_branch_corrections'],6)
            self.assertEqual(result['maximum_realized_to_trust_bound_ratio'],.5)
            trace.write_text('{}')
            with self.assertRaisesRegex(ValueError,'not pinned'):ev.guidance_trace(meta)

    def test_synthetic_data_rejected_by_production_loader(self):
        with tempfile.TemporaryDirectory() as td:
            fixture_pair(td)
            with self.assertRaisesRegex(ValueError,"Synthetic"):
                ev.load_pair(Path(td)/"pair.json")

    def test_changed_arrays_and_test_split_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td); meta=fixture_pair(path)
            with (path/"arrays.npz").open("ab") as f: f.write(b"changed")
            with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
                ev.load_pair(path/"pair.json",allow_synthetic=True)
            meta["split"]="test";(path/"pair.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"held-out"):
                ev.load_pair(path/"pair.json",allow_synthetic=True)

    def test_full_saved_fixture_analysis_and_failure_denominator(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); runs=root/"runs"
            for method in ev.METHODS: fixture_pair(runs/method,method=method)
            zero=fixture_pair(runs/"equivalence_zero",method="M2")
            zero["stage"]="equivalence"
            (runs/"equivalence_zero/pair.json").write_text(json.dumps(zero))
            bad=fixture_pair(runs/"failed",method="M2",seed=1)
            bad.update(status="oom",reason="synthetic memory failure")
            (runs/"failed/pair.json").write_text(json.dumps(bad))
            result=ev.evaluate_pilot(runs,root/"analysis",allow_synthetic=True)
            self.assertEqual(result["evidence_type"],"synthetic_test_only")
            self.assertEqual(result["methods"]["M2"]["attempted"],2)
            self.assertEqual(result["methods"]["M2"]["invalid_or_failed"],1)
            self.assertEqual(len(result["repeated_frame_controls"]),3)
            self.assertEqual(len(result["diagnostic_records"]),1)
            self.assertEqual(result["diagnostic_records"][0]["analysis_status"],"valid")
            self.assertEqual(result["contrast"]["background_drift_mean"]["mean"],0.)
            self.assertTrue((root/"analysis/summary.json").is_file())
            self.assertTrue((root/"analysis/future_frame_metrics.csv").is_file())
            json.dumps(result,allow_nan=False)

    def test_clipped_pixels_cannot_hide_nonfinite_raw_decoder_output(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td); meta=fixture_pair(path)
            with np.load(path/"arrays.npz",allow_pickle=False) as saved:
                arrays={k:saved[k] for k in saved.files}
            arrays['raw_vae_a']=arrays['generated_a']*2-1
            arrays['raw_vae_a'][0,1,0,0,0]=float('inf')
            np.savez_compressed(path/"arrays.npz",**arrays)
            meta['arrays_sha256']=ev.file_hash(path/"arrays.npz")
            (path/"pair.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"Raw VAE"):
                ev.load_pair(path/"pair.json",allow_synthetic=True)

    def test_raw_decoder_and_clamped_measurement_must_correspond(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td); meta=fixture_pair(path)
            with np.load(path/"arrays.npz",allow_pickle=False) as saved:
                arrays={k:saved[k] for k in saved.files}
            arrays['raw_vae_a']=np.zeros_like(arrays['generated_a'])
            np.savez_compressed(path/"arrays.npz",**arrays)
            meta['arrays_sha256']=ev.file_hash(path/"arrays.npz")
            (path/"pair.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,"differs from"):
                ev.load_pair(path/"pair.json",allow_synthetic=True)


if __name__=="__main__": unittest.main()
