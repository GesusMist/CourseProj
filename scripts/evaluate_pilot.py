#!/usr/bin/env python3
"""Evaluate saved development-only locality pairs without running a model.

Input: pair.json plus SHA256-pinned arrays.npz in each run directory. Images are
float01 RGB V,T,C,H,W; quantitative values never come from presentation MP4s.
Action adherence remains unavailable until independent targets/landmarks exist.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.utils.provenance import atomic_json

ANALYSIS_VERSION = "locality_pilot_v2_source_roles"
METHODS = ("M0", "B_anchor", "M2")
FUTURE_SLOTS = [1, 2, 3, 4]
MATCH_FIELDS = ("condition_sha256", "history_sha256", "noise_sha256", "actions_sha256", "mask_sha256")
METRICS = (
    "background_drift_a", "background_drift_b", "background_drift_mean",
    "pair_background_difference", "outside_mask_change_a", "outside_mask_change_b",
    "outside_mask_change_mean", "outside_mask_temporal_a", "outside_mask_temporal_b",
    "outside_mask_pair_difference", "factual_replay_mse", "factual_replay_psnr_db",
    "factual_replay_ssim", "pair_seconds", "peak_allocated_bytes", "peak_reserved_bytes",
)


def source_contract(metadata):
    """Legacy runs contain recorded references; new snapshot runs opt out explicitly."""
    verified = metadata.get("factual_reference_validated", True)
    if type(verified) is not bool:
        raise ValueError("Factual-reference validity must be an explicit boolean")
    family = metadata.get("action_family", "replay_hold")
    if family not in ("replay_hold", "opposite_native_x"):
        raise ValueError("Unsupported action-family contract")
    if family == "opposite_native_x" and verified:
        raise ValueError("Synthetic opposite-x actions cannot have a factual replay target")
    if family == "opposite_native_x" and "branch_labels" not in metadata:
        raise ValueError("Synthetic branches require explicit action labels")
    labels = metadata.get("branch_labels", {"a":"Recorded pose replay", "b":"Initial pose held"})
    if not isinstance(labels, dict) or set(labels) != {"a", "b"} or any(not isinstance(v,str) or not v for v in labels.values()):
        raise ValueError("Branch labels must explicitly name branches a and b")
    fps = metadata.get("nominal_source_fps")
    if fps is not None and (type(fps) not in (int,float) or not math.isfinite(fps) or fps <= 0):
        raise ValueError("Nominal source FPS must be positive finite or unknown")
    timing = metadata.get("physical_timing_verified")
    if timing is not None and type(timing) is not bool:
        raise ValueError("Physical timing validity must be boolean or unknown")
    role=metadata.get("source_role", "legacy_recorded_validation")
    if not isinstance(role,str) or not role:
        raise ValueError("Source role must be a nonempty string")
    if role not in ("legacy_recorded_validation", "recorded_droid_trajectory", "official_new_setup_initial_snapshot"):
        raise ValueError("Unrecognized observation-source role")
    if role=="recorded_droid_trajectory" and (not verified or family!="replay_hold"):
        raise ValueError("Recorded-trajectory sources require validated replay/hold semantics")
    if role=="official_new_setup_initial_snapshot" and (verified or family!="opposite_native_x"):
        raise ValueError("Official snapshot source cannot supply recorded-future semantics")
    magnitude=metadata.get("translation_magnitude_m")
    if family=="opposite_native_x" and (type(magnitude) not in (int,float) or not math.isfinite(magnitude) or magnitude<=0):
        raise ValueError("Opposite-x actions require a positive finite translation magnitude")
    return {"factual_reference_validated":verified,
        "source_role":role,
        "nominal_source_fps":fps, "physical_timing_verified":timing,
        "action_family":family, "branch_labels":labels, "translation_magnitude_m":magnitude,
        "input_reviewer_type":None if role=="legacy_recorded_validation" else metadata.get("input_reviewer_type",metadata.get("reviewer_type","assistant"))}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def float_image(array, shape=None):
    array = np.asarray(array)
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError("Measurement images must be floating point, never display uint8")
    if shape is not None and array.shape != shape:
        raise ValueError(f"Unexpected image shape: {array.shape}; expected {shape}")
    if array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Measurement images must be nonempty and finite")
    if array.min() < 0 or array.max() > 1:
        raise ValueError("Measurement image range must be [0,1]")
    return array.astype(np.float64, copy=False)


def mask_l1(video, reference, mask):
    selected = np.asarray(mask, dtype=bool)
    if selected.shape != video.shape[-2:] or not selected.any():
        raise ValueError("Metric mask must match the image and contain pixels")
    return float(np.abs(video - reference)[..., selected].mean())


def ssim_per_frame(video, reference):
    """Gaussian SSIM per RGB frame; TCHW, range1, window11, sigma1.5.

    Population covariance, C1=.01**2, C2=.03**2; valid-window averaging removes
    five edge pixels. Channels are averaged, no resizing or luminance conversion.
    This independent factual diagnostic is not used in the guidance objective.
    """
    from scipy.ndimage import gaussian_filter
    x = float_image(video)
    y = float_image(reference, x.shape)
    if x.ndim != 4 or x.shape[1] != 3 or min(x.shape[-2:]) < 11:
        raise ValueError("SSIM requires T,3,H,W arrays with H,W >= 11")
    def smooth(v):
        return gaussian_filter(v, sigma=(0, 0, 1.5, 1.5), mode="reflect", truncate=3.5)
    ux, uy = smooth(x), smooth(y)
    vx = np.maximum(smooth(x * x) - ux * ux, 0)
    vy = np.maximum(smooth(y * y) - uy * uy, 0)
    covariance = smooth(x * y) - ux * uy
    result = ((2 * ux * uy + .01**2) * (2 * covariance + .03**2)) / (
        (ux * ux + uy * uy + .01**2) * (vx + vy + .03**2))
    return result[..., 5:-5, 5:-5].mean(axis=(1, 2, 3))


def factual_metrics(video, reference):
    x = float_image(video)
    y = float_image(reference, x.shape)
    mse_by_frame = ((x - y) ** 2).mean(axis=(1, 2, 3))
    mse = float(mse_by_frame.mean())
    ssims = ssim_per_frame(x, y)
    return {
        "factual_replay_mse": mse,
        "factual_replay_psnr_db": None if mse == 0 else -10 * math.log10(mse),
        "factual_replay_psnr_reason": "exact_match_infinite_psnr" if mse == 0 else None,
        "factual_replay_ssim": float(ssims.mean()),
    }, [{"slot": slot, "factual_replay_mse": float(error),
          "factual_replay_psnr_db": None if error == 0 else -10 * math.log10(error),
          "factual_replay_ssim": float(ssim)}
         for slot, error, ssim in zip(FUTURE_SLOTS, mse_by_frame, ssims)]


def measure_pair(a, b, initial, mask, factual_reference=None):
    """One external camera, five frames; slot0 excluded from every outcome."""
    a, b = float_image(a), float_image(b)
    if a.ndim != 4 or a.shape[:2] != (5, 3) or b.shape != a.shape:
        raise ValueError("Pair images must have matching [5,3,H,W] shapes")
    initial = float_image(initial, a.shape[1:])
    mask = np.asarray(mask)
    if mask.shape != a.shape[-2:] or not np.isin(mask, [0, 1]).all():
        raise ValueError("Mask must be binary and match image resolution")
    mask = mask.astype(bool)
    coverage = float(mask.mean())
    if coverage < .01 or coverage >= 1:
        raise ValueError("Mask needs >=1% coverage and must leave a nonbackground region")
    af, bf = a[FUTURE_SLOTS], b[FUTURE_SLOTS]
    scores = {"mask_coverage": coverage,
        "background_drift_a": mask_l1(af, initial, mask),
        "background_drift_b": mask_l1(bf, initial, mask),
        "pair_background_difference": mask_l1(af, bf, mask),
        "outside_mask_change_a": mask_l1(af, initial, ~mask),
        "outside_mask_change_b": mask_l1(bf, initial, ~mask),
        "outside_mask_temporal_a": mask_l1(af[1:], af[:-1], ~mask),
        "outside_mask_temporal_b": mask_l1(bf[1:], bf[:-1], ~mask),
        "outside_mask_pair_difference": mask_l1(af, bf, ~mask),
        "action_endpoint_error_pixels": None,
        "action_metric_reason": "No calibrated targets or independently validated generated landmarks",
        "lpips": None, "lpips_reason": "Validated LPIPS implementation/assets unavailable; no download performed",
        "hold_reference_quality": None,
        "hold_reference_quality_reason": "No recorded counterfactual hold future exists",
        "factual_replay_mse": None, "factual_replay_psnr_db": None, "factual_replay_ssim": None,
        "factual_reference_reason": "No original factual reference supplied" if factual_reference is None else None,
    }
    scores["background_drift_mean"] = .5 * (scores["background_drift_a"] + scores["background_drift_b"])
    scores["outside_mask_change_mean"] = .5 * (scores["outside_mask_change_a"] + scores["outside_mask_change_b"])
    frame_rows = []
    for slot in FUTURE_SLOTS:
        frame_rows.append({"slot": slot,
            "background_drift_a": mask_l1(a[slot:slot+1], initial, mask),
            "background_drift_b": mask_l1(b[slot:slot+1], initial, mask),
            "pair_background_difference": mask_l1(a[slot:slot+1], b[slot:slot+1], mask)})
    if factual_reference is not None:
        reference = float_image(factual_reference, a.shape)
        factual, factual_rows = factual_metrics(af, reference[FUTURE_SLOTS])
        scores.update(factual)
        for row, factual_row in zip(frame_rows, factual_rows):
            row.update(factual_row)
        scores["recorded_outside_mask_change"] = mask_l1(reference[FUTURE_SLOTS], initial, ~mask)
    return scores, frame_rows


def load_pair(path, allow_synthetic=False):
    path = Path(path).resolve()
    metadata = json.loads(path.read_text())
    if metadata.get("evidence_type") == "synthetic_test_only" and not allow_synthetic:
        raise ValueError("Synthetic fixtures must not enter model-result tables")
    if metadata.get("method") not in METHODS:
        raise ValueError("Unsupported pilot method")
    for field in ("run_id", "case_id", "scene_id"):
        if not isinstance(metadata.get(field), str) or not metadata[field]:
            raise ValueError("Missing pair identity: " + field)
    if metadata.get("split") != "dev":
        raise ValueError("Pilot analysis refuses held-out/test data")
    if type(metadata.get("seed")) is not int:
        raise ValueError("Pair seed must be an integer")
    metadata["metadata_path"] = str(path)
    metadata["metadata_sha256"] = file_hash(path)
    if metadata.get("status") != "completed":
        return metadata, None
    if metadata.get("decoder_policy") != "sequence_safe" or metadata.get("future_slots") != FUTURE_SLOTS:
        raise ValueError("Completed pair uses wrong decoder or future slots")
    if metadata.get("selected_view") not in (0, 1):
        raise ValueError("A fixed-image mask requires an external view")
    matched = metadata.get("matched_inputs", {})
    if any(not isinstance(matched.get(key), str) or len(matched[key]) != 64 for key in MATCH_FIELDS):
        raise ValueError("All five matched-input SHA256 identifiers are required")
    if not isinstance(metadata.get("source_digest"), str) or len(metadata["source_digest"]) != 64:
        raise ValueError("Completed pair needs the executed source digest")
    array_path = (path.parent / metadata.get("arrays_file", "arrays.npz")).resolve()
    if path.parent not in array_path.parents:
        raise ValueError("Pair array path escapes the run directory")
    if file_hash(array_path) != metadata.get("arrays_sha256"):
        raise ValueError("Pair arrays SHA256 mismatch")
    with np.load(array_path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    a = float_image(arrays["generated_a"])
    if a.ndim != 5 or a.shape[:3] != (3, 5, 3):
        raise ValueError("Generated videos must use [3 views,5 slots,3 channels,H,W]")
    arrays["generated_b"] = float_image(arrays["generated_b"], a.shape)
    arrays["initial"] = float_image(arrays["initial"], (3, 3, *a.shape[-2:]))
    for raw_key, generated_key in (("raw_vae_a", "generated_a"), ("raw_vae_b", "generated_b")):
        if raw_key in arrays:
            raw = arrays[raw_key]
            if raw.shape != a.shape or not np.issubdtype(raw.dtype, np.floating) or not np.isfinite(raw).all():
                raise ValueError("Raw VAE output must have the expected finite floating-point shape")
            if not np.array_equal(np.clip(raw/2+.5, 0, 1), arrays[generated_key]):
                raise ValueError("Generated float01 image differs from the saved raw VAE output")
    if "factual_reference" in arrays:
        arrays["factual_reference"] = float_image(arrays["factual_reference"], a.shape)
    contract = source_contract(metadata)
    if not contract["factual_reference_validated"] and any(k in arrays for k in ("factual_reference", "reference_original_uint8")):
        raise ValueError("Unvalidated snapshot source must not supply factual reference arrays")
    if metadata.get("factual_reference_validated") is True and "factual_reference" not in arrays:
        raise ValueError("Explicitly validated factual source is missing its reference")
    metadata.update(contract)
    metadata["array_path"] = str(array_path)
    return metadata, arrays


def summarize_values(values):
    valid = [float(v) for v in values if v is not None]
    return {"n": len(valid), "mean": float(np.mean(valid)) if valid else None,
            "median": float(np.median(valid)) if valid else None,
            "minimum": min(valid) if valid else None, "maximum": max(valid) if valid else None}


def aggregate(rows, analysis_seed=689, bootstrap_draws=10000):
    """Average case/seed pairs within declared scene labels before comparison."""
    successes = [r for r in rows if r["analysis_status"] == "valid"]
    keys = [(r["case_id"], r["seed"], r["method"]) for r in successes]
    if len(keys) != len(set(keys)):
        raise ValueError("Multiple completed case/seed/method units; separate sensitivity configs")
    by_unit = defaultdict(dict)
    for row in successes:
        by_unit[(row["case_id"], row["seed"])][row["method"]] = row
    for (case_id, seed), methods in by_unit.items():
        records = list(methods.values())
        if any(r["scene_id"] != records[0]["scene_id"] or r["selected_view"] != records[0]["selected_view"]
               or r["matched_inputs"] != records[0]["matched_inputs"]
               or source_contract(r) != source_contract(records[0]) for r in records[1:]):
            raise ValueError(f"Unmatched inputs across methods: {case_id}, seed{seed}")
    scene_rows = []
    for method in METHODS:
        for scene in sorted({r["scene_id"] for r in successes if r["method"] == method}):
            members = [r for r in successes if r["method"] == method and r["scene_id"] == scene]
            scene_rows.append({"method": method, "scene_id": scene, "case_seed_units": len(members),
                **{key: summarize_values([r.get(key) for r in members])["mean"] for key in METRICS}})
    contrast_units, unmatched_units = [], []
    for (case_id, seed), methods in sorted(by_unit.items()):
        if not all(method in methods for method in ("B_anchor", "M2")):
            unmatched_units.append({"case_id": case_id, "seed": seed, "available_methods": sorted(methods)})
            continue
        anchor, pair = methods["B_anchor"], methods["M2"]
        matching = (anchor["scene_id"] == pair["scene_id"] and anchor["selected_view"] == pair["selected_view"]
            and anchor["matched_inputs"] == pair["matched_inputs"])
        if not matching:
            raise ValueError(f"Unmatched inputs in primary contrast: {case_id}, seed{seed}")
        contrast_units.append({"case_id": case_id, "scene_id": pair["scene_id"], "seed": seed,
            **{key: pair[key] - anchor[key] if pair.get(key) is not None and anchor.get(key) is not None else None
               for key in METRICS}})
    contrast_scenes = []
    for scene in sorted({r["scene_id"] for r in contrast_units}):
        members = [r for r in contrast_units if r["scene_id"] == scene]
        contrast_scenes.append({"scene_id": scene, "case_seed_units": len(members),
            **{key: summarize_values([r[key] for r in members])["mean"] for key in METRICS}})
    rng = np.random.default_rng(analysis_seed)
    contrast = {}
    for key in METRICS:
        values = np.array([r[key] for r in contrast_scenes if r[key] is not None], dtype=float)
        item = summarize_values(values)
        item.update(descriptive_declared_scene_bootstrap_95_percent=None,
                    uncertainty_note="Too few declared scene labels for bootstrap" if len(values) < 3 else
                    "Exploratory cluster bootstrap over user-declared scene labels; independence unverified, no significance claim")
        if len(values) >= 3:
            means = values[rng.integers(0, len(values), size=(bootstrap_draws, len(values)))].mean(axis=1)
            item["descriptive_declared_scene_bootstrap_95_percent"] = np.quantile(means, [.025, .975]).tolist()
        contrast[key] = item
    method_summary = {}
    for method in METHODS:
        attempts = [r for r in rows if r["method"] == method]
        valid = [r for r in successes if r["method"] == method]
        scenes = [r for r in scene_rows if r["method"] == method]
        method_summary[method] = {"attempted": len(attempts), "valid_completed": len(valid),
            "invalid_or_failed": len(attempts) - len(valid), "declared_scene_labels": len(scenes),
            "calibrated_action_evaluations": 0, "independent_human_output_reviews": 0,
            "scene_equal_weight_metrics": {key: summarize_values([r.get(key) for r in scenes]) for key in METRICS}}
    return {"methods": method_summary, "scene_rows": scene_rows, "contrast_unit_rows": contrast_units,
            "contrast_scene_rows": contrast_scenes, "primary_contrast": "M2_minus_B_anchor",
            "contrast": contrast, "unmatched_units": unmatched_units,
            "analysis_seed": analysis_seed, "bootstrap_draws": bootstrap_draws,
            "unique_scene_labels": len({r["scene_id"] for r in successes}),
            "verified_independent_physical_scenes": None,
            "scene_identity_note": "User-defined scene labels retained; physical independence is not established by episode IDs"}


def write_csv(path, rows):
    if not rows:
        Path(path).write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v for key, v in row.items()})


def guidance_trace(metadata):
    """Read hash-pinned fixed-step diagnostics; never infer final improvement."""
    folder=Path(metadata['metadata_path']).parent
    path=folder/'guidance_diagnostics.json'
    if not path.exists():
        return []
    expected=next((x.get('sha256') for x in metadata.get('artifacts',[]) if x.get('path')=='guidance_diagnostics.json'),None)
    if expected is None or file_hash(path)!=expected:
        raise ValueError('Guidance trace is not pinned by the pair artifact manifest')
    diagnostic=json.loads(path.read_text())
    identity={key:metadata[key] for key in ('run_id','case_id','scene_id','seed','method')}
    rows=[]
    for step in diagnostic.get('guidance_records',[]):
        row={**identity,'step':step['step'],'sigma':step.get('sigma'),
             'gradient_mode':diagnostic.get('gradient_mode')}
        for phase in ('before','after'):
            for key,value in step['loss_'+phase].items():
                if type(value) not in (float,int) or not math.isfinite(value):
                    raise ValueError('Guidance trace contains nonfinite loss')
                row[f'loss_{phase}_{key}']=value
        row['total_loss_change']=row['loss_after_total']-row['loss_before_total']
        row['local_total_loss_decreased']=row['total_loss_change']<0
        branches=step.get('branches',[])
        if len(branches)!=2:
            raise ValueError('Guidance trace requires both branch correction records')
        for i,branch in enumerate(branches):
            for key in ('gradient_rms','clean_gradient_rms','latent_rms','requested_delta_rms',
                        'realized_delta_rms','trust_bound','fraction_latents_changed','backoffs','status','reason','gradient_nonzero'):
                value=branch.get(key)
                if isinstance(value,float) and not math.isfinite(value):
                    raise ValueError('Guidance trace contains nonfinite branch diagnostic')
                row[f'branch{i}_{key}']=value
        rows.append(row)
    return rows


def summarize_guidance(rows):
    result={}
    for method in METHODS:
        selected=[r for r in rows if r['method']==method]
        updates=[(r,i) for r in selected for i in (0,1)]
        result[method]={
            'correction_steps':len(selected),
            'local_total_loss_decreased':sum(r['total_loss_change']<0 for r in selected),
            'local_total_loss_increased':sum(r['total_loss_change']>0 for r in selected),
            'local_total_loss_unchanged':sum(r['total_loss_change']==0 for r in selected),
            'applied_branch_corrections':sum(r[f'branch{i}_status']=='applied' for r,i in updates),
            'skipped_branch_corrections':sum(r[f'branch{i}_status']=='skipped' for r,i in updates),
            'nonzero_gradient_branches':sum(r[f'branch{i}_gradient_nonzero'] is True for r,i in updates),
            'maximum_realized_delta_rms':max((r[f'branch{i}_realized_delta_rms'] for r,i in updates
                                           if r[f'branch{i}_realized_delta_rms'] is not None),default=None),
            'maximum_realized_to_trust_bound_ratio':max((r[f'branch{i}_realized_delta_rms']/r[f'branch{i}_trust_bound']
                for r,i in updates if r[f'branch{i}_realized_delta_rms'] is not None and r[f'branch{i}_trust_bound']),default=None)}
    return {'methods':result,'interpretation':'Same-step mixed-precision loss changes are supporting diagnostics; they neither guarantee monotonic decrease nor establish final-video efficacy'}


def evaluate_pilot(runs, output, analysis_seed=689, allow_synthetic=False):
    runs, output = Path(runs).resolve(), Path(output).resolve()
    if runs == output or runs in output.parents:
        raise ValueError("Analysis output must be outside immutable run artifacts")
    paths = sorted(runs.rglob("pair.json"))
    if not paths:
        raise ValueError("No pair.json records found; no experiment result can be reported")
    rows, frame_rows, controls, provenance, malformed, diagnostics, traces = [], [], [], [], [], [], []
    for path in paths:
        try:
            raw = json.loads(path.read_text())
        except (ValueError, OSError) as error:
            malformed.append({"path": str(path), "analysis_status": "unreadable_metadata", "reason": str(error)})
            continue
        identity = {key: raw.get(key) for key in ("run_id", "case_id", "scene_id", "seed", "method", "selected_view")}
        try:
            metadata, arrays = load_pair(path, allow_synthetic=allow_synthetic)
            provenance.append({"metadata_path": str(path), "metadata_sha256": metadata["metadata_sha256"],
                "arrays_sha256": metadata.get("arrays_sha256"), "source_digest": metadata.get("source_digest")})
            if metadata.get("stage") == "equivalence":
                diagnostics.append({**identity, "reported_status": metadata.get("status"),
                    "analysis_status": "valid" if arrays is not None else "failed_or_incomplete",
                    "reason": "Equivalence control excluded from scientific method aggregates",
                    "metadata_path": str(path), "metadata_sha256": metadata["metadata_sha256"]})
                continue
            if arrays is None:
                rows.append({**identity, "reported_status": metadata.get("status"), "analysis_status": "failed_or_incomplete",
                    "reason": metadata.get("reason", "Run not completed")})
                continue
            view = metadata["selected_view"]
            identity.update(source_contract(metadata))
            reference = arrays.get("factual_reference")
            scores, per_frame = measure_pair(arrays["generated_a"][view], arrays["generated_b"][view],
                arrays["initial"][view], arrays["mask"], None if reference is None else reference[view])
            if not metadata["factual_reference_validated"]:
                scores["factual_reference_reason"] = "Initial snapshot only; no validated recorded future"
                scores["hold_reference_quality_reason"] = "No recorded future for either synthetic action branch"
            timing = metadata.get("timing", {})
            for key in ("pair_seconds", "peak_allocated_bytes", "peak_reserved_bytes"):
                value = timing.get(key)
                if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                    raise ValueError("Timing/memory values must be nonnegative finite numbers")
            scores.update({key: timing.get(key) for key in ("pair_seconds", "peak_allocated_bytes", "peak_reserved_bytes")})
            pair_traces=guidance_trace(metadata)
            rows.append({**identity, "reported_status": "completed", "analysis_status": "valid",
                "matched_inputs": metadata["matched_inputs"], **scores})
            traces.extend(pair_traces)
            frame_rows.extend({**identity, **row} for row in per_frame)
            frozen = np.broadcast_to(arrays["initial"][view], arrays["generated_a"][view].shape)
            freeze_scores, _ = measure_pair(frozen, frozen, arrays["initial"][view], arrays["mask"],
                None if reference is None else reference[view])
            controls.append({**identity, "control": "D_freeze", "evidence_type": "diagnostic_repeated_recorded_initial",
                **freeze_scores, "interpretation": "Perfect background scores and zero motion do not establish action adherence"})
        except (ValueError, KeyError, OSError, TypeError) as error:
            failure = {**identity, "reported_status": raw.get("status"), "analysis_status": "artifact_validation_failed", "reason": str(error)}
            if raw.get("stage") == "equivalence":
                diagnostics.append({"metadata_path": str(path), **failure})
            elif identity.get("method") in METHODS and identity.get("case_id") and type(identity.get("seed")) is int:
                rows.append(failure)
            else:
                malformed.append({"path": str(path), **failure})
    summary = aggregate(rows, analysis_seed=analysis_seed)
    import scipy
    summary.update(analysis_version=ANALYSIS_VERSION, source_runs=str(runs), split="dev", future_slots=FUTURE_SLOTS,
        evidence_type="synthetic_test_only" if allow_synthetic else "saved_model_development_outputs",
        rows=rows, repeated_frame_controls=controls, malformed_records=malformed, provenance=provenance,
        diagnostic_records=diagnostics,
        guidance_trace_summary=summarize_guidance(traces),
        source_roles=sorted({r["source_role"] for r in rows if r["analysis_status"]=="valid"}),
        action_families=sorted({r["action_family"] for r in rows if r["analysis_status"]=="valid"}),
        factual_reference_pairs=sum(r.get("factual_replay_mse") is not None for r in rows),
        metric_specification={"image_units": "RGB float [0,1]; no metric-time resize/crop except SSIM window support",
            "background": "Fixed selected external-camera mask; mean over future frames, RGB channels, and selected pixels",
            "outside_mask": "Descriptive image change; includes arm, objects and any artifacts; not action correctness",
            "factual_quality": "Validated original recorded replay future only, selected external view; snapshot-only sources and synthetic action branches have no reference",
            "ssim": "11x11 Gaussian sigma1.5, K1=.01 K2=.03, population covariance, valid crop5, RGB mean",
            "psnr": "-10log10(mean squared error), peak1; exact equality is null+reason, never JSON infinity",
            "lpips": "Unavailable: no validated local implementation/assets",
            "libraries": {"numpy": np.__version__, "scipy": scipy.__version__}},
        limitations=["Development-only exploratory comparisons; no held-out evaluation",
            "Initial human landmarks do not validate generated-output tracking or action adherence",
            "Final human output review remains unperformed unless recorded separately",
            "No significance or physical-causality claim from declared-scene bootstrap"],
        analysis_code_sha256=file_hash(__file__))
    output.mkdir(parents=True, exist_ok=True)
    for name, values in (("pair_metrics.csv", rows), ("future_frame_metrics.csv", frame_rows),
                         ("scene_metrics.csv", summary["scene_rows"]), ("paired_contrast_units.csv", summary["contrast_unit_rows"]),
                         ("paired_contrast_scenes.csv", summary["contrast_scene_rows"]), ("freeze_controls.csv", controls),
                         ("guidance_step_traces.csv",traces)):
        write_csv(output / name, values)
    summary["output_hashes"] = {path.name: file_hash(path) for path in sorted(output.glob("*.csv"))}
    atomic_json(output / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis-seed", type=int, default=689)
    args = parser.parse_args(argv)
    summary = evaluate_pilot(args.runs, args.output, args.analysis_seed)
    print(json.dumps({"output": str(args.output), "methods": summary["methods"],
        "unique_scene_labels": summary["unique_scene_labels"], "malformed_records": len(summary["malformed_records"])}))


if __name__ == "__main__":
    main()
