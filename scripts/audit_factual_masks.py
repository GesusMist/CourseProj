#!/usr/bin/env python3
"""Post-selection audit of fixed masks in validated recorded source futures.

This consumes saved source RGB arrays, never generated videos. It cannot change
masks, cohort membership, original metrics, or source eligibility. Published
initial-only snapshots are explicitly unavailable and never get future scores.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
from evaluate_pilot import source_contract, file_hash
from validate_pilot_artifacts import source_snapshot, verify_inputs, array_hash
from causal_guidance.utils.provenance import digest_json

FUTURE_SLOTS = (1, 2, 3, 4)


def source_mask_l1(original, mask):
    """Four future-slot RGB L1 means from original uint8 T,H,W,C pixels."""
    original = np.asarray(original)
    mask = np.asarray(mask)
    if original.dtype != np.uint8 or original.ndim != 4 or original.shape[0] != 5 or original.shape[-1] != 3:
        raise ValueError('Expected five original uint8 RGB frames')
    if mask.shape != original.shape[1:3] or not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError('Fixed mask must be binary, nonempty and aligned')
    # Signed integer subtraction avoids uint8 wrap; float64 reduction is in RGB01 units.
    differences = np.abs(original[1:].astype(np.int16) - original[0].astype(np.int16))
    values = differences[:, mask.astype(bool), :].mean(axis=(1, 2), dtype=np.float64) / 255.
    return {'future_slots': list(FUTURE_SLOTS), 'per_slot_source_l1_rgb01': values.tolist(),
            'mean_source_l1_rgb01': float(values.mean()),
            'maximum_slot_source_l1_rgb01': float(values.max()),
            'masked_pixel_count': int(mask.sum())}


def measured_record(case, contract, original, mask, origin):
    """Source identity is independent of generated method, seed and noise."""
    validated = contract['factual_reference_validated']
    expected = (5, 192, 320, 3) if validated else (1, 192, 320, 3)
    if original.shape != expected or original.dtype != np.uint8:
        raise ValueError('Original source RGB violates eligibility/shape contract')
    identity = {'case_id': case['case_id'], 'episode_id': str(case['episode_id']),
                'start_idx': int(case['start_idx']), 'selected_view': int(case['selected_view']),
                'source_rgb_sha256': array_hash(original), 'mask_sha256': case['mask_sha256']}
    row = {**identity, 'unit_id': digest_json(identity), 'scene_id': case['scene_id'],
           'source_role': contract['source_role'], 'action_family': contract['action_family'],
           'factual_reference_validated': validated, 'mask_coverage': float(np.asarray(mask).mean()),
           'physical_site_independence_verified': False, 'origins': [origin],
           'evaluation_scope': 'post_selection_fixed_mask_diagnostic',
           'source_frame_indices': list(range(case['start_idx'], case['start_idx'] + len(original)))}
    if validated:
        row.update(status='scored', unavailable_reason=None, **source_mask_l1(original, mask))
    else:
        row.update(status='unavailable', unavailable_reason='No validated recorded future: official initial snapshot only.',
                   future_slots=list(FUTURE_SLOTS), per_slot_source_l1_rgb01=None,
                   mean_source_l1_rgb01=None, maximum_slot_source_l1_rgb01=None,
                   masked_pixel_count=int(np.asarray(mask).sum()))
    return row


def add_unique(records, row):
    key = row['unit_id']
    if key not in records:
        records[key] = row
        return
    saved = records[key]
    for field in ('status', 'per_slot_source_l1_rgb01', 'mean_source_l1_rgb01', 'masked_pixel_count', 'factual_reference_validated'):
        if saved[field] != row[field]:
            raise ValueError('Duplicate source/mask identity has inconsistent evidence')
    for origin in row['origins']:
        if origin not in saved['origins']:
            saved['origins'].append(origin)


def audit_run(path, records):
    path = Path(path).resolve()
    run = json.loads((path / 'run.json').read_text())
    if run.get('status') != 'completed' or run['config'].get('split') != 'dev' or run.get('holdout_consumed') is not False:
        raise ValueError('Only completed development campaigns with untouched holdout are supported')
    cases, masks, archive_hash = source_snapshot(path, run)
    selected = set(run['config'].get('case_ids') or [c['case_id'] for c in cases])
    for case in cases:
        if case['case_id'] not in selected:
            continue
        contract = source_contract(case)
        for seed in run['config']['seeds']:
            arrays, _ = verify_inputs(path, case, seed, masks[case['case_id']])
            view = case['selected_view']
            if contract['factual_reference_validated']:
                original = arrays['reference_original_uint8'][view]
            else:
                original = arrays['initial_original_uint8'][view: view + 1]
            folder = path / 'inputs' / f"{case['case_id']}_seed{seed}"
            provenance = json.loads((folder / 'provenance.json').read_text())
            origin = {'campaign': str(path), 'run_id': run['run_id'], 'seed': seed,
                      'methods_sharing_input': run['config']['methods'],
                      'input_archive_sha256': provenance['inputs_sha256'],
                      'source_snapshot_sha256': archive_hash, 'cohort_sha256': run['cohort_sha256']}
            add_unique(records, measured_record(case, contract, original, arrays['mask'], origin))
    return {'path': str(path), 'run_id': run['run_id'], 'run_metadata_sha256': file_hash(path / 'run.json'),
            'source_snapshot_sha256': archive_hash}


def audit_unavailable_cohort(path, records):
    """Include initial-only cases before their campaign, without opening source video."""
    from PIL import Image
    path = Path(path).resolve()
    cohort = json.loads(path.read_text())
    for case in cohort['cases']:
        contract = source_contract(case)
        if contract['factual_reference_validated'] or contract['source_role'] != 'official_new_setup_initial_snapshot' or case['start_idx'] != 0:
            raise ValueError('--unavailable-cohort accepts initial-only snapshot cases exclusively')
        view = case['selected_view']
        image_path = ROOT / case['initial_image_paths'][view]
        if file_hash(image_path) != case['initial_image_sha256s'][view]:
            raise ValueError('Audited initial PNG changed')
        mask_path = ROOT / case['mask_path']
        if file_hash(mask_path) != case['mask_sha256']:
            raise ValueError('Fixed mask changed')
        mask = np.load(mask_path, allow_pickle=False)
        if mask.shape != (192, 320) or not np.isin(mask, [0, 1]).all() or not mask.any():
            raise ValueError('Malformed fixed mask')
        original = np.asarray(Image.open(image_path).convert('RGB'))[None]
        origin = {'cohort': str(path), 'cohort_sha256': file_hash(path),
                  'source_video_opened': False, 'future_images_or_states_consumed': False}
        add_unique(records, measured_record(case, contract, original, mask, origin))
    return {'path': str(path), 'cohort_sha256': file_hash(path)}


def summarize(records):
    rows = sorted(records.values(), key=lambda r: (r['case_id'], r['unit_id']))
    scored = [r for r in rows if r['status'] == 'scored']
    groups = defaultdict(list)
    for row in scored:
        groups[row['episode_id']].append(row)
    episode_rows = [{'episode_id': key, 'scene_labels': sorted({r['scene_id'] for r in values}),
                     'case_ids': sorted({r['case_id'] for r in values}), 'unique_windows': len(values),
                     'mean_source_l1_rgb01': float(np.mean([r['mean_source_l1_rgb01'] for r in values]))}
                    for key, values in sorted(groups.items())]
    return {'audit_version': 'post_selection_source_mask_v1', 'status': 'completed',
            'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
            'measurement': 'Mean absolute recorded future RGB minus recorded current RGB, over selected mask pixels and3 channels; original uint8 converted to RGB01 units; slots1–4 only.',
            'selection_policy': 'Masks and cases were frozen before this diagnostic. No masks are altered, cases removed, or generated metrics rewritten.',
            'interpretation': 'Nonzero source changes can challenge an unaffected-region approximation. The measurement cannot identify exposure, shadows, physical motion, compression, or other causes, and does not establish counterfactual invariance.',
            'dependence': 'Seed/method replicas are deduplicated by case, recorded source RGB, camera and fixed-mask identity. Multiple windows within an episode remain dependent. Scene labels do not establish independent physical sites; no confidence interval or causal attribution is reported.',
            'unique_case_source_mask_units': len(rows), 'scored_units': len(scored),
            'unavailable_units': len(rows) - len(scored), 'recorded_episodes': len(groups),
            'case_equal_weight_mean_source_l1_rgb01': float(np.mean([r['mean_source_l1_rgb01'] for r in scored])) if scored else None,
            'episode_equal_weight_mean_source_l1_rgb01': float(np.mean([r['mean_source_l1_rgb01'] for r in episode_rows])) if episode_rows else None,
            'episode_summaries': episode_rows, 'rows': rows,
            'generated_images_used': False, 'masked_region_physical_cause_verified': False,
            'cohort_or_mask_changed': False, 'baseline_summary_changed': False}


def audit(runs, unavailable_cohorts, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError('Preserve existing audit outputs; choose a new directory')
    records = {}
    campaigns = [audit_run(path, records) for path in runs]
    cohorts = [audit_unavailable_cohort(path, records) for path in unavailable_cohorts]
    summary = summarize(records)
    summary.update(campaigns=campaigns, unavailable_cohorts=cohorts,
                   analysis_source_sha256=file_hash(Path(__file__)),
                   input_validator_source_sha256=file_hash(ROOT / 'scripts/validate_pilot_artifacts.py'))
    output.mkdir(parents=True)
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n')
    fields = ['unit_id', 'case_id', 'episode_id', 'scene_id', 'selected_view', 'status', 'mask_coverage',
              'masked_pixel_count', 'mean_source_l1_rgb01', 'maximum_slot_source_l1_rgb01',
              'slot1_source_l1_rgb01', 'slot2_source_l1_rgb01', 'slot3_source_l1_rgb01', 'slot4_source_l1_rgb01',
              'source_rgb_sha256', 'mask_sha256', 'unavailable_reason']
    with (output / 'cases.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary['rows']:
            values = {key: row.get(key) for key in fields}
            for index, slot in enumerate(FUTURE_SLOTS):
                values[f'slot{slot}_source_l1_rgb01'] = row['per_slot_source_l1_rgb01'][index] if row['status'] == 'scored' else None
            writer.writerow(values)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', default=[])
    parser.add_argument('--unavailable-cohort', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.run and not args.unavailable_cohort:
        parser.error('Specify at least one --run or --unavailable-cohort')
    result = audit(args.run, args.unavailable_cohort, args.output)
    print(json.dumps({key: result[key] for key in ['status', 'unique_case_source_mask_units', 'scored_units', 'unavailable_units', 'recorded_episodes']}, indent=2))
