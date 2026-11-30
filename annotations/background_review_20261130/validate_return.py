#!/usr/bin/env python3
"""Validate a returned offline background proposal without changing experiments.

Default operation is read-only validation. --stage writes an exact copy of the
return and reviewed native rasters to a NEW directory; it never selects masks
for an experiment, edits cohorts, erodes regions or authenticates human identity.
The catalog must be the trusted catalog distributed with the annotation pack.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HEIGHT, WIDTH = 192, 320
PIXELS = HEIGHT * WIDTH
KINDS = {'observed_initial', 'published_initial_condition_snapshot'}
STATUSES = {'unreviewed', 'draft', 'reviewed', 'unsuitable'}
IDENTITY = ('task_id', 'case_id', 'view_index', 'image_sha256', 'image_rgb_sha256',
            'image_size_hw', 'source_frame_index', 'source_kind')
TASK_FIELDS = set(IDENTITY) | {'status', 'mask_rle', 'selected_pixels', 'notes',
    'reviewed_at', 'updated_at', 'reviewer_name', 'confirmation', 'old_mask_overlay_seen',
    'revision_context', 'horizon_validated'}
TOP_FIELDS = {'kind', 'schema_version', 'pack_id', 'catalog_sha256', 'annotation_purpose',
              'exported_at', 'reviewer', 'preferred_views', 'tasks'}
CASE_IDS = {
    'official_899_start8', 'official_1799_start23', 'official_18599_start14',
    'official_199_start6', 'official_899_start18', 'official_899_start113',
    'official_1799_start6', 'official_1799_start14', 'official_18599_start1',
    'official_18599_start10', 'exploratory_0001_start0', 'exploratory_0007_start0',
    'exploratory_0008_start0', 'exploratory_0010_start0', 'exploratory_0012_start0',
}


class InvalidReturn(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise InvalidReturn(message)


def sha_bytes(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate JSON object key: ' + key)
            result[key] = value
        return result
    def constant(value):
        raise InvalidReturn('Nonfinite JSON constant: ' + value)
    try:
        return json.loads(raw.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError) as error:
        raise InvalidReturn('Invalid UTF-8 JSON: ' + str(error)) from error


def read_json(path, maximum_bytes=16*1024*1024):
    path = Path(path)
    require(path.is_file(), 'Missing file: ' + str(path))
    require(path.stat().st_size <= maximum_bytes, 'JSON exceeds allowed byte size')
    raw = path.read_bytes()
    require(len(raw) <= maximum_bytes, 'JSON exceeds allowed byte size')
    return strict_json(raw), raw


def fields(value, expected, label):
    require(isinstance(value, dict), label + ' must be an object')
    require(set(value) == set(expected), label + ' has missing or unexpected fields')


def integer(value, minimum, maximum, label):
    require(type(value) is int and minimum <= value <= maximum, label + ' must be an integer in range')


def text(value, label, maximum=10000, nonempty=False):
    require(isinstance(value, str) and len(value) <= maximum, label + ' must be a bounded string')
    require(not nonempty or bool(value.strip()), label + ' must not be empty')


def timestamp(value, label, nullable=False):
    if value is None and nullable:
        return
    text(value, label, 64, nonempty=True)
    try:
        parsed = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as error:
        raise InvalidReturn(label + ' must be an ISO-8601 timestamp') from error
    require(parsed.tzinfo is not None and parsed.utcoffset() is not None,
            label + ' must include a timezone')


def sha_string(value, label):
    require(isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None,
            label + ' must be a lowercase SHA256')


def decode_rle(value):
    """Return exact row-major uint8 bytes; no fill rule, rounding or erosion."""
    fields(value, {'order', 'start_value', 'counts'}, 'mask_rle')
    require(value['order'] == 'row-major-yx', 'Unexpected raster order')
    integer(value['start_value'], 0, 1, 'start_value')
    counts = value['counts']
    require(isinstance(counts, list) and 1 <= len(counts) <= PIXELS, 'Invalid RLE run count')
    total = 0
    for run in counts:
        integer(run, 1, PIXELS, 'RLE run length')
        total += run
        require(total <= PIXELS, 'RLE exceeds native raster dimensions')
    require(total == PIXELS, 'RLE does not fill the native raster')
    output = bytearray(PIXELS)
    cursor, bit = 0, value['start_value']
    for run in counts:
        if bit:
            output[cursor:cursor+run] = b'\x01' * run
        cursor += run
        bit ^= 1
    return bytes(output)


def validate_catalog(catalog):
    require(isinstance(catalog, dict), 'Catalog must be an object')
    text(catalog.get('pack_id'), 'Catalog pack_id', 200, nonempty=True)
    tasks = catalog.get('tasks')
    require(isinstance(tasks, list) and len(tasks) == 30, 'Catalog must contain all30 external-view tasks')
    result, pairs = {}, set()
    for task in tasks:
        require(isinstance(task, dict) and all(k in task for k in IDENTITY), 'Incomplete catalog task identity')
        case = task['case_id'];view = task['view_index']
        require(isinstance(case, str) and case in CASE_IDS, 'Unknown catalog case')
        integer(view, 0, 1, 'Catalog view_index')
        require(task['task_id'] == f'{case}__view{view}', 'Catalog task ID does not match case/camera')
        require(task['task_id'] not in result and (case, view) not in pairs, 'Duplicate catalog task/camera')
        require(task['image_size_hw'] == [HEIGHT, WIDTH] and all(type(x) is int for x in task['image_size_hw']), 'Unexpected catalog image dimensions')
        for key in ('image_sha256', 'image_rgb_sha256'):
            sha_string(task[key], 'Catalog ' + key)
        integer(task['source_frame_index'], 0, 1000000, 'Catalog source frame')
        require(task['source_frame_index'] == int(case.rsplit('start', 1)[1]), 'Catalog frame does not match case')
        expected_kind = 'published_initial_condition_snapshot' if case.startswith('exploratory_') else 'observed_initial'
        require(task['source_kind'] == expected_kind, 'Catalog source-kind mismatch')
        result[task['task_id']] = task;pairs.add((case, view))
    require(pairs == {(case, view) for case in CASE_IDS for view in (0, 1)}, 'Catalog case/camera inventory incomplete')
    return result


def validate_return(data, catalog, catalog_sha256):
    trusted = validate_catalog(catalog)
    fields(data, TOP_FIELDS, 'Return')
    require(data['kind'] == 'cs689_background_region_review', 'Wrong return kind')
    require(type(data['schema_version']) is int and data['schema_version'] == 1, 'Unsupported schema version')
    require(data['pack_id'] == catalog['pack_id'], 'Return belongs to a different pack')
    require(data['catalog_sha256'] == catalog_sha256, 'Return catalog hash differs')
    require(data['annotation_purpose'] == 'post_output_exploratory_mask_proposal', 'Incorrect annotation purpose')
    timestamp(data['exported_at'], 'exported_at')
    fields(data['reviewer'], {'type', 'name_or_id'}, 'reviewer')
    require(data['reviewer']['type'] == 'human_declared', 'Reviewer declaration must remain human_declared')
    text(data['reviewer']['name_or_id'], 'reviewer.name_or_id', 200)
    preferred = data['preferred_views']
    require(isinstance(preferred, list) and len(preferred) == 15, 'Expected one preferred external view for all15 cases')
    preferences = {}
    for row in preferred:
        fields(row, {'case_id', 'view_index'}, 'preferred_views item')
        require(isinstance(row['case_id'], str) and row['case_id'] in CASE_IDS and row['case_id'] not in preferences, 'Unknown or duplicate preferred case')
        integer(row['view_index'], 0, 1, 'preferred view')
        preferences[row['case_id']] = row['view_index']
    tasks = data['tasks']
    require(isinstance(tasks, list) and len(tasks) == 30, 'Return must retain all30 tasks, including unreviewed tasks')
    seen, rasters, summaries, warnings = set(), {}, [], []
    counts = {status: 0 for status in sorted(STATUSES)}
    for task in tasks:
        fields(task, TASK_FIELDS, 'Task')
        task_id = task['task_id']
        require(isinstance(task_id, str) and task_id in trusted and task_id not in seen, 'Unknown or duplicate task ID')
        seen.add(task_id)
        for key in IDENTITY:
            require(type(task[key]) is type(trusted[task_id][key]) and task[key] == trusted[task_id][key], task_id + ': immutable identity differs: ' + key)
        require(task['status'] in STATUSES, task_id + ': invalid review status')
        require(type(task['confirmation']) is bool and type(task['old_mask_overlay_seen']) is bool, task_id + ': confirmation/overlay flags must be Boolean')
        require(task['horizon_validated'] is False, task_id + ': horizon validation cannot be inferred from drawing')
        require(task['revision_context'] == 'after_viewing_prior_model_outputs', task_id + ': post-output revision context changed')
        text(task['notes'], task_id + ': notes')
        timestamp(task['reviewed_at'], task_id + ': reviewed_at', nullable=True)
        timestamp(task['updated_at'], task_id + ': updated_at', nullable=True)
        require(task['reviewer_name'] is None or isinstance(task['reviewer_name'], str), task_id + ': invalid reviewer_name')
        if task['reviewer_name'] is not None:
            text(task['reviewer_name'], task_id + ': reviewer_name', 200)
        raster = decode_rle(task['mask_rle']); selected = sum(raster)
        integer(task['selected_pixels'], 0, PIXELS, task_id + ': selected_pixels')
        require(selected == task['selected_pixels'], task_id + ': selected_pixels does not match returned raster')
        status = task['status'];counts[status] += 1
        if status in ('reviewed', 'unsuitable'):
            text(task['reviewer_name'], task_id + ': reviewer_name', 200, nonempty=True)
            require(task['confirmation'] is True and task['reviewed_at'] is not None and task['updated_at'] is not None, task_id + ': completed decision needs confirmation and timestamps')
            if status == 'reviewed':
                require(selected > 0, task_id + ': reviewed mask is empty')
                if selected / PIXELS < .01 or selected / PIXELS > .8:
                    warnings.append({'task_id': task_id, 'kind': 'historical_sampling_coverage_range',
                                     'message': 'Coverage lies outside the old1%-80% configured range; raster retained exactly. This is not a scientific approval threshold.'})
            else:
                require(selected == 0 and bool(task['notes'].strip()), task_id + ': unsuitable decision needs an empty mask and a reason')
        else:
            require(task['reviewer_name'] is None and task['reviewed_at'] is None and task['confirmation'] is False, task_id + ': unfinished task cannot claim completed review')
            if status == 'unreviewed':
                require(selected == 0, task_id + ': unreviewed mask must be empty; mark edits draft')
        rasters[task_id] = raster
        summaries.append({'task_id': task_id, 'case_id': task['case_id'], 'view_index': task['view_index'],
            'status': status, 'selected_pixels': selected, 'coverage': selected / PIXELS,
            'native_binary_raster_sha256': sha_bytes(raster),
            'preferred_for_case': preferences[task['case_id']] == task['view_index'],
            'old_mask_overlay_seen': task['old_mask_overlay_seen']})
    require(seen == set(trusted), 'Return task inventory differs from catalog')
    report = {'status': 'valid_proposal_return', 'kind': data['kind'], 'schema_version': 1,
        'pack_id': data['pack_id'], 'catalog_sha256': catalog_sha256, 'task_count': 30,
        'case_count': 15, 'status_counts': counts, 'preferred_views': preferred,
        'tasks': summaries, 'warnings': warnings, 'human_identity_authenticated': False,
        'scientific_mask_eligibility_approved': False, 'horizon_validated': False,
        'historical_masks_changed': False, 'annotation_purpose': data['annotation_purpose']}
    return report, rasters


def stage_return(directory, return_bytes, catalog_bytes, data, report, rasters):
    """Write exact reviewed rasters only in a fresh staging directory."""
    import numpy as np
    from PIL import Image
    target = Path(directory)
    require(not target.exists() and not target.is_symlink(), 'Staging directory must not already exist')
    require(target.parent.is_dir(), 'Staging parent directory must already exist')
    # Atomic directory creation prevents an existing destination from being reused.
    target.mkdir(mode=0o700, exist_ok=False)
    state = {'status': 'staging_in_progress', 'proposal_only': True, 'files': []}
    (target/'staging_status.json').write_text(json.dumps(state, indent=2)+'\n')
    try:
        (target/'returned_review.json').write_bytes(return_bytes)
        (target/'catalog.json').write_bytes(catalog_bytes)
        masks = target/'reviewed_masks';masks.mkdir()
        for task in data['tasks']:
            if task['status'] != 'reviewed':
                continue
            task_id = task['task_id'];native = rasters[task_id]
            mask = np.frombuffer(native, dtype=np.uint8).reshape(HEIGHT, WIDTH).copy()
            np.save(masks/(task_id+'.npy'), mask, allow_pickle=False)
            Image.fromarray(mask*255, mode='L').save(masks/(task_id+'.png'))
            with (masks/(task_id+'.npy')).open('rb') as f:
                stored = np.load(f, allow_pickle=False)
            require(stored.dtype == np.uint8 and stored.shape == (HEIGHT, WIDTH) and stored.tobytes() == native, 'Staged NPY raster changed')
            png = np.asarray(Image.open(masks/(task_id+'.png')))
            require(png.shape == (HEIGHT, WIDTH) and png.dtype == np.uint8 and np.array_equal(png, mask*255), 'Staged PNG raster changed')
            metadata = {**task, 'native_binary_raster_sha256': sha_bytes(native),
                'usage_status': 'post_output_exploratory_proposal_only_requires_separate_scientific_review',
                'human_identity_authenticated': False, 'scientific_mask_eligibility_approved': False}
            (masks/(task_id+'.json')).write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
        (target/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        for path in sorted(target.rglob('*')):
            if path.is_file() and path.name != 'staging_status.json':
                state['files'].append({'path': str(path.relative_to(target)), 'bytes': path.stat().st_size,
                                       'sha256': sha_bytes(path.read_bytes())})
        state.update(status='staged_proposals_only', reviewed_mask_count=report['status_counts']['reviewed'],
                     historical_masks_changed=False, automatic_experiment_import=False)
    except BaseException as error:
        state.update(status='failed_incomplete_staging', reason=repr(error))
        raise
    finally:
        (target/'staging_status.json').write_text(json.dumps(state, indent=2, allow_nan=False)+'\n')
    return str(target.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('return_json', type=Path)
    parser.add_argument('--catalog', type=Path, default=Path(__file__).with_name('catalog.json'))
    parser.add_argument('--stage', type=Path, help='Optional new directory for reviewed raster proposals; never edits existing masks')
    args = parser.parse_args()
    try:
        catalog, catalog_raw = read_json(args.catalog, 32*1024*1024)
        data, raw = read_json(args.return_json)
        report, rasters = validate_return(data, catalog, sha_bytes(catalog_raw))
        report['return_sha256'] = sha_bytes(raw)
        report['validator_sha256'] = sha_bytes(Path(__file__).read_bytes())
        report['validated_at'] = dt.datetime.now(dt.timezone.utc).isoformat()
        if args.stage is not None:
            report['staged_directory'] = stage_return(args.stage, raw, catalog_raw, data, report, rasters)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (InvalidReturn, OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({'status': 'invalid_proposal_return', 'reason': str(error),
                          'historical_masks_changed': False}), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
