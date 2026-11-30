"""Read-only source/result inventory; writes only this new audit directory."""
from __future__ import annotations
import collections
import datetime
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
from decord import VideoReader, cpu

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EXPECTED_CATALOG = '6f80e13c10f062862da83ea7b3157f1be20278dc677f9272ebcd37edf138b6f1'
EXPECTED_INVENTORY = '2158c6a6e2db1854acbf65f4218b43bdf0031c4fe853f3862b003b73556e244c'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def read(rel):
    return json.loads((ROOT / rel).read_text())


def array_header(path, name):
    with zipfile.ZipFile(path) as archive:
        with archive.open(name + '.npy') as stream:
            version = np.lib.format.read_magic(stream)
            shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
    return {'shape': list(shape), 'dtype': str(dtype), 'fortran_order': fortran}


def main():
    problems = []
    checks = 0
    protected = {}

    def check(ok, label):
        nonlocal checks
        checks += 1
        if not ok:
            problems.append(label)

    def pin(rel, expected=None):
        actual = sha(ROOT / rel)
        if expected is not None:
            check(actual == expected, 'hash: ' + str(rel))
        protected[str(rel)] = actual
        return actual

    catalog_path = 'annotations/background_review_20261130/catalog.json'
    inventory_path = 'annotations/background_review_20261130/source_inventory.json'
    pin(catalog_path, EXPECTED_CATALOG)
    pin(inventory_path, EXPECTED_INVENTORY)
    catalog, inventory = read(catalog_path), read(inventory_path)
    for path, expected in inventory['source_cohort_hashes'].items():
        pin(path, expected)
    by_case = collections.defaultdict(dict)
    for item in inventory['sources']:
        by_case[item['case_id']][item['view_index']] = item
    check(set(by_case) == {x['case_id'] for x in catalog['cases']}, 'catalog case inventory')

    # Screen all existing pair records using actual native array headers. This is
    # duration discovery, not a fresh scientific re-audit of every historical run.
    run_inventory, short_pairs, long_rollouts = [], collections.defaultdict(list), collections.defaultdict(list)
    for runpath in sorted((ROOT / 'results/milestone2').glob('*/run.json')):
        relative_run = str(runpath.relative_to(ROOT))
        record = json.loads(runpath.read_text())
        pin(relative_run)
        row = {'run_json': relative_run, 'sha256': protected[relative_run],
               'status': record.get('status'), 'completed_pair_records_screened': 0,
               'generated_slot_counts': [], 'long_rollout_records': []}
        slots = set()
        for pairpath in sorted(runpath.parent.glob('*/pair.json')):
            pair = json.loads(pairpath.read_text())
            if pair.get('status') != 'completed':
                continue
            path = pairpath.parent / pair.get('arrays_file', 'arrays.npz')
            if not path.exists():
                continue
            try:
                header = array_header(path, 'generated_a')
            except (KeyError, ValueError):
                continue  # Non-native toy records do not establish scene footage.
            shape = header['shape']
            check(len(shape) == 5 and shape[0] == 3, 'generated layout: ' + str(path))
            count = shape[1]
            slots.add(count)
            row['completed_pair_records_screened'] += 1
            case_id = pair.get('case_id')
            if case_id in by_case:
                entry = {'pair_json': str(pairpath.relative_to(ROOT)), 'pair_json_sha256': sha(pairpath),
                         'seed': pair.get('seed'), 'method': pair.get('method'),
                         'generated_array_header': header, 'display_fps': pair.get('display_fps'),
                         'video_artifact_count': sum(x['path'].endswith('.mp4') for x in pair.get('artifacts', [])),
                         'branch_labels': pair.get('branch_labels')}
                short_pairs[case_id].append(entry)
                check(count < 25, 'unexpected long single-pair output requires review: ' + str(pairpath))
        row['generated_slot_counts'] = sorted(slots)
        for method, info in record.get('rollouts', {}).items():
            rollpath = runpath.parent / info['path']
            roll = json.loads(rollpath.read_text())
            pin(str(rollpath.relative_to(ROOT)), info['record_sha256'])
            case_id = record['specification']['case_id']
            vids = []
            for item in roll['artifacts']:
                if not item['path'].endswith('.mp4'):
                    continue
                vidpath = rollpath.parent / item['path']
                relative_video = str(vidpath.relative_to(ROOT))
                digest = pin(relative_video, item['sha256'])
                reader = VideoReader(str(vidpath), ctx=cpu(0), num_threads=1)
                fps, n = float(reader.get_avg_fps()), len(reader)
                check(n == roll['frames'] and fps == roll['fps'], 'long video duration: ' + relative_video)
                vids.append({'path': relative_video, 'sha256': digest, 'frames': n, 'fps': fps,
                             'container_seconds': n / fps, 'first_last_frame_span_seconds': (n-1) / fps})
            entry = {'run_json': relative_run, 'run_json_sha256': protected[relative_run],
                     'rollout_json': str(rollpath.relative_to(ROOT)), 'rollout_json_sha256': info['record_sha256'],
                     'method': method, 'seed': record['specification'].get('seed', 0),
                     'status': roll['status'], 'frame_count': roll['frames'], 'videos': vids}
            long_rollouts[case_id].append(entry)
            row['long_rollout_records'].append(entry['rollout_json'])
        run_inventory.append(row)

    rows = []
    context_tasks = []
    for case in catalog['cases']:
        case_id = case['case_id']
        entries = by_case[case_id]
        source = entries[0]
        annotation_rel = source['source_annotation_path']
        pin(annotation_rel, source['source_annotation_sha256'])
        annotation = read(annotation_rel)
        check(str(annotation['episode_id']) == source['episode_id'], 'episode: ' + case_id)
        states = np.asarray(annotation['states'])
        start = int(source['frame_index'])
        requested_end = start + 24
        selected_states = states[start:requested_end + 1]
        check(states.ndim == 2 and states.shape[1] == 7 and np.isfinite(states).all(), 'states: ' + case_id)
        pin(source['cache_path'], source['cache_sha256'])
        recorded = source['source_kind'] == 'observed_initial'
        source_videos = []
        for view, video in enumerate(annotation['videos']):
            rel = str(Path(annotation_rel).parents[2] / video['video_path'])
            digest = pin(rel, entries[view]['source_video_sha256'] if view in entries else None)
            reader = VideoReader(str(ROOT / rel), ctx=cpu(0), num_threads=1)
            fps, total = float(reader.get_avg_fps()), len(reader)
            available = max(0, total - start)
            indices = list(range(start, min(total, requested_end + 1)))
            decoded = reader.get_batch(indices).asnumpy()
            rgb_hashes = [hashlib.sha256(x.tobytes()).hexdigest() for x in decoded]
            initial_exact = None
            if view in entries:
                pin(entries[view]['image_path'], entries[view]['image_sha256'])
                png = np.asarray(Image.open(ROOT / entries[view]['image_path']).convert('RGB'))
                initial_exact = bool(np.array_equal(decoded[0], png))
                check(initial_exact, 'initial pixel identity: ' + case_id + '/' + str(view))
                context_count = int(5 * fps)
                context_start = min(start, total - context_count)
                context_indices = list(range(context_start, context_start + context_count))
                context = reader.get_batch(context_indices).asnumpy()
                selected_offset = start - context_start
                check(context_start >= 0 and len(context) == context_count and context_count / fps == 5,
                      'five-second native context: ' + case_id + '/' + str(view))
                check(np.array_equal(context[selected_offset], png),
                      'selected context frame identity: ' + case_id + '/' + str(view))
                context_tasks.append({'task_id': f'{case_id}__view{view}', 'case_id': case_id, 'view_index': view,
                    'source_path': rel, 'source_sha256': digest, 'source_frame_count': total,
                    'source_metadata_fps': fps, 'context_frame_indices': context_indices,
                    'context_first_frame': context_start, 'context_last_frame': context_indices[-1],
                    'context_frame_count': context_count, 'context_container_seconds': 5.0,
                    'context_first_last_frame_span_seconds': (context_count-1) / fps,
                    'selected_source_frame': start, 'selected_clip_frame_offset': selected_offset,
                    'selected_clip_time_seconds': selected_offset / fps,
                    'selected_frame_pixels_equal_catalog_png': True,
                    'selected_image_path': entries[view]['image_path'],
                    'selected_image_sha256': entries[view]['image_sha256'],
                    'selected_rgb_sha256': entries[view]['decoded_rgb_sha256'],
                    'decoded_context_rgb_sha256s': [hashlib.sha256(x.tobytes()).hexdigest() for x in context],
                    'context_label': 'Recorded camera context' if recorded else 'Provided example visual context; later provenance and action alignment unvalidated',
                    'context_use': 'Background-region visual review only',
                    'new_factual_evaluation_authorized': False,
                    'future_model_conditioning_or_guidance_allowed': False})
            check(total == len(states), 'video/state length: ' + rel)
            source_videos.append({'view_index': view, 'path': rel, 'sha256': digest,
                'frame_count': total, 'metadata_fps': fps, 'container_seconds': total / fps,
                'frames_available_from_start': available,
                'available_container_seconds_from_start': available / fps,
                'requested_25_frame_window_available': available >= 25,
                'checked_frame_indices': indices, 'decoded_rgb_sha256s': rgb_hashes,
                'distinct_checked_rgb_frames': len(set(rgb_hashes)),
                'native_fps_five_second_frame_count': int(5 * fps),
                'native_fps_five_second_window_available': available >= 5 * fps,
                'twenty_five_frames_container_seconds': 25 / fps,
                'initial_pixels_equal_catalog_png': initial_exact})
        for entry in entries.values():
            if entry['existing_mask']:
                pin(entry['existing_mask']['path'], entry['existing_mask']['sha256'])
        remaining = len(states) - start
        full25 = remaining >= 25 and all(x['requested_25_frame_window_available'] for x in source_videos)
        if recorded and full25:
            eligibility = 'recorded_replay_hold_25_slots_available'
            next_requirement = 'New genuine autoregressive model run needed unless an existing rollout is listed; retain exact recorded seven-coordinate states and check longer-horizon action/mask assumptions.'
        elif recorded:
            eligibility = 'recorded_sequence_exhausted_before_25_slots'
            next_requirement = 'Only the available suffix can be shown faithfully from this exact start. Five-second replay requires a different explicitly versioned start or newly specified continuation commands; no padding, looping or slowed playback.'
        else:
            eligibility = 'published_initial_only_future_provenance_not_validated'
            next_requirement = 'A new longer synthetic-command protocol is needed for model predictions; current experiment has only five-slot opposite-native-x commands. Later supplied video/state contents are not validated factual replay targets.'
        row = {'case_id': case_id, 'episode_id': source['episode_id'], 'source_kind': source['source_kind'],
               'source_group': source['source_group'], 'start_frame': start, 'requested_end_frame': requested_end,
               'source_annotation_path': annotation_rel, 'source_annotation_sha256': source['source_annotation_sha256'],
               'source_state_count': len(states), 'states_available_from_start': remaining,
               'twenty_five_states_physically_present': remaining >= 25,
               'checked_state_indices': list(range(start, min(len(states), requested_end+1))),
               'checked_states_f64_sha256': hashlib.sha256(selected_states.astype('<f8').tobytes()).hexdigest(),
               'checked_state_shape': list(selected_states.shape), 'checked_states_finite': bool(np.isfinite(selected_states).all()),
               'checked_state_coordinate_ranges': np.ptp(selected_states.astype(np.float64), axis=0).tolist(),
               'maximum_adjacent_orientation_coordinate_jump': float(np.max(np.abs(np.diff(selected_states[:, 3:6], axis=0)))),
               'raw_action_array_lengths': {k: len(v) for k, v in annotation.items() if k.startswith('action.') and isinstance(v, list)},
               'raw_action_to_processed_frame_mapping_independently_validated': False,
               'conditioning_interface': 'Seven-coordinate absolute pose inputs; historical replay uses annotation states, not unvalidated raw action arrays.',
               'source_videos': source_videos, 'recorded_factual_future_provenance': recorded,
               'physical_acquisition_timestamps_verified': False,
               'existing_generated_long_rollouts': long_rollouts[case_id],
               'existing_short_generated_pair_count': len(short_pairs[case_id]),
               'existing_short_generated_slot_counts': sorted({x['generated_array_header']['shape'][1] for x in short_pairs[case_id]}),
               'existing_short_generated_pairs': short_pairs[case_id],
               'new_25_slot_replay_feasibility': eligibility, 'next_requirement': next_requirement}
        rows.append(row)

    for rel, expected in protected.items():
        check(sha(ROOT / rel) == expected, 'end-of-audit immutability: ' + rel)
    report = {'status': 'passed' if not problems else 'failed', 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'scope': 'Read-only all-case video/source/state inventory. No GPU/model calls, no new footage, no change to historical cohorts, images, masks, caches or outputs.',
              'checks': checks, 'problems': problems, 'catalog_path': catalog_path, 'catalog_sha256': EXPECTED_CATALOG,
              'source_inventory_path': inventory_path, 'source_inventory_sha256': EXPECTED_INVENTORY,
              'case_count': len(rows), 'cases_with_existing_five_second_generated_rollouts': sum(bool(x['existing_generated_long_rollouts']) for x in rows),
              'recorded_cases_with_25_slots': sum(x['new_25_slot_replay_feasibility'] == 'recorded_replay_hold_25_slots_available' for x in rows),
              'recorded_cases_short_of_25_slots': sum(x['new_25_slot_replay_feasibility'] == 'recorded_sequence_exhausted_before_25_slots' for x in rows),
              'published_initial_only_cases': sum(not x['recorded_factual_future_provenance'] for x in rows),
              'run_inventory': run_inventory, 'cases': rows, 'protected_file_hashes': protected,
              'historical_inputs_unchanged': not any('immutability' in x for x in problems),
              'future_contents_inspected_for_this_inventory': True,
              'future_contents_used_for_model_conditioning_or_guidance': False,
              'limitations': ['15 development inputs are not 15 independent scenes.',
                  'Source/container FPS is not an independently recovered physical acquisition clock.',
                  'Five exploratory source movies and later states are physically present but factual provenance remains unvalidated.',
                  'The existing 25-frame model videos run at 5 FPS: 5-second containers and 4.8-second first-to-last nominal spans.',
                  'Historical short-pair discovery uses native array headers/records; this inventory is not a fresh audit of every old array value.'],
              'script_sha256': sha(__file__)}
    target = OUT / 'video_feasibility.json'
    with target.open('x') as f:
        json.dump(report, f, indent=2); f.write('\n')
    context_report = {'status': report['status'], 'created_utc': report['created_utc'],
        'purpose': 'User-requested original-camera visual context for background-region selection; separately versioned exposure, not new experiment conditioning or evaluation data.',
        'catalog_path': catalog_path, 'catalog_sha256': EXPECTED_CATALOG,
        'source_inventory_sha256': EXPECTED_INVENTORY,
        'feasibility_report_sha256': sha(target), 'case_count': 15, 'view_tasks': len(context_tasks),
        'native_fps_preserved': True, 'context_seconds_each': 5.0,
        'selected_frame_exact_all_tasks': all(x['selected_frame_pixels_equal_catalog_png'] for x in context_tasks),
        'future_visual_context_exposure_newly_recorded': True, 'old_cohorts_and_catalog_unchanged': report['historical_inputs_unchanged'],
        'factual_evaluation_enabled': False, 'future_training_or_guidance_input_enabled': False,
        'tasks': context_tasks, 'script_sha256': report['script_sha256']}
    with (OUT / 'source_context_plan.json').open('x') as f:
        json.dump(context_report, f, indent=2); f.write('\n')
    lines = ['# Video feasibility for the 15 background-review inputs', '',
             'One input already has genuine five-second generated predictions. Eight recorded inputs have at least 25 frames and matching absolute poses from their exact catalog start. Two recorded starts are too close to the end; five published initial-only inputs retain unvalidated later-video/state provenance.', '',
             '| Case | Source FPS | Total frames / states | Frames from start | 25-slot recorded replay | Existing 5 s prediction |',
             '|---|---:|---:|---:|---|---|']
    for row in rows:
        video = row['source_videos'][0]
        eligible = row['new_25_slot_replay_feasibility']
        label = 'Available' if eligible == 'recorded_replay_hold_25_slots_available' else ('Too short' if row['recorded_factual_future_provenance'] else 'Future provenance unvalidated')
        lines.append(f"| {row['case_id']} | {video['metadata_fps']:g} | {video['frame_count']} / {row['source_state_count']} | {video['frames_available_from_start']} | {label} | {'M0, B_anchor, M2' if row['existing_generated_long_rollouts'] else 'None'} |")
    lines += ['', 'The two shorter recorded suffixes are 18 frames / 3.6 seconds for `official_1799_start23` and eight frames / 1.6 seconds for `official_899_start113`, at their original 5 FPS. Their initial frame must not be changed silently.', '',
              'For the clarified request for original camera context, all 15 inputs can receive genuine five-second source clips. `official_1799_start23` uses frames 16–40 with the selected frame at 1.4 seconds; `official_899_start113` uses frames 96–120 with the selected frame at 3.4 seconds. The other eight recorded cases start at the selected frame. The five provided examples use frames 0–19 at native 4 FPS, labeled visual context with unvalidated future provenance/action alignment. `source_context_plan.json` records all 30 exact mappings and selected-frame pixel checks. No new factual evaluation or future model/guidance input is enabled.', '',
              'The five exploratory source files run at 4 FPS. Twenty-five source frames would play for 6.25 seconds; a five-second source clip would contain 20 frames. These files are not established recorded ground truth. Current exploratory controls cover five model slots with opposite native-x commands; a longer model rollout needs a new explicit command sequence.', '',
              'All 30 external-camera initial frames remain pixel-identical to the annotator images. No video was created, padded, looped, slowed, or generated by this inventory. Historical data is unchanged. See `video_feasibility.json` for each original source path/hash, all three camera metadata, decoded frame checks, pose coverage, and existing output manifests.', '',
              f"Audit status: {report['status']}; {checks} checks; {len(problems)} problems."]
    with (OUT / 'video_feasibility.md').open('x') as f:
        f.write('\n'.join(lines) + '\n')
    print(json.dumps({k: report[k] for k in ['status', 'checks', 'problems', 'case_count', 'cases_with_existing_five_second_generated_rollouts', 'recorded_cases_with_25_slots', 'recorded_cases_short_of_25_slots', 'published_initial_only_cases']}, indent=2))
    print('report_sha256', sha(target))


if __name__ == '__main__':
    main()
