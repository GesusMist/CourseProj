#!/usr/bin/env python3
"""Independent CPU audit of the user-requested qualitative source-video export.

Derive source paths/windows from original cohorts and editor catalog, not the
export plan. Decode via decord (builder uses mediapy). H.264 is lossy: exact
source-input and still checks are separate from measured display-codec errors.
"""
from __future__ import annotations
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from decord import VideoReader, cpu

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
REVIEW = HERE / 'recorded/review'
CATALOG = ROOT / 'annotations/background_review_20261130/catalog.json'
EXPECTED_CATALOG = '6f80e13c10f062862da83ea7b3157f1be20278dc677f9272ebcd37edf138b6f1'
EXPECTED_EDITOR = 'ac6e0680f99c188429999448025f5d2996a26750f287eacd0930d9fd1d90ad5c'
EXPECTED_MANIFEST = '4e4cb1e82b0cf797244f81d142209e7634c545dae9367d92f8c91bbbb6a5abe8'
# Chosen before inspecting full output. This is a display-integrity screen,
# not an image-quality metric or proof of exact equality after lossy encoding.
MAX_FRAME_MEAN_ABSOLUTE_RGB8_ERROR = 6.0


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rawsha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    problems, rows, protected, decoder_cache = [], [], {}, {}
    checks = 0

    def check(condition, label):
        nonlocal checks
        checks += 1
        if not bool(condition):
            problems.append(label)

    def pin(path, expected=None):
        path = Path(path)
        digest = sha(path)
        if expected is not None:
            check(digest == expected, 'hash: ' + str(path))
        protected[str(path.relative_to(ROOT))] = digest
        return digest

    def decode(path):
        key = str(path)
        if key not in decoder_cache:
            reader = VideoReader(key, ctx=cpu(0), num_threads=1)
            pixels = reader.get_batch(list(range(len(reader)))).asnumpy()
            timestamps = np.asarray(reader.get_frame_timestamp(list(range(len(reader)))))
            decoder_cache[key] = pixels, float(reader.get_avg_fps()), timestamps
        return decoder_cache[key]

    def output_video(media, count, fps, shape, expected_name):
        path = REVIEW / media['path']
        check(media['path'] == expected_name, 'filename: ' + expected_name)
        pin(path, media['sha256'])
        decoded, actual_fps, timestamps = decode(path)
        check(decoded.shape == (count, *shape), 'decoded shape: ' + expected_name)
        check(actual_fps == fps, 'decoded FPS: ' + expected_name)
        check(abs(float(timestamps[-1, 1]) - 5.0) < 1e-6, 'decoded duration: ' + expected_name)
        check(np.allclose(timestamps[:, 0], np.arange(count) / fps, rtol=0, atol=1e-6), 'frame timestamp sequence: ' + expected_name)
        check(np.allclose(timestamps[:, 1], (np.arange(count) + 1) / fps, rtol=0, atol=1e-6), 'frame durations: ' + expected_name)
        for key, value in {'frames':count, 'fps':fps, 'duration_seconds':5.0,
                           'nominal_first_to_last_frame_seconds':(count-1)/fps,
                           'shape_thwc':[count,*shape], 'bytes':path.stat().st_size,
                           'decoded_rgb_sha256':rawsha(decoded)}.items():
            check(media[key] == value, 'output metadata ' + expected_name + ':' + key)
        return decoded

    catalog = read(CATALOG)
    pin(CATALOG, EXPECTED_CATALOG)
    pin(ROOT / 'artifacts/CS689Zhengzhong_background_region_editor_20261130.html', EXPECTED_EDITOR)
    manifest_path = REVIEW / 'manifest.json'
    pin(manifest_path, EXPECTED_MANIFEST)
    manifest = read(manifest_path)
    old_audit_path = ROOT / 'annotations/background_review_20261130/source_audit.json'
    old_audit = read(old_audit_path)
    pin(old_audit_path)
    for path, digest in old_audit['historical_mask_hashes'].items():
        pin(ROOT / path, digest)
    cohorts = {}
    for path, digest in catalog['source_cohort_hashes'].items():
        pin(ROOT / path, digest)
        for row in read(ROOT / path)['cases']:
            check(row['case_id'] not in cohorts, 'unique cohort case: ' + row['case_id'])
            cohorts[row['case_id']] = row
    inventory_path = ROOT / 'annotations/background_review_20261130/source_inventory.json'
    inventory = read(inventory_path)
    pin(inventory_path, catalog['source_inventory_sha256'])
    pin(ROOT / 'annotations/review_tasks.json', inventory['old_review_tasks_sha256'])
    inventory_map = {(r['case_id'],r['view_index']):r for r in inventory['sources']}
    task_map = {(r['case_id'],r['view_index']):r for r in catalog['tasks']}
    check(len(catalog['cases']) == len(manifest['cases']) == 15, '15 cases')
    check([r['case_id'] for r in catalog['cases']] == [r['case_id'] for r in manifest['cases']], 'editor order retained')
    check(set(cohorts) == {r['case_id'] for r in catalog['cases']}, 'exact original cohort population')
    check(manifest['counts'] == {'cases':15,'recorded_droid_cases':10,'provided_example_cases':5,'clean_camera_videos':30,'comparison_videos':15,'exact_editor_pngs':30}, 'manifest counts')
    check(manifest['model_inference_performed'] is False and manifest['gpu_requested'] is False, 'no model/GPU work declared')
    check(manifest['source_inputs_unchanged'] is True and manifest['status'] == 'passed', 'producer completed')
    expected_files = set()
    for ordinal, (case, exported) in enumerate(zip(catalog['cases'],manifest['cases']),1):
        cid = case['case_id']; cohort = cohorts[cid]; selected_frame = int(cohort['start_idx'])
        example = case['source_kind'] == 'published_initial_condition_snapshot'
        dataset = cohort.get('dataset_root', 'third_party/Ctrl-World/dataset_example/droid_subset')
        episode = str(cohort['episode_id'])
        check(selected_frame == case['source_frame_index'] and episode == str(case['episode_id']), 'cohort initial identity: ' + cid)
        if example:
            check(cohort['factual_reference_validated'] is False, 'example remains no factual target: ' + cid)
            check(cohort['initial_snapshot_evidence']['later_video_and_state_provenance_validated'] is False, 'example later provenance unchanged: ' + cid)
            check(exported['physical_origin_and_future_alignment_independently_validated'] is False, 'example label caveat: ' + cid)
        check([v['view_index'] for v in exported['views']] == [0,1], 'both external cameras: ' + cid)
        source_views, clean_views, view_rows = [], [], []
        for view, view_export in enumerate(exported['views']):
            task = task_map[(cid,view)]; old_source = inventory_map[(cid,view)]
            source = ROOT / dataset / 'videos/val' / episode / f'{view}.mp4'
            source_rel = str(source.relative_to(ROOT))
            pin(source, old_source['source_video_sha256'])
            pixels, fps_float, _ = decode(source)
            fps = int(fps_float); count = 5*fps
            check(fps_float == fps == (4 if example else 5), 'native source FPS: ' + cid)
            check(pixels.shape[1:] == (192,320,3) and len(pixels) >= count, 'native source shape/length: ' + cid)
            begin = min(selected_frame, len(pixels)-count)
            offset = selected_frame-begin
            indices = list(range(begin,begin+count))
            source_clip = np.ascontiguousarray(pixels[begin:begin+count])
            check(0 <= offset < count, 'selected image contained: ' + cid)
            check(source_rel == old_source['source_video_path'] == view_export['source_video_path'], 'independent source path: ' + cid)
            for key, value in {'source_video_sha256':sha(source), 'source_total_frames':len(pixels),
                               'source_fps':fps, 'source_frame_indices':indices,
                               'source_slice_rgb_sha256':rawsha(source_clip),
                               'source_per_frame_rgb_sha256':[rawsha(f) for f in source_clip]}.items():
                check(view_export[key] == value, 'source binding ' + cid + ':' + str(view) + ':' + key)
            image_path = ROOT / task['image_path']; pin(image_path, task['image_sha256'])
            still = np.asarray(Image.open(image_path).convert('RGB'))
            check(np.array_equal(source_clip[offset], still), 'source-selected pixels exactly catalog: ' + cid + ':' + str(view))
            check(rawsha(still) == task['image_rgb_sha256'] == view_export['selected_rgb_sha256'], 'selected RGB hash: ' + cid)
            check(view_export['selected_frame_exact_to_catalog_png_before_encoding'] is True, 'selected exact declaration: ' + cid)
            still_name = f'{cid}__view{view}__editor_image.png'
            check(view_export['selected_image_path'] == still_name, 'still filename: ' + cid)
            pin(REVIEW / still_name, task['image_sha256'])
            suffix = 'provided_example_5s' if example else 'recorded_5s'
            filename = f'{cid}__view{view}__{suffix}.mp4'; expected_files.add(filename)
            media = view_export['video']; clean = output_video(media,count,fps,(192,320,3),filename)
            diff = np.abs(clean.astype(np.int16)-source_clip.astype(np.int16))
            errors = diff.mean(axis=(1,2,3))
            check(media['preencode_rgb_sha256'] == rawsha(source_clip), 'exact claimed native encode input: ' + filename)
            check(media['mean_absolute_uint8_compression_difference'] == float(diff.mean()), 'independent mean compression error: ' + filename)
            check(media['max_absolute_uint8_compression_difference'] == int(diff.max()), 'independent max compression error: ' + filename)
            check(media['per_frame_mean_absolute_uint8_compression_difference'] == errors.tolist(), 'independent every-frame error: ' + filename)
            for index, error in enumerate(errors):
                check(error <= MAX_FRAME_MEAN_ABSOLUTE_RGB8_ERROR, 'display content error screen: ' + filename + ':' + str(index))
            source_views.append(source_clip); clean_views.append(clean)
            view_rows.append({'view_index':view,'source_path':source_rel,'source_sha256':sha(source),
                              'source_indices':indices,'selected_source_frame':selected_frame,
                              'selected_clip_frame':offset,'selected_clip_time_seconds':offset/fps,
                              'selected_source_rgb_exact_catalog':True,
                              'source_frame_rgb_sha256':[rawsha(f) for f in source_clip],
                              'output_path':filename,'output_sha256':sha(REVIEW/filename),
                              'decoded_output_rgb_sha256':rawsha(clean),
                              'all_frame_mean_absolute_rgb8_error':errors.tolist(),
                              'mean_absolute_rgb8_error':float(diff.mean()),'max_absolute_rgb8_error':int(diff.max())})
        for key,value in {'editor_order':ordinal,'episode_id':episode,'source_kind':case['source_kind'],
                          'editor_frame_index':selected_frame,'clip_source_begin_inclusive':begin,
                          'clip_source_end_inclusive':begin+count-1,'editor_image_output_frame_index':offset,
                          'editor_image_time_seconds':offset/fps,'fps':fps,'frames':count,
                          'duration_seconds':5.0,'source_frame_span_seconds':(count-1)/fps}.items():
            check(exported[key] == value, 'case metadata ' + cid + ':' + key)
        filename = f'{cid}__both_cameras__{suffix}.mp4'; expected_files.add(filename)
        comp = output_video(exported['comparison_video'],count,fps,(300,664,3),filename)
        check(exported['comparison_layout'] == {'width':664,'height':300,'view0_xy':[8,78],'view1_xy':[336,78],'tile_width':320,'tile_height':192,'resized':False}, 'native composite layout: ' + cid)
        poster = REVIEW / exported['poster_path']; pin(poster,exported['poster_sha256'])
        poster_rgb = np.asarray(Image.open(poster).convert('RGB'))
        tile_rows = []
        for view,x in [(0,8),(1,336)]:
            tile = comp[:,78:270,x:x+320,:]
            expected = source_views[view]
            diff = np.abs(tile.astype(np.int16)-expected.astype(np.int16))
            errors = diff.mean(axis=(1,2,3))
            other_errors = np.abs(tile.astype(np.int16)-source_views[1-view].astype(np.int16)).mean(axis=(1,2,3))
            for index,error in enumerate(errors):
                check(error <= MAX_FRAME_MEAN_ABSOLUTE_RGB8_ERROR, 'composite every-frame native content: ' + cid + ':' + str(view) + ':' + str(index))
                check(error < other_errors[index], 'composite camera identity: ' + cid + ':' + str(view) + ':' + str(index))
            check(np.array_equal(poster_rgb[78:270,x:x+320], expected[offset]), 'poster native selected tile exact: ' + cid + ':' + str(view))
            tile_rows.append({'view_index':view,'all_frame_mean_absolute_rgb8_error':errors.tolist(),
                              'mean_absolute_rgb8_error':float(diff.mean()),'max_absolute_rgb8_error':int(diff.max()),
                              'poster_selected_tile_exact':True,'closer_to_own_camera_every_frame':bool(np.all(errors<other_errors))})
        rows.append({'case_id':cid,'editor_order':ordinal,'fps':fps,'frames':count,'container_seconds':5.0,
                     'first_last_frame_span_seconds':(count-1)/fps,'source_begin':begin,'source_end':begin+count-1,
                     'selected_clip_time_seconds':offset/fps,'views':view_rows,'composite_path':filename,
                     'composite_sha256':sha(REVIEW/filename),'composite_tiles':tile_rows})
    check({p.name for p in REVIEW.glob('*.mp4')} == expected_files and len(expected_files) == 45, 'exact 45 output MP4 inventory')
    for member in manifest['members']:
        path = REVIEW / member['path']
        check(path.is_file() and path.stat().st_size == member['bytes'] and sha(path) == member['sha256'], 'manifest member: ' + member['path'])
    for rel,digest in protected.items():
        check(sha(ROOT/rel) == digest, 'unchanged after audit: ' + rel)
    report = {'status':'passed' if not problems else 'failed','created_utc':datetime.now(timezone.utc).isoformat(),
              'audit_revision_note':'Initial audit mistakenly checked the preserved JSON template hash against its separate JSONL sibling. Expected hash exactly matches annotations/review_tasks.json; pointer corrected, original failed report/script retained. No video or historical artifact changed.',
              'scope':'Independent CPU verification of all 15 source-context inputs, 30 clean camera clips, 15 composites, and exact editor stills; no model, GPU, mask edits, or quantitative scientific reevaluation.',
              'checks':checks,'problems':problems,'output_manifest_sha256':sha(manifest_path),'catalog_sha256':sha(CATALOG),
              'counts':{'cases':15,'single_view_videos':30,'comparison_videos':15,
                        'single_view_frames_checked':sum(r['frames']*2 for r in rows),
                        'composite_frames_checked':sum(r['frames'] for r in rows),
                        'selected_source_frames_exact_to_catalog':30},
              'derivation':'Cohort episode/dataset/start and source decoded frame count/FPS independently determine contiguous window begin=min(start,total_frames-5*fps). Plan intervals were not used to derive expectations.',
              'decoder':'decord CPU, independent from builder mediapy; all decoded source hashes and clean-video compression statistics exactly reproduced.',
              'lossy_display_policy':{'exact_encoded_pixels_claimed':False,'maximum_per_frame_mean_absolute_rgb8_error':MAX_FRAME_MEAN_ABSOLUTE_RGB8_ERROR,
                                     'purpose':'Proportional content-integrity check. Exact native source hashes and stills are distinct from lossy displayed pixels.'},
              'source_contract_interpretation':{'requested_scope':'User explicitly requested original source footage as qualitative context for exploratory region selection.',
                  'conflict_found':False,'reason':'Earlier restrictions govern preserved model conditioning, action traces/factual targets, and earlier blinded-review tasks. They do not prohibit a separately labeled, user-requested qualitative source display.',
                  'five_examples':'Upstream provides new-setup snapshots. Physical recording origin and later image/state provenance are not independently verified; these clips remain provided example source context, not certified real-camera ground truth.',
                  'annotation_effect':'Viewing source futures is newly disclosed exposure. Subsequent masks remain post-output exploratory proposals, not initial-image-blinded or horizon-validated masks.',
                  'historical_source_classes_changed':False,'historical_review_allowed_frames_changed':False,'factual_target_or_model_input_enabled':False,
                  'evidence':['third_party/Ctrl-World/readme.md:106','docs/expansion_design.md:21','src/causal_guidance/data/pilot_inputs.py:3','docs/review_instructions.md:44','docs/review_instructions.md:53','annotations/exploratory_initials/cohort.json:303']},
              'protected_inputs':protected,'cases':rows,'audit_script_sha256':sha(Path(__file__))}
    output = HERE / 'independent_video_verification.json'
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':report['status'],'checks':checks,'problems':problems,'output':str(output),'sha256':sha(output),'counts':report['counts']}),flush=True)
    if problems:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
