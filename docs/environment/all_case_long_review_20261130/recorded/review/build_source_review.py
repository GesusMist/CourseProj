#!/usr/bin/env python3
"""Build five-second local source-video context for the existing region editor.

CPU-only display extraction. No model calls, masks, or scientific scores change.
"""
from __future__ import annotations
import argparse
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys

import imageio_ffmpeg
import mediapy
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
CATALOG = ROOT / 'annotations/background_review_20261130/catalog.json'
INVENTORY = ROOT / 'annotations/background_review_20261130/source_inventory.json'
PLAN = HERE.parent / 'source_context_plan.json'
PLAN_SHA = '2f70e9b9c4fc3dcc50507b38005bdd6cc9dd1a1c0fd0feaa7c1fc2a1ae62ec83'
FONT = Path('/usr/share/fonts/dejavu/DejaVuSans.ttf')
EXPECTED_CATALOG = '77073c721951e915c8bd'
SOURCE_KIND = {
    'observed_initial': 'Recorded DROID source video',
    'published_initial_condition_snapshot': 'Provided example source video',
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rawsha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def save_video(path: Path, frames: np.ndarray, fps: int) -> dict:
    mediapy.write_video(path, frames, fps=fps, codec='h264', crf=12,
                        encoded_format='yuv420p',
                        ffmpeg_args=['-threads', '1', '-movflags', '+faststart'])
    decoded = mediapy.read_video(path)
    assert decoded.shape == frames.shape, (path, decoded.shape, frames.shape)
    assert decoded.metadata.num_images == len(frames)
    assert decoded.metadata.fps == fps
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-i', str(path)],
                           capture_output=True, text=True)
    stream = [s.strip() for s in probe.stderr.splitlines() if 'Video:' in s]
    assert len(stream) == 1 and 'h264' in stream[0] and 'yuv420p' in stream[0], stream
    diff = np.abs(decoded.astype(np.int16) - frames.astype(np.int16))
    return {
        'path': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size,
        'frames': len(frames), 'fps': fps, 'duration_seconds': len(frames) / fps,
        'nominal_first_to_last_frame_seconds': (len(frames) - 1) / fps,
        'shape_thwc': list(frames.shape), 'preencode_rgb_sha256': rawsha(frames),
        'decoded_rgb_sha256': rawsha(decoded), 'codec_description': stream[0],
        'encoding': 'H.264, yuv420p, CRF 12, lossy display encoding',
        'mean_absolute_uint8_compression_difference': float(diff.mean()),
        'max_absolute_uint8_compression_difference': int(diff.max()),
        'per_frame_mean_absolute_uint8_compression_difference': diff.mean(axis=(1, 2, 3)).tolist(),
    }


def composite(case: dict, number: int, views: list[np.ndarray], fps: int, begin: int, selected: int) -> np.ndarray:
    font = ImageFont.truetype(str(FONT), 16)
    small = ImageFont.truetype(str(FONT), 13)
    title = ImageFont.truetype(str(FONT), 18)
    frames = []
    for i in range(len(views[0])):
        image = Image.new('RGB', (664, 300), '#f3f6f9')
        draw = ImageDraw.Draw(image)
        draw.text((12, 8), f'{number}. Episode {case["episode_id"]} | editor frame {case["source_frame_index"]}',
                  font=title, fill='#142d3d')
        draw.text((570, 10), f'{i / fps:.2f} s', font=font, fill='#142d3d')
        draw.text((12, 34), SOURCE_KIND[case['source_kind']], font=small, fill='#405b6b')
        draw.text((12, 54), 'Camera 0', font=font, fill='#142d3d')
        draw.text((344, 54), 'Camera 1', font=font, fill='#142d3d')
        image.paste(Image.fromarray(views[0][i]), (8, 78))
        image.paste(Image.fromarray(views[1][i]), (336, 78))
        label = (f'Editor image shown now | source frame {begin+i}' if i == selected else
                 f'Editor image at {selected/fps:.1f} s | source frame {begin+i}')
        draw.text((12, 279), label, font=small, fill='#007b74' if i == selected else '#405b6b')
        frames.append(np.asarray(image))
    return np.stack(frames)


def make_index(out: Path, cases: list[dict]) -> None:
    cards = []
    links = []
    for c in cases:
        cid = c['case_id']; n = c['editor_order']; title = f'{n}. Episode {c["episode_id"]} · frame {c["editor_frame_index"]}'
        links.append(f'<a href="#{cid}">{html.escape(title)}</a>')
        context = ('<p class="limit">Provided example footage for visual context. Its physical origin and future alignment have not been independently validated.</p>'
                   if c['source_kind'] != 'observed_initial' else '')
        offset = (f'The editor image appears at <strong>{c["editor_image_time_seconds"]:.1f} seconds</strong> in this clip.'
                  if c['editor_image_time_seconds'] else 'The clip starts at the editor image.')
        cameras = ' · '.join(f'<a href="{v["video"]["path"]}">Camera {v["view_index"]} MP4</a>' for v in c['views'])
        stills = ' · '.join(f'<a href="{v["selected_image_path"]}">Camera {v["view_index"]} editor still</a>' for v in c['views'])
        cards.append(f'''<article id="{cid}"><h2>{html.escape(title)}</h2>
<p class="tag">{html.escape(c['display_source_label'])} · 5 seconds</p><p>{offset}</p>
<video controls preload="none" playsinline poster="{c['poster_path']}"><source src="{c['comparison_video']['path']}" type="video/mp4"></video>
<p><a href="{c['comparison_video']['path']}">Open both-camera MP4</a> · {cameras}</p><p class="small">{stills}</p>{context}</article>''')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self' file:; media-src 'self' file:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Five-second source videos for region selection</title><style>
*{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#172e3f;font:16px/1.5 system-ui,sans-serif}header{background:#142d3d;color:white;padding:28px max(24px,calc((100vw - 1400px)/2))}h1{font-size:28px;margin:0 0 8px}header p{margin:5px 0;max-width:1100px}main{max-width:1440px;margin:auto;padding:24px}aside{background:white;border:1px solid #cbd9e1;border-radius:10px;padding:18px;margin-bottom:24px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:22px}article{background:white;border:1px solid #cbd9e1;border-radius:10px;padding:16px;scroll-margin-top:12px}h2{font-size:20px;margin:0 0 4px}p{margin:8px 0}video{display:block;width:100%;height:auto;background:#142d3d;border-radius:6px}.tag,.small{font-size:14px;color:#486371}a{color:#006c68;text-underline-offset:3px}.limit{background:#fff4dc;border-radius:6px;padding:10px;font-size:14px}nav{display:flex;flex-wrap:wrap;gap:6px 16px}nav a{font-size:14px}footer{padding:24px 0;font-size:14px;color:#486371}@media(max-width:850px){.grid{grid-template-columns:1fr}header{padding:24px}h1{font-size:24px}main{padding:16px}}
</style><header><h1>Five-second source videos for region selection</h1><p>Watch the camera context, then return to the region editor to draw your selection. These are source-video clips, with no model predictions or mask overlays.</p><p>The case numbers match the editor. Start with cases 1–3; one suitable camera per case is enough.</p></header><main>
<aside><p><strong>Find the same image:</strong> most clips begin at the editor still. Case 2 shows it at 1.4 seconds; case 6 at 3.4 seconds, because little footage follows those images.</p><p>Cases 11–15 are provided example footage for visual context; their origin and future alignment are not independently validated.</p><details><summary>Jump to a case</summary><nav>''' + ''.join(links) + '''</nav></details></aside><div class="grid">''' + ''.join(cards) + '''</div><footer>Each file runs for five seconds at its source frame rate. Camera clips keep the original image size; labels are outside the images in the two-camera comparison. Ordinary MP4 links work if this page's video player does not. Watch for moving arms, objects, occlusions, reflections and shadows before choosing a region. The recorded motion does not prove a region stays unchanged under every alternative action.</footer></main></html>'''
    (out/'index.html').write_text(page)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', action='store_true')
    args = ap.parse_args()
    if not args.build:
        print('Use --build to create the local source context review; ZIP publication is separate.'); return
    out = HERE/'review'
    if out.exists():
        raise SystemExit(f'Refusing to overwrite existing review: {out}')
    out.mkdir(parents=True)
    pins = {}
    def pin(p: Path, expected: str | None = None) -> str:
        digest = sha(p)
        if expected is not None and digest != expected:
            raise RuntimeError(f'Changed input: {p}')
        pins[str(p)] = digest
        return digest
    catalog_sha = pin(CATALOG); inventory_sha = pin(INVENTORY)
    plan_sha = pin(PLAN, PLAN_SHA); plan = json.loads(PLAN.read_text())
    assert plan['status'] == 'passed'
    assert plan['catalog_sha256'] == catalog_sha
    plan_map = {(s['case_id'], s['view_index']):s for s in plan['tasks']}
    catalog = json.loads(CATALOG.read_text()); inventory = json.loads(INVENTORY.read_text())
    assert catalog['pack_id'].endswith(EXPECTED_CATALOG)
    assert catalog['source_inventory_sha256'] == inventory_sha
    assert inventory['status'] == 'passed'
    assert len(catalog['cases']) == 15 and len(catalog['tasks']) == 30
    source_map = {(s['case_id'], s['view_index']):s for s in inventory['sources']}
    task_map = {(t['case_id'], t['view_index']):t for t in catalog['tasks']}
    encoder = Path(imageio_ffmpeg.get_ffmpeg_exe()); pin(encoder); pin(FONT); pin(Path(__file__))
    mediapy.set_ffmpeg(str(encoder))
    cache = {}; result = []
    for number, case in enumerate(catalog['cases'], 1):
        cid = case['case_id']; frame = case['source_frame_index']
        example = case['source_kind'] == 'published_initial_condition_snapshot'
        fps = 4 if example else 5; count = fps*5
        begin = {'official_1799_start23':16, 'official_899_start113':96}.get(cid, frame)
        selected = frame-begin
        assert 0 <= selected < count
        suffix = 'provided_example_5s' if example else 'recorded_5s'
        views = []; records = []
        for view in [0,1]:
            source = source_map[(cid,view)]; task = task_map[(cid,view)]; planned = plan_map[(cid,view)]
            assert planned['context_frame_indices'] == list(range(begin,begin+count))
            assert planned['source_metadata_fps'] == fps
            assert planned['selected_clip_frame_offset'] == selected
            assert planned['source_path'] == source['source_video_path']
            assert planned['source_sha256'] == source['source_video_sha256']
            video_path = ROOT/source['source_video_path']; image_path = ROOT/task['image_path']
            pin(video_path, source['source_video_sha256']); pin(image_path, task['image_sha256'])
            if str(video_path) not in cache:
                cache[str(video_path)] = mediapy.read_video(video_path)
            all_frames = cache[str(video_path)]
            assert all_frames.metadata.fps == fps
            assert all_frames.metadata.num_images == len(all_frames)
            assert all_frames.shape[1:] == (192,320,3) and all_frames.dtype == np.uint8
            clip = np.ascontiguousarray(all_frames[begin:begin+count])
            assert clip.shape == (count,192,320,3), (cid,view,clip.shape)
            assert [rawsha(f) for f in clip] == planned['decoded_context_rgb_sha256s']
            initial = np.asarray(Image.open(image_path).convert('RGB'))
            assert np.array_equal(clip[selected], initial), (cid,view,'selected still mismatch')
            assert rawsha(initial) == task['image_rgb_sha256'] == source['decoded_rgb_sha256']
            still_name = f'{cid}__view{view}__editor_image.png'
            shutil.copyfile(image_path, out/still_name)
            assert sha(out/still_name) == task['image_sha256']
            media = save_video(out/f'{cid}__view{view}__{suffix}.mp4', clip, fps)
            views.append(clip)
            records.append({'view_index':view, 'camera_name':task['camera_name'],
                'source_video_path':source['source_video_path'],'source_video_sha256':source['source_video_sha256'],
                'source_total_frames':len(all_frames),'source_fps':fps,
                'source_frame_indices':list(range(begin,begin+count)),
                'source_slice_rgb_sha256':rawsha(clip),
                'source_per_frame_rgb_sha256':[rawsha(f) for f in clip],
                'selected_frame_exact_to_catalog_png_before_encoding':True,
                'selected_image_path':still_name,'selected_image_sha256':task['image_sha256'],
                'selected_rgb_sha256':rawsha(initial),'video':media})
        assembled = composite(case, number, views, fps, begin, selected)
        media = save_video(out/f'{cid}__both_cameras__{suffix}.mp4', assembled, fps)
        poster = f'{cid}__selected_frame_comparison.png'; Image.fromarray(assembled[selected]).save(out/poster)
        result.append({'editor_order':number,'case_id':cid,'episode_id':case['episode_id'],
            'source_kind':case['source_kind'],'display_source_label':SOURCE_KIND[case['source_kind']],
            'editor_frame_index':frame,'clip_source_begin_inclusive':begin,
            'clip_source_end_inclusive':begin+count-1,'editor_image_output_frame_index':selected,
            'editor_image_time_seconds':selected/fps,'fps':fps,'frames':count,'duration_seconds':5.0,
            'source_frame_span_seconds':(count-1)/fps,
            'physical_origin_and_future_alignment_independently_validated':False if example else None,
            'usage':'Visual context for post-output exploratory region selection only; not a new factual evaluation reference.',
            'views':records,'comparison_video':media,'comparison_layout':{'width':664,'height':300,
                'view0_xy':[8,78],'view1_xy':[336,78],'tile_width':320,'tile_height':192,'resized':False},
            'poster_path':poster,'poster_sha256':sha(out/poster)})
        print(f'Built {number}/15: {cid}, {count} frames at {fps} FPS; editor image at {selected/fps:.1f} s', flush=True)
    make_index(out,result)
    readme = '''FIVE-SECOND SOURCE VIDEOS FOR REGION SELECTION

Open index.html, or open any MP4 directly in a video player. The 15 case numbers
match the background-region editor. This folder contains 30 clean single-camera
clips, 15 labeled two-camera comparisons, and the exact editor PNG stills.
All clips are actual consecutive decoded source frames; no model predictions,
interpolated frames, duplicated padding, slower playback, or mask overlays.

Timing:
- Ten recorded DROID cases: 25 frames at their native 5 FPS (5-second playback;
  source frame centers span 4.8 seconds).
- Case 2, episode 1799/frame23: source frames16..40; the editor image is at1.4s.
- Case 6, episode899/frame113: source frames96..120; the editor image is at3.4s.
  These two intervals begin before the editor still because there are fewer than
  25 recorded frames remaining after it. They are context clips, not five-second
  futures starting at the still.
- Other eight recorded cases start at their editor still and use25frames.
- Five provided-example cases: source frames0..19 at native4FPS (5-second
  playback; frame centers span4.75seconds). Their physical recording origin and
  later video/state alignment have not been independently validated. These are
  provided example source videos for visual context, not verified ground truth.

The single-camera MP4s keep native320x192 pixels. Composite labels sit outside
unaltered native-size tiles. H.264/yuv420p CRF12 encoding is lossy; use the included
original PNG for the exact editor still. Every selected decoded source frame was
checked pixel-exact against that PNG before encoding. Source images/videos remain
unchanged. The manifest records source intervals, rates, hashes, encoding details,
per-frame compression differences, and source-preservation checks.

Watching these videos may help identify moving arms/objects, occlusions, shadows
and reflections. It does not establish that a region remains unaffected under an
alternative action. These clips do not change old masks, results, eligible cases,
guidance targets, or the five examples' unavailable factual-evaluation status.
New selections remain post-output exploratory proposals and need separate review.

All files work locally; no server or HPRC connection is needed. No GPU or model
inference was used to build this context review.
'''
    (out/'README.txt').write_text(readme)
    shutil.copyfile(Path(__file__),out/'build_source_review.py')
    shutil.copyfile(PLAN,out/'source_context_plan.json')
    dump(out/'catalog_provenance.json',{'catalog':str(CATALOG.relative_to(ROOT)),'catalog_sha256':catalog_sha,
        'inventory':str(INVENTORY.relative_to(ROOT)),'inventory_sha256':inventory_sha,'pack_id':catalog['pack_id']})
    for path,digest in pins.items():
        assert sha(Path(path)) == digest, ('input changed during build',path)
    manifest = {'kind':'five_second_source_video_context_review','status':'passed',
        'created_utc':datetime.now(timezone.utc).isoformat(),'cases':result,
        'counts':{'cases':15,'recorded_droid_cases':10,'provided_example_cases':5,
                  'clean_camera_videos':30,'comparison_videos':15,'exact_editor_pngs':30},
        'model_inference_performed':False,'gpu_requested':False,'source_inputs_unchanged':True,
        'inputs':pins,'catalog_sha256':catalog_sha,'source_inventory_sha256':inventory_sha,'source_context_plan_sha256':plan_sha,
        'build_script_sha256':sha(Path(__file__)),
        'software':{'python':sys.version.split()[0],'numpy':np.__version__,
                    'mediapy':mediapy.__version__,'ffmpeg_path':str(encoder),'ffmpeg_sha256':sha(encoder)},
        'members':[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)}
                   for p in sorted(out.rglob('*')) if p.is_file()],
        'notes':['Manifest excludes its own checksum.','Single-view MP4s are lossy display encodes of native-size source crops.',
                 'No future frame is introduced into model conditioning or evaluation.',
                 'Five example origins and future alignments remain unvalidated.']}
    dump(out/'manifest.json',manifest)
    print(json.dumps({'status':'passed','output':str(out),'manifest_sha256':sha(out/'manifest.json'),
                      'video_files':45,'members_including_manifest':len(manifest['members'])+1},indent=2))


if __name__ == '__main__':
    main()
