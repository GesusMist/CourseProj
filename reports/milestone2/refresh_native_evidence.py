#!/usr/bin/env python3
"""Assemble a fixed native smoke diagnostic from saved, validated arrays only."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    project = args.project_root.resolve()
    report = Path(__file__).resolve().parent
    run = args.run.resolve()
    sys.path.insert(0, str(project / 'src'))
    from causal_guidance.backbone.ctrl_world_adapter import validate_native_artifacts
    record = json.loads((run / 'run.json').read_text())
    if record.get('status') != 'completed' or record.get('evidence_type') != 'model_native_smoke':
        raise SystemExit('A completed native smoke record is required')
    metrics = validate_native_artifacts(run)
    summary_path = project / 'docs/environment/native_review/summary.json'
    summary = json.loads(summary_path.read_text())
    if Path(summary['source_run']).resolve() != run:
        raise SystemExit('Decoder summary belongs to a different run')
    if metrics['episode_id'] != '899' or metrics['start_idx'] != 8 or summary['repeat'] != 0:
        raise SystemExit('This report figure uses the fixed subset episode899/start8/repeat0')
    for folder in ('figures', 'evidence', 'tables'):
        (report / folder).mkdir(exist_ok=True)
    sources = {
        run / 'run.json': 'evidence/native_run.json',
        run / 'native_metrics.json': 'evidence/native_metrics.json',
        summary_path: 'evidence/native_decoder_summary.json',
        summary_path.parent / 'decoder_future_slot_mae.csv': 'tables/decoder_future_slot_mae.csv',
        project / 'manifests/jobs' / f"{metrics['slurm_job_id']}.json": 'evidence/native_job_accounting.json',
        project / 'manifests/assets.jsonl': 'evidence/assets.jsonl',
    }
    copied = []
    for source, dest in sources.items():
        data = source.read_bytes()
        shutil.copyfile(source, report / dest)
        copied.append({'source': str(source.relative_to(project)) if source.is_relative_to(project) else str(source),
                       'report_copy': dest, 'sha256': hashlib.sha256(data).hexdigest()})
    with np.load(run / 'repeat_00/native_arrays.npz', allow_pickle=False) as data:
        original = data['reference_original_uint8']
        frame_indices = data['frame_indices']
    with np.load(run / 'repeat_00/decoder_diagnostic.npz', allow_pickle=False) as data:
        legacy = np.clip(data['legacy_raw_vae'].astype(np.float32) / 2 + .5, 0, 1)
        safe = np.clip(data['sequence_safe_raw_vae'].astype(np.float32) / 2 + .5, 0, 1)
    if original.shape != (3, 5, 192, 320, 3) or legacy.shape != (3, 5, 3, 192, 320):
        raise SystemExit('Unexpected view/time/image layout')
    if not np.isfinite(legacy).all() or not np.isfinite(safe).all():
        raise SystemExit('Nonfinite native figure inputs')
    generated = [(x.transpose(0, 1, 3, 4, 2) * 255).astype(np.uint8) for x in (legacy, safe)]
    canvas = Image.new('RGB', (1040, 490), 'white')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=20)
        small = ImageFont.load_default(size=17)
    except TypeError:
        font = small = ImageFont.load_default()
    draw.text((8, 6), 'Episode 899 | start 8 | seed 20261031 | exterior_1_left | no guidance', fill='black', font=font)
    draw.text((8, 33), 'Human review pending. The two generated columns use identical unguided latents.', fill='#a71919', font=small)
    labels = ['Recorded original', 'Generated: legacy', 'Same latents: safe']
    for col, label in enumerate(labels):
        draw.text((80 + col * 320 + 8, 62), label, fill='black', font=font)
    for row, slot in enumerate((1, 4)):
        y = 93 + row * 197
        draw.text((6, y + 70), f'+{slot / 5:.1f}s', fill='black', font=font)
        for col, frames in enumerate([original] + generated):
            canvas.paste(Image.fromarray(frames[0, slot]), (80 + col * 320, y))
    figure = report / 'figures/native_decoder_compact.png'
    canvas.save(figure)
    lines = [r'\begin{tabular}{lrr}', r'\toprule', r'Measure & First & Repeat\\', r'\midrule']
    for label, key in [('Replay load/encode (s)', 'encoding_seconds'),
                       ('Native forward (s)', 'native_forward_total_seconds'),
                       ('Latent sampling (s)', 'denoising_seconds')]:
        lines.append(f"{label} & {metrics['runs'][0][key]:.2f} & {metrics['runs'][1][key]:.2f}\\\\")
    lines += [r'\bottomrule', r'\end{tabular}']
    (report / 'tables/native_cost.tex').write_text('\n'.join(lines) + '\n')
    rows = [r'\begin{tabular}{lr}', r'\toprule', r'View & Future-slot decoder MAE\\', r'\midrule']
    for item in summary['view_means']:
        camera = item['camera'].replace('_', r'\_')
        rows.append(f"{camera} & {item['mean_mae_clamped_float01']:.5f}\\\\")
    rows += [r'\bottomrule', r'\end{tabular}']
    (report / 'tables/native_decoder_mae.tex').write_text('\n'.join(rows) + '\n')
    manifest = {'kind': 'completed_native_smoke_report_snapshot', 'run_id': record['run_id'],
                'slurm_job_id': metrics['slurm_job_id'], 'sources': copied,
                'figure': {'path': 'figures/native_decoder_compact.png',
                           'sha256': hashlib.sha256(figure.read_bytes()).hexdigest(),
                           'view_index': 0, 'slots': [1, 4],
                           'processed_frame_indices': [int(frame_indices[i]) for i in (1, 4)],
                           'repeat': 0, 'selection_rule': 'Fixed presentation subset: exterior1, first and last future slots; full gallery retains all views and slots',
                           'display': 'Original uint8; generated FP32 rawVAE/2+0.5 clamped to [0,1], multiplied255 then uint8 truncation; no image resizing'},
                'human_review': 'unreviewed',
                'timing_scope': {'encoding_seconds': 'get_traj_info: replay video/state loading and VAE encoding 68 slots per view, not solely the initial conditioning image',
                                 'native_forward_total_seconds': 'forward_wm: latent pipeline plus legacy decoding of generated/reference frames',
                                 'denoising_seconds': 'Historical metric name: entire latent pipeline call, including conditioning preparation, added time IDs, scheduler setup, latent initialization, denoising loop and final hooks; not pure denoising-loop time'},
                'supports': 'Native execution and decoder sensitivity only; not guidance gains or calibrated action correctness'}
    (report / 'evidence/native_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'run_id': record['run_id'], 'figure': str(figure)}))


if __name__ == '__main__':
    main()
