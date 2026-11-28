#!/usr/bin/env python3
"""Render descriptive paired controls from completed saved evidence only."""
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
    project = args.project_root.resolve()
    report = Path(__file__).resolve().parent
    run = args.run.resolve()
    sys.path.insert(0, str(project / 'src'))
    from causal_guidance.sampling.paired import validate_paired_artifacts
    record = json.loads((run / 'run.json').read_text())
    if record.get('status') != 'completed' or record.get('evidence_type') != 'model_paired_diagnostic':
        raise SystemExit('A completed paired diagnostic is required')
    metrics = validate_paired_artifacts(run)
    review = project / 'docs/environment/paired_review'
    summary = json.loads((review / 'summary.json').read_text())
    if summary['run_id'] != record['run_id']:
        raise SystemExit('Paired summary belongs to another run')
    if metrics['guidance_enabled'] or metrics['action_metrics_enabled'] or metrics['mask_metrics_enabled']:
        raise SystemExit('This report adapter describes an unguided, uncalibrated diagnostic only')
    job_path = project / 'manifests/jobs' / f"{metrics['slurm_job_id']}.json"
    accounting = json.loads(job_path.read_text())['accounting']
    if not accounting['accounting_final'] or accounting['scheduler_state'] != 'COMPLETED':
        raise SystemExit('Final completed accounting is required before reporting cost')
    for folder in ('figures', 'evidence', 'tables'):
        (report / folder).mkdir(exist_ok=True)
    sources = {
        run / 'run.json': 'evidence/paired_run.json',
        run / 'paired_metrics.json': 'evidence/paired_metrics.json',
        review / 'summary.json': 'evidence/paired_summary.json',
        review / 'full_image_difference_future_slots.csv': 'tables/paired_future_slot_difference.csv',
        review / 'requested_and_effective_actions.csv': 'tables/paired_requested_effective_actions.csv',
        job_path: 'evidence/paired_job_accounting.json',
    }
    provenance = []
    for source, dest in sources.items():
        data = source.read_bytes()
        shutil.copyfile(source, report / dest)
        provenance.append({'source': str(source), 'report_copy': dest,
                           'sha256': hashlib.sha256(data).hexdigest()})
    values = {(row['noise_coupling'], row['view_index']): row['mean_future_full_image_l1_float01']
              for row in summary['whole_image_l1_by_coupling_and_view']}
    if set(values) != {(noise, view) for noise in ('shared', 'independent') for view in range(3)}:
        raise SystemExit('Expected both noise controls for all three views')
    rows = [r'\begin{tabular}{lrr}', r'\toprule', r'View & Shared A & Independent B\\', r'\midrule']
    for view, label in enumerate(('External 1', 'External 2', 'Wrist')):
        rows.append(f"{label} & {values['shared',view]:.5f} & {values['independent',view]:.5f}\\\\")
    rows.extend((r'\bottomrule', r'\end{tabular}'))
    (report / 'tables/paired_difference.tex').write_text('\n'.join(rows) + '\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.size': 8.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 8.5,
                         'ytick.labelsize': 8, 'legend.fontsize': 8})
    fig, ax = plt.subplots(figsize=(3.35, 2.25), layout='constrained')
    x = np.arange(3)
    for offset, name, color, label in (
        (-.18, 'shared', '#377eb8', 'Shared noise A'),
        (.18, 'independent', '#e69f00', 'Independent hold noise B')):
        heights = [values[name, view] for view in range(3)]
        bars = ax.bar(x + offset, heights, width=.34, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.3f}' for v in heights], padding=2, fontsize=7)
    ax.set_xticks(x, ['External 1', 'External 2', 'Wrist'])
    ax.set_ylim(0, .061)
    ax.set_ylabel('Mean |replay − hold| (RGB [0,1])')
    ax.legend(frameon=False, loc='upper left')
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, color='#dddddd', linewidth=.5)
    ax.set_axisbelow(True)
    png = report / 'figures/paired_noise_difference.png'
    pdf = report / 'figures/paired_noise_difference.pdf'
    fig.savefig(png, dpi=220)
    fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    manifest = {'kind': 'paired_unguided_report_snapshot', 'run_id': record['run_id'],
                'sources': provenance, 'unique_cases': metrics['unique_cases'],
                'physical_scene_count': metrics['physical_scene_count'], 'seeds': metrics['seeds'],
                'denoising_calls': len(metrics['calls']), 'future_slots': metrics['future_slots'],
                'guidance_enabled': False, 'human_review': 'unreviewed',
                'interpretation': summary['interpretation'],
                'figures': [{'path': str(p.relative_to(report)),
                             'sha256': hashlib.sha256(p.read_bytes()).hexdigest()} for p in (png, pdf)]}
    (report / 'evidence/paired_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'run_id': record['run_id'], 'calls': len(metrics['calls']),
                      'allocated_gpu_hours': accounting['allocated_gpu_hours']}))


if __name__ == '__main__':
    main()
