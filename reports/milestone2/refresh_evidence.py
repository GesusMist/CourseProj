#!/usr/bin/env python3
"""Refresh report inputs from completed local evidence, without model execution."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    project = args.project_root.resolve()
    report = Path(__file__).resolve().parent
    for folder in ('evidence', 'figures', 'tables'):
        (report / folder).mkdir(exist_ok=True)
    paths = {
        'docs/environment/example_metadata_audit.json': 'evidence/example_metadata_audit.json',
        'docs/environment/latest_cpu_validation.json': 'evidence/cpu_validation.json',
        'docs/environment/cpu_validation.json': 'evidence/initial_cpu_validation.json',
        'annotations/candidate_initial_frames.json': 'evidence/candidate_initial_frames.json',
        'annotations/candidate_initial_frames.png': 'figures/recorded_candidate_inputs.png',
    }
    provenance = []
    for source, dest in paths.items():
        path = project / source
        if not path.is_file():
            raise SystemExit(f'Report refresh blocked: missing {source}')
        data = path.read_bytes()
        shutil.copyfile(path, report / dest)
        provenance.append({'source': source, 'report_copy': dest, 'sha256': hashlib.sha256(data).hexdigest()})
    meta = json.loads((report / 'evidence/example_metadata_audit.json').read_text())
    cpu = json.loads((report / 'evidence/cpu_validation.json').read_text())
    review = json.loads((report / 'evidence/candidate_initial_frames.json').read_text())
    assert meta['audit_type'] == 'real_asset_metadata_only_not_model_execution'
    assert cpu['evidence_type'] in ('synthetic_test_only', 'cpu_software_validation_not_model_experiment')
    assert not cpu['gpu_inference_performed']
    assert review['review_status'] == 'unreviewed' and not review['model_outputs']
    assert cpu['successful'] and cpu['passed'] == cpu['tests_run']
    episodes = sorted(meta['episodes'], key=lambda row: row['episode_id'])
    for episode in episodes:
        assert episode['states_match_every_third_observation_exactly']
        assert episode['physical_scene_id'] is None
        assert len(episode['videos']) == 3
        for video in episode['videos']:
            assert (video['width'], video['height'], video['container_fps']) == (320, 192, 5)
            assert video['sample_count'] == episode['state_count']
    lines = [r'\begin{tabular}{rrr}', r'\toprule',
             r'Episode & Frames per view & Raw observations\\', r'\midrule']
    for episode in episodes:
        lines.append(f"{episode['episode_id']} & {episode['state_count']} & {episode['raw_length']}\\\\")
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (report / 'tables/recorded_inputs.tex').write_text('\n'.join(lines) + '\n')
    counts = {'AuditedEpisodeCount': len(episodes),
              'AuditedContainerCount': sum(len(row['videos']) for row in episodes),
              'CpuTestCount': cpu['tests_run'], 'CpuSkipCount': cpu['skipped'],
              'CpuFailureCount': cpu['failures'], 'CpuErrorCount': cpu['errors']}
    (report / 'tables/evidence_counts.tex').write_text(''.join(
        f'\\newcommand{{\\{key}}}{{{value}}}\n' for key, value in counts.items()))
    (report / 'evidence/manifest.json').write_text(json.dumps({
        'kind': 'report_evidence_snapshot_no_model_results', 'files': provenance,
        'counts': counts,
    }, indent=2) + '\n')
    print(json.dumps(counts, sort_keys=True))


if __name__ == '__main__':
    main()
