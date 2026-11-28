#!/usr/bin/env python3
"""Create separate campaign rows from the completed-campaign atlas registry.

No cross-campaign pooling: repeated strengths, schedules, and replications retain
their own identities. Positive locality deltas mean M2 worsened versus Anchor.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_pilot import file_hash,write_csv
from validate_pilot_artifacts import validate_pilot_artifacts
from causal_guidance.utils.provenance import atomic_json

METRICS=('background_drift_mean','pair_background_difference','outside_mask_change_mean')


def direction_counts(values):
    values=[float(value) for value in values if value is not None]
    return {'n':len(values),'positive':sum(value>0 for value in values),
        'zero':sum(value==0 for value in values),'negative':sum(value<0 for value in values)}


def summarize_campaign_rows(rows):
    """Preserve case, seed and scene denominators without treating frames as units."""
    grouped=defaultdict(dict)
    for row in rows:
        unit=(row['case_id'],row['seed'])
        if row.get('analysis_status')!='valid' or row['method'] in grouped[unit]:
            raise ValueError('Invalid or duplicate scientific unit in campaign summary')
        grouped[unit][row['method']]=row
    units=[]
    for (case,seed),methods in sorted(grouped.items()):
        if not {'M2','B_anchor'}.issubset(methods):raise ValueError('Campaign is missing a paired M2/Anchor comparison')
        a,b=methods['B_anchor'],methods['M2']
        if a['scene_id']!=b['scene_id'] or a['matched_inputs']!=b['matched_inputs'] or a['selected_view']!=b['selected_view']:
            raise ValueError('Within-campaign paired inputs or camera differ')
        units.append({'case_id':case,'seed':seed,'scene_id':a['scene_id'],**{metric:b[metric]-a[metric] for metric in METRICS}})
    cases=[];scenes=[]
    for field,destination in (('case_id',cases),('scene_id',scenes)):
        for identity in sorted({row[field] for row in units}):
            members=[row for row in units if row[field]==identity]
            destination.append({field:identity,'case_seed_units':len(members),
                **{metric:float(np.mean([row[metric] for row in members])) for metric in METRICS}})
    return {'case_seed_units':len(units),'case_windows':len(cases),'declared_scene_labels':len(scenes),
        'contrast_scene_equal_weight':{metric:float(np.mean([row[metric] for row in scenes])) for metric in METRICS},
        'direction_counts':{metric:{'case_seed_units':direction_counts([row[metric] for row in units]),
            'case_means':direction_counts([row[metric] for row in cases]),
            'declared_scene_means':direction_counts([row[metric] for row in scenes])} for metric in METRICS},
        'contrast_unit_rows':units,'contrast_case_rows':cases,'contrast_scene_rows':scenes}


def load_campaign(entry):
    path=(ROOT/entry['run_path']).resolve();summary_path=(ROOT/entry['analysis_summary']).resolve()
    validation=validate_pilot_artifacts(path,verify_video_decode=False)
    run=json.loads((path/'run.json').read_text());summary=json.loads(summary_path.read_text())
    if Path(summary['source_runs']).resolve()!=path:raise ValueError('Registry analysis points to a different executed campaign')
    if summary.get('malformed_records') or summary.get('unmatched_units'):raise ValueError('Cannot display an incomplete campaign analysis')
    declared={(case,seed,method) for case in run['config']['case_ids'] for seed in run['config']['seeds'] for method in run['config']['methods']}
    rows=summary['rows'];keys=[(r['case_id'],r['seed'],r['method']) for r in rows]
    if len(keys)!=len(set(keys)) or set(keys)!=declared or len(rows)!=validation['pairs']:
        raise ValueError('Registry analysis does not cover exactly the declared campaign matrix')
    seen=set()
    for source in summary['provenance']:
        pair=Path(source['metadata_path']).resolve()
        if path not in pair.parents or file_hash(pair)!=source['metadata_sha256']:
            raise ValueError('Summary contains stale or unrelated pair provenance')
        metadata=json.loads(pair.read_text())
        if metadata.get('stage')=='equivalence':continue
        key=(metadata['case_id'],metadata['seed'],metadata['method'])
        if key not in declared or key in seen or metadata['arrays_sha256']!=source['arrays_sha256'] or metadata['source_digest']!=run['source_digest']:
            raise ValueError('Summary pair provenance is duplicated or does not match executed sources')
        seen.add(key)
    if seen!=declared:raise ValueError('Summary lacks hash-pinned pair provenance')
    for name,digest in summary['output_hashes'].items():
        if file_hash(summary_path.parent/name)!=digest:raise ValueError('Analysis CSV changed after evaluation')
    computed=summarize_campaign_rows(rows)
    for metric,actual in computed['contrast_scene_equal_weight'].items():
        if not np.isclose(actual,summary['contrast'][metric]['mean'],atol=1e-12,rtol=0):
            raise ValueError('Declared primary contrast disagrees with raw paired rows')
    factual=sum(row.get('factual_reference_validated',True) for row in rows)
    for row in rows:
        if not row.get('factual_reference_validated',True) and any(row.get(metric) is not None for metric in ('factual_replay_mse','factual_replay_psnr_db','factual_replay_ssim')):
            raise ValueError('Snapshot-only campaign claims factual reference quality')
        if row.get('action_endpoint_error_pixels') is not None:raise ValueError('No calibrated action accuracy is available')
    trace=summary['guidance_trace_summary']['methods']
    applied=sum(item['applied_branch_corrections'] for item in trace.values())
    skipped=sum(item['skipped_branch_corrections'] for item in trace.values())
    if applied!=validation['applied_branch_corrections'] or skipped!=validation['skipped_branch_corrections']:
        raise ValueError('Trace counters disagree with artifact validation')
    return {'campaign_id':entry['campaign_id'],'label':entry['label'],'kind':entry['kind'],
        'run_id':run['run_id'],'run_path':str(path),'run_record_sha256':file_hash(path/'run.json'),
        'source_digest':run['source_digest'],'analysis_summary':str(summary_path),'analysis_summary_sha256':file_hash(summary_path),
        'valid_pairs':len(rows),'methods':run['config']['methods'],'seeds':run['config']['seeds'],
        'requested_step_size':run['config']['guidance']['step_size'],'trust_ratio':run['config']['guidance']['trust_ratio'],
        'guidance_steps':run['config']['guidance']['guidance_steps'],
        'source_roles':sorted({row.get('source_role','legacy_recorded_validation') for row in rows}),
        'action_families':sorted({row.get('action_family','replay_hold') for row in rows}),
        'factual_reference_pairs':factual,'calibrated_action_evaluations':0,
        'physical_scene_independence_verified':False,'applied_branch_corrections':applied,'skipped_branch_corrections':skipped,
        'guidance_trace_summary':summary['guidance_trace_summary'],
        'descriptive_scene_bootstrap_intervals':{metric:summary['contrast'][metric]['descriptive_declared_scene_bootstrap_95_percent'] for metric in METRICS},
        'registry_notes':entry.get('notes',[]),'validation':validation,**computed}


def latex_escape(value):
    return ''.join({'&':r'\&','%':r'\%','_':r'\_','#':r'\#'}.get(char,char) for char in str(value))


def short_label(row):
    identity=row['campaign_id'];kind=row['kind']
    if identity=='baseline_18':return 'Original (0.001)'
    if kind=='strength_sensitivity':return f"Requested step {row['requested_step_size']:g}"
    if 'repeat' in kind or 'repeat' in identity:return 'Same-setting repeat'
    if 'schedule' in kind or 'late' in identity:
        return 'Schedule ('+','.join(str(step) for step in row['guidance_steps'])+')'
    if row['factual_reference_pairs']==0:return 'Initial-only exploration'
    return 'Added recorded windows'


def render_latex(rows):
    lines=[r'% Separate completed campaigns; no cross-campaign pooling. Deltas are M2 minus Anchor.',
        r'% RGB L1 deltas are multiplied by 10^4 for display; positive locality deltas are worse.',
        r'% Mean first within declared scene labels, then equal-weight labels. Independence is unverified.',
        r'\begin{tabular}{lrrrrr}',r'\toprule',
        r'Campaign & Pairs & Windows & $\Delta D_{\rm bg}$ & $\Delta D_{\rm pair}$ & $\Delta C_{\rm out}$ \\',
        r' & & & \multicolumn{3}{c}{RGB L1 difference $\times 10^{4}$} \\',r'\midrule']
    for row in rows:
        values=' & '.join(f"{row['contrast_scene_equal_weight'][metric]*1e4:+.3f}" for metric in METRICS)
        lines.append(f"{latex_escape(short_label(row))} & {row['valid_pairs']} & {row['case_windows']} & {values}" + r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    return '\n'.join(lines)+'\n'


def build(manifest,output):
    manifest,output=Path(manifest).resolve(),Path(output).resolve();registry=json.loads(manifest.read_text())
    entries=registry['campaigns'];ids=[entry['campaign_id'] for entry in entries]
    paths=[(ROOT/entry['run_path']).resolve() for entry in entries]
    if len(ids)!=len(set(ids)) or len(paths)!=len(set(paths)):raise ValueError('Campaign registry repeats an ID or executed run')
    if not entries:raise ValueError('No completed campaigns registered')
    output.mkdir(parents=True,exist_ok=True);rows=[load_campaign(entry) for entry in entries]
    (output/'campaign_comparison.tex').write_text(render_latex(rows))
    flat=[]
    for row in rows:
        flat.append({key:row[key] for key in ('campaign_id','kind','run_id','valid_pairs','case_windows','case_seed_units','declared_scene_labels',
            'requested_step_size','factual_reference_pairs','applied_branch_corrections','skipped_branch_corrections')}
            | row['contrast_scene_equal_weight'])
    write_csv(output/'campaign_comparison.csv',flat)
    result={'status':'completed','registry_path':str(manifest),'registry_sha256':file_hash(manifest),
        'analysis_code_sha256':file_hash(__file__),'campaigns':rows,'campaign_count':len(rows),
        'artifact_inventory':{'completed_scientific_method_pairs':sum(row['valid_pairs'] for row in rows),
            'generated_branches':2*sum(row['valid_pairs'] for row in rows),
            'display_video_files':6*sum(row['valid_pairs'] for row in rows),
            'display_video_definition':'Six camera-video files per pair (two branches × three views)',
            'unique_case_window_ids':sorted({case['case_id'] for row in rows for case in row['contrast_case_rows']}),
            'unique_case_windows':len({case['case_id'] for row in rows for case in row['contrast_case_rows']}),
            'interpretation':'Administrative artifact counts only; repeated settings remain separate and videos are not independent observations'},
        'cross_campaign_pooled_estimate':None,'primary_contrast':'M2_minus_B_anchor',
        'interpretation':['Each row is a separately completed campaign; repeated strengths, seeds and schedules do not add independent cases',
            'Positive background-drift or between-branch background difference means M2 is worse than Anchor',
            'Outside-mask image change is descriptive and does not measure action accuracy',
            'Case-window and declared-scene direction counts are separate; physical independence is unverified',
            'Only completed validated registry entries appear; failed attempts and resource costs remain in the experiment ledger'],
        'output_hashes':{name:file_hash(output/name) for name in ('campaign_comparison.csv','campaign_comparison.tex')}}
    atomic_json(output/'campaign_comparison.json',result);return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'reports/milestone2/case_atlas/campaigns.json')
    parser.add_argument('--output',type=Path,default=ROOT/'docs/environment/campaign_comparison');args=parser.parse_args(argv)
    result=build(args.manifest,args.output)
    print(json.dumps({'status':result['status'],'campaigns':result['campaign_count'],'output':str(args.output)}));return 0


if __name__=='__main__':raise SystemExit(main())
