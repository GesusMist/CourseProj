#!/usr/bin/env python3
"""Separate same-setting repeat or post-hoc guidance-schedule comparison."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import hashlib
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_sensitivity import (archived_core_hashes,saved_sigmas,match_campaigns,cached_input_matches,
    first_gradient_changes,first_forward_scalar_match,realized_step_summary)
from evaluate_pilot import evaluate_pilot,file_hash,load_pair,summarize_values,write_csv
from pilot_figures import render,COLORS,LABELS
from validate_pilot_artifacts import validate_pilot_artifacts
from causal_guidance.utils.provenance import atomic_json

DIFFERENCE_METRICS=('future_mae','future_rmse','mask_mae','outside_mask_mae','all_views_future_mae')


def archived_wrapper_hash(path):
    with tarfile.open(Path(path)/'source_snapshot.tar.gz','r:gz') as archive:
        return hashlib.sha256(archive.extractfile('scripts/run_pilot.py').read()).hexdigest()


def decoded_differences(reference,candidate,view):
    for key in ('initial','mask'):
        if not np.array_equal(reference[key],candidate[key]):
            raise ValueError('Compared output arrays have different observed input or mask')
    mask=reference['mask'].astype(bool)
    rows=[]
    for branch in ('a','b'):
        a,b=reference['generated_'+branch],candidate['generated_'+branch]
        if a.shape!=b.shape or a.shape[:3]!=(3,5,3) or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError('Completed video arrays must have matching finite native layouts')
        difference=b[view,1:5].astype(np.float64)-a[view,1:5].astype(np.float64)
        row={'branch':branch,'generated_all_slots_all_views_exact':bool(np.array_equal(a,b)),
            'future_selected_view_exact':bool(np.array_equal(a[view,1:5],b[view,1:5])),
            'future_mae':float(np.abs(difference).mean()),'future_rmse':float(np.sqrt(np.mean(difference*difference))),
            'future_maximum_absolute_difference':float(np.abs(difference).max()),
            'mask_mae':float(np.abs(difference[...,mask]).mean()),
            'outside_mask_mae':float(np.abs(difference[...,~mask]).mean()),
            'all_views_future_mae':float(np.abs(b[:,1:5].astype(np.float64)-a[:,1:5].astype(np.float64)).mean())}
        for field in ('latents','raw_vae'):
            key=field+'_'+branch
            if key in reference and key in candidate:
                x,y=reference[key],candidate[key]
                if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError('Saved latent/decoder arrays differ in layout or finiteness')
                row[field+'_all_slots_all_views_exact']=bool(np.array_equal(x,y))
                row[field+'_maximum_absolute_difference']=float(np.abs(y.astype(np.float64)-x.astype(np.float64)).max())
            else:
                row[field+'_all_slots_all_views_exact']=None
                row[field+'_maximum_absolute_difference']=None
        rows.append(row)
    return rows


def summarize_output_differences(rows):
    units=[];grouped=defaultdict(list)
    for row in rows:grouped[(row['method'],row['case_id'],row['seed'],row['scene_id'])].append(row)
    for (method,case,seed,scene),members in sorted(grouped.items()):
        if {r['branch'] for r in members}!={'a','b'} or len(members)!=2:
            raise ValueError('Each paired output comparison requires exactly two branches')
        units.append({'method':method,'case_id':case,'seed':seed,'scene_id':scene,
            **{metric:summarize_values([r[metric] for r in members])['mean'] for metric in DIFFERENCE_METRICS}})
    methods={}
    for method in sorted({r['method'] for r in units}):
        selected=[r for r in units if r['method']==method]
        scenes=sorted({r['scene_id'] for r in selected})
        methods[method]={'case_seed_pairs':len(selected),'declared_scene_labels':len(scenes),
            'branch_comparisons':sum(r['method']==method for r in rows),
            'exact_generated_branches_all_slots_all_views':sum(r['method']==method and r['generated_all_slots_all_views_exact'] for r in rows),
            'exact_latent_branches_all_slots_all_views':sum(r['method']==method and r['latents_all_slots_all_views_exact'] is True for r in rows),
            'scene_equal_weight_mean':{metric:float(np.mean([np.mean([r[metric] for r in selected if r['scene_id']==scene]) for scene in scenes])) for metric in DIFFERENCE_METRICS}}
    return units,methods


def pair_paths(campaign):
    result={}
    for source in campaign['analysis']['provenance']:
        path=Path(source['metadata_path'])
        if file_hash(path)!=source['metadata_sha256']:raise ValueError('Source pair metadata changed')
        metadata=json.loads(path.read_text())
        if metadata.get('stage')=='equivalence':continue
        if metadata.get('status')!='completed':raise ValueError('A failed/incomplete pair cannot be silently omitted')
        key=(metadata['case_id'],metadata['seed'],metadata['method'])
        if key in result:raise ValueError('Duplicate campaign comparison identity')
        result[key]=path
    return result


def comparison_figure(units,methods,mode,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[m for m in ('M0','B_anchor','M2') if m in methods]
    fig,ax=plt.subplots(figsize=(6.4,3.6),constrained_layout=True)
    for index,method in enumerate(names):
        values=[r['future_mae'] for r in units if r['method']==method]
        ax.scatter(np.full(len(values),index),values,color=COLORS[method],s=35,alpha=.8)
        mean=methods[method]['scene_equal_weight_mean']['future_mae']
        ax.plot([index-.16,index+.16],[mean,mean],color='black',lw=2)
    ax.set_xticks(range(len(names)),[LABELS[m] for m in names]);ax.set_ylabel('Future selected-view output MAE [0,1]')
    ax.set_title('One same-setting repeat: observed differences, not a variance estimate' if mode=='repeat' else
                 'Post-hoc schedule ablation: output change from original run',fontsize=10)
    ax.grid(axis='y',alpha=.2)
    for extension in ('png','pdf'):fig.savefig(output/('output_comparison.'+extension),dpi=200)
    plt.close(fig)


def compare(reference,candidate,mode,output,decode_videos=False):
    output=Path(output).resolve();paths=[Path(reference).resolve(),Path(candidate).resolve()]
    if mode not in ('repeat','schedule') or paths[0]==paths[1]:raise ValueError('Choose repeat/schedule and two distinct campaigns')
    if any(output==p or p in output.parents for p in paths):raise ValueError('Comparison must stay outside immutable runs')
    if (output/'summary.json').exists():raise ValueError('Use a new versioned comparison output directory')
    output.mkdir(parents=True,exist_ok=True);campaigns=[];failures=[]
    for label,path in zip(('reference','candidate'),paths):
        try:
            validation=validate_pilot_artifacts(path,verify_video_decode=decode_videos)
            record=json.loads((path/'run.json').read_text())
            if record['config'].get('stage')!='pilot':raise ValueError('Only scientific pilot campaigns may be compared')
            campaigns.append({'label':label,'path':str(path),'run':record,'validation':validation,
                'core_hashes':archived_core_hashes(path),'sigmas':saved_sigmas(path,record),
                'runner_wrapper_sha256':archived_wrapper_hash(path),
                'run_record_sha256':file_hash(path/'run.json')})
        except (ValueError,OSError,KeyError,TypeError) as error:
            failures.append({'label':label,'path':str(path),'reason':str(error)})
    atomic_json(output/'campaign_validation.json',{'campaigns':campaigns,'failures':failures})
    if failures:raise ValueError('Strict campaign validation failed; all failure reasons retained')
    for campaign in campaigns:
        destination=output/campaign['label'];campaign['analysis']=evaluate_pilot(campaign['path'],destination)
        campaign['summary_path']=str(destination/'summary.json');campaign['summary_sha256']=file_hash(destination/'summary.json')
    baseline,variant=campaigns
    metric_changes=match_campaigns(baseline,variant,None if mode=='repeat' else 'guidance_steps')
    input_matches=cached_input_matches(baseline,variant)
    gradients=first_gradient_changes(baseline,variant)
    forward=first_forward_scalar_match(baseline,variant)
    a,b=pair_paths(baseline),pair_paths(variant)
    if mode=='repeat' and set(a)!=set(b):raise ValueError('Repeat does not reproduce the complete original method matrix')
    if not set(b).issubset(a):raise ValueError('Candidate contains cases/seeds/methods absent from reference')
    differences=[]
    for key in sorted(b):
        metadata,reference_arrays=load_pair(a[key]);other,candidate_arrays=load_pair(b[key])
        if metadata['matched_inputs']!=other['matched_inputs'] or metadata['selected_view']!=other['selected_view']:
            raise ValueError('Output comparison has unmatched conditioning or camera')
        identity={'case_id':key[0],'seed':key[1],'method':key[2],'scene_id':metadata['scene_id'],
            'reference_arrays_sha256':metadata['arrays_sha256'],'candidate_arrays_sha256':other['arrays_sha256']}
        differences.extend({**identity,**row} for row in decoded_differences(reference_arrays,candidate_arrays,metadata['selected_view']))
    units,methods=summarize_output_differences(differences)
    write_csv(output/'future_output_differences.csv',differences);write_csv(output/'paired_output_differences.csv',units)
    write_csv(output/'guided_metric_changes.csv',metric_changes);write_csv(output/'first_step_gradient_comparisons.csv',gradients)
    comparison_figure(units,methods,mode,output)
    for campaign in campaigns:render(campaign['summary_path'],output/campaign['label']/'figures')
    result={'status':'completed','comparison_type':'same_setting_repeat' if mode=='repeat' else 'post_hoc_guidance_schedule_ablation',
        'campaigns':[{k:v for k,v in c.items() if k!='analysis'} for c in campaigns],
        'new_independent_cases':0,'additional_replication_campaigns':1 if mode=='repeat' else 0,
        'methods':methods,'full_cached_input_matches':input_matches,'first_forward_scalar_checks':forward,
        'first_step_gradients':{'arrays_compared':len(gradients),'exactly_equal':sum(r['exactly_equal'] for r in gradients),
            'within_tolerance':sum(r['within_tolerance'] for r in gradients),'atol':1e-10,'rtol':1e-5},
        'realized_step_summaries':{c['label']:realized_step_summary(c) for c in campaigns},
        'within_campaign_M2_minus_Anchor':{c['label']:c['analysis']['contrast'] for c in campaigns},
        'numerical_backend_observations':{c['label']:c['run'].get('numerical_backend') for c in campaigns},
        'executed_source_comparison':{'numerical_core_subset_identical':baseline['core_hashes']==variant['core_hashes'],
            'runner_wrapper_identical':baseline['runner_wrapper_sha256']==variant['runner_wrapper_sha256'],
            'source_digest_identical':baseline['run']['source_digest']==variant['run']['source_digest'],
            'scope':'Full archived digests and runner-wrapper hashes are recorded separately; only the declared numerical-core subset must be byte-identical'},
        'limitations':['One repeat does not estimate a full run-to-run variance distribution',
            'The later runner adds expanded-source dispatch/export metadata and read-only backend logging; original cases retain the legacy preparation path, but the entire executed program need not be byte-identical',
            'Repeated cases/seeds are not independent extra cases; source physical independence remains unverified',
            'Missing historical backend fields remain unknown; matching forward scalars does not imply all intermediate tensors match',
            'Observed backward numerical variability has no established operator-level cause; no calibrated action accuracy is available'],
        'analysis_code_sha256':file_hash(__file__),'shared_comparison_code_sha256':file_hash(ROOT/'scripts/analyze_sensitivity.py'),
        'output_hashes':{p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name!='summary.json'}}
    atomic_json(output/'summary.json',result);return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True);parser.add_argument('--candidate',type=Path,required=True)
    parser.add_argument('--mode',choices=['repeat','schedule'],required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--decode-videos',action='store_true');args=parser.parse_args(argv)
    try:
        result=compare(args.reference,args.candidate,args.mode,args.output,args.decode_videos)
        print(json.dumps({'status':result['status'],'mode':args.mode,'output':str(args.output)}))
    except (ValueError,OSError,KeyError,TypeError) as error:
        print(json.dumps({'status':'not_comparable','reason':str(error)}));return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
