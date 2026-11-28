#!/usr/bin/env python3
"""Compare separately validated step-strength campaigns without pooling repeats."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
import sys
import tarfile
import hashlib

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from evaluate_pilot import evaluate_pilot, file_hash, METRICS, source_contract, summarize_values, write_csv
from pilot_figures import render, COLORS, LABELS
from validate_pilot_artifacts import validate_pilot_artifacts, array_hash
from causal_guidance.utils.provenance import atomic_json

GUIDED_METHODS=('B_anchor','M2')
CORE_FILES=('src/causal_guidance/sampling/guided.py',
    'src/causal_guidance/sampling/scheduler_adapter.py',
    'src/causal_guidance/sampling/paired.py',
    'src/causal_guidance/measurements/losses.py',
    'src/causal_guidance/backbone/ctrl_world_adapter.py')
MODEL_FIELDS=('frozen_state_sha256','environment_lock_sha256','precision','torch','scheduler_config','gpu')


def archived_core_hashes(path):
    with tarfile.open(Path(path)/'source_snapshot.tar.gz','r:gz') as archive:
        return {name:hashlib.sha256(archive.extractfile(name).read()).hexdigest() for name in CORE_FILES}


def canonical_scheduler(config):
    """Only the unordered bookkeeping list of defaulted names is canonicalized."""
    if not isinstance(config,dict):
        raise ValueError('Scheduler config must be a mapping')
    result=dict(config)
    if '_use_default_values' in result:
        names=result['_use_default_values']
        if not isinstance(names,list) or any(not isinstance(v,str) for v in names) or len(set(names))!=len(names):
            raise ValueError('Scheduler default-name metadata is malformed')
        result['_use_default_values']=sorted(names)
    return result


def saved_sigmas(path,run):
    """Require an identical finite 50-step schedule in every hash-pinned pair."""
    schedule=None
    for relative in run['pairs']:
        folder=Path(path)/relative
        metadata=json.loads((folder/'pair.json').read_text())
        diagnostic_path=folder/'guidance_diagnostics.json'
        expected=next((a['sha256'] for a in metadata['artifacts'] if a['path']=='guidance_diagnostics.json'),None)
        if file_hash(diagnostic_path)!=expected:
            raise ValueError('Unpinned scheduler diagnostic')
        values=json.loads(diagnostic_path.read_text()).get('sigmas')
        if not isinstance(values,list) or len(values)!=51 or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in values):
            raise ValueError('Saved Euler sigma schedule must contain 51 finite nonnegative values')
        if schedule is not None and values!=schedule:
            raise ValueError('Sigma schedule differs between pairs within a campaign')
        schedule=values
    if schedule is None:
        raise ValueError('No saved scientific sigma schedule')
    return schedule


def compare_gradient_arrays(before,after,atol=1e-10,rtol=1e-5):
    before,after=np.asarray(before),np.asarray(after)
    if before.shape!=after.shape or before.size==0 or not np.isfinite(before).all() or not np.isfinite(after).all():
        raise ValueError('Gradient evidence must have matching finite nonempty arrays')
    a,b=before.astype(np.float64),after.astype(np.float64)
    difference=b-a;reference_rms=float(np.sqrt(np.mean(a*a)));rms=float(np.sqrt(np.mean(difference*difference)))
    return {'exactly_equal':bool(np.array_equal(before,after)),
        'within_tolerance':bool(np.allclose(before,after,atol=atol,rtol=rtol)),
        'atol':atol,'rtol':rtol,'maximum_absolute_difference':float(np.abs(difference).max()),
        'rms_difference':rms,'reference_rms':reference_rms,
        'relative_rms_difference':None if reference_rms==0 else rms/reference_rms}


def gradient_sources(campaign):
    sources={}
    for source in campaign['analysis']['provenance']:
        path=Path(source['metadata_path'])
        if file_hash(path)!=source['metadata_sha256']:
            raise ValueError('Pair metadata changed before gradient comparison')
        metadata=json.loads(path.read_text())
        if metadata['method'] not in GUIDED_METHODS or metadata.get('stage')=='equivalence':continue
        artifact=path.parent/'gradient_evidence.npz'
        expected=next((a['sha256'] for a in metadata['artifacts'] if a['path']==artifact.name),None)
        if file_hash(artifact)!=expected:
            raise ValueError('First-step gradient evidence is not hash-pinned')
        identity=(metadata['case_id'],metadata['seed'],metadata['method'])
        if identity in sources:raise ValueError('Duplicate gradient-evidence unit')
        sources[identity]=(artifact,expected)
    return sources


def first_gradient_changes(reference,variant):
    before,after=gradient_sources(reference),gradient_sources(variant)
    if set(before)!=set(after) or set(before)!=set(guided_rows(reference['analysis'])):
        raise ValueError('First-step gradient sources do not cover the matched guided matrix')
    step=min(reference['run']['config']['guidance']['guidance_steps'])
    rows=[]
    for identity in sorted(before):
        with np.load(before[identity][0],allow_pickle=False) as a,np.load(after[identity][0],allow_pickle=False) as b:
            for branch in (0,1):
                if int(a[f'branch{branch}_step'])!=step or int(b[f'branch{branch}_step'])!=step:
                    raise ValueError('Saved gradient evidence is not from the first correction step')
                for kind in ('latent_gradient','clean_gradient'):
                    key=f'branch{branch}_{kind}'
                    rows.append({'baseline_campaign_id':reference['run']['run_id'],'variant_campaign_id':variant['run']['run_id'],
                        'case_id':identity[0],'seed':identity[1],'method':identity[2],'step':step,'branch':branch,
                        'gradient_kind':kind,'baseline_evidence_sha256':before[identity][1],
                        'variant_evidence_sha256':after[identity][1],**compare_gradient_arrays(a[key],b[key])})
    return rows


def realized_step_summary(campaign):
    path=Path(campaign['summary_path']).parent/'guidance_step_traces.csv'
    if file_hash(path)!=campaign['analysis']['output_hashes'][path.name]:
        raise ValueError('Guidance trace CSV changed before realized-step analysis')
    with path.open() as stream:traces=list(csv.DictReader(stream))
    result={}
    trust=campaign['run']['config']['guidance']['trust_ratio']
    for method in GUIDED_METHODS:
        selected=[r for r in traces if r['method']==method]
        branches=[{key:r[f'branch{i}_{key}'] for key in ('realized_delta_rms','requested_delta_rms','trust_bound',
                    'fraction_latents_changed','status','backoffs')} for r in selected for i in (0,1)]
        values={key:[float(b[key]) for b in branches if b[key]!=''] for key in
                ('realized_delta_rms','requested_delta_rms','fraction_latents_changed')}
        values['realized_step_fraction']=[float(b['realized_delta_rms'])/float(b['trust_bound'])*trust
                                         for b in branches if b['realized_delta_rms']!='' and float(b['trust_bound'])>0]
        result[method]={'branch_corrections':len(branches),**{key:summarize_values(v) for key,v in values.items()},
            'status_counts':{status:sum(b['status']==status for b in branches) for status in sorted({b['status'] for b in branches})},
            'backoff_counts':{count:sum(b['backoffs']==count for b in branches) for count in sorted({b['backoffs'] for b in branches})}}
    return result


def guided_rows(summary):
    selected=[r for r in summary['rows'] if r['method'] in GUIDED_METHODS]
    if any(r['analysis_status']!='valid' for r in selected):
        raise ValueError('Strength comparison cannot omit failed or invalid guided attempts')
    indexed={(r['case_id'],r['seed'],r['method']):r for r in selected}
    if not indexed or len(indexed)!=len(selected):
        raise ValueError('Duplicate or missing case/seed/method units within one campaign')
    for case,seed in {(r['case_id'],r['seed']) for r in selected}:
        if {r['method'] for r in selected if r['case_id']==case and r['seed']==seed}!=set(GUIDED_METHODS):
            raise ValueError('Every sensitivity unit requires both Anchor and M2')
    return indexed


def match_campaigns(reference, variant, varied_setting='step_size'):
    """Check a single declared setting change, or an identical-setting repeat."""
    before,after=reference['run'],variant['run']
    old,new=before['config']['guidance'],after['config']['guidance']
    for settings in (old,new):
        if type(settings.get('step_size')) not in (int,float) or not math.isfinite(settings['step_size']) or settings['step_size']<=0:
            raise ValueError('Strength must be a finite positive number')
    if varied_setting not in (None,'step_size','guidance_steps'):
        raise ValueError('Unsupported controlled comparison axis')
    if varied_setting is None:
        if old!=new:raise ValueError('Same-setting repeat changed guidance settings')
        if before['config'].get('methods')!=after['config'].get('methods') or before.get('pairs')!=after.get('pairs'):
            raise ValueError('Same-setting repeat changed method/case/seed execution order')
    else:
        if old[varied_setting]==new[varied_setting]:
            raise ValueError('Repeated identical setting is a replication, not a new sensitivity level')
        if {k:v for k,v in old.items() if k!=varied_setting}!={k:v for k,v in new.items() if k!=varied_setting}:
            raise ValueError('Comparison changed a non-step guidance setting' if varied_setting=='step_size' else 'Comparison changed more than guidance_steps')
    for field in MODEL_FIELDS:
        a,b=before.get(field),after.get(field)
        if field=='scheduler_config' and a is not None and b is not None:
            a,b=canonical_scheduler(a),canonical_scheduler(b)
        if a is None or a!=b:
            raise ValueError('Strength comparison changed model/environment field: '+field)
    if reference.get('sigmas') is None or reference['sigmas']!=variant.get('sigmas'):
        raise ValueError('Saved numerical sigma schedules differ across strengths')
    if reference['core_hashes']!=variant['core_hashes']:
        raise ValueError('Numerical sampler/decoder core changed across strengths')
    if before.get('numerical_backend') is not None and after.get('numerical_backend') is not None and before['numerical_backend']!=after['numerical_backend']:
        raise ValueError('Recorded numerical backend settings differ')
    baseline,candidate=guided_rows(reference['analysis']),guided_rows(variant['analysis'])
    if set(baseline)!=set(candidate):
        raise ValueError('Strength campaigns must contain the same guided case/seed/method units')
    result=[]
    for key in sorted(baseline):
        a,b=baseline[key],candidate[key]
        if (a['matched_inputs']!=b['matched_inputs'] or a['scene_id']!=b['scene_id']
                or a['selected_view']!=b['selected_view'] or source_contract(a)!=source_contract(b)):
            raise ValueError('Unmatched inputs, camera, scene, or source role across strengths: '+str(key))
        result.append({'baseline_campaign_id':before['run_id'],'variant_campaign_id':after['run_id'],
            'baseline_strength':old['step_size'],'strength':new['step_size'],
            'case_id':key[0],'seed':key[1],'method':key[2],'scene_id':a['scene_id'],
            **{metric:b[metric]-a[metric] if a.get(metric) is not None and b.get(metric) is not None else None for metric in METRICS}})
    return result


def match_strength(reference,variant):
    return match_campaigns(reference,variant,varied_setting='step_size')


def cached_input_matches(reference,variant):
    rows=[]
    for case,seed in sorted({key[:2] for key in guided_rows(reference['analysis'])}):
        hashes=[];files=[]
        for campaign in (reference,variant):
            folder=Path(campaign['path'])/'inputs'/f'{case}_seed{seed}'
            provenance=json.loads((folder/'provenance.json').read_text())
            path=folder/'inputs.npz';digest=file_hash(path)
            if digest!=provenance['inputs_sha256']:raise ValueError('Cached inputs changed after validation')
            with np.load(path,allow_pickle=False) as arrays:
                hashes.append({key:array_hash(arrays[key]) for key in arrays.files})
            files.append(digest)
        if hashes[0]!=hashes[1]:raise ValueError('Full cached input arrays differ across compared campaigns')
        rows.append({'baseline_campaign_id':reference['run']['run_id'],'variant_campaign_id':variant['run']['run_id'],
            'case_id':case,'seed':seed,'array_hashes':hashes[0],
            'baseline_input_archive_sha256':files[0],'variant_input_archive_sha256':files[1]})
    return rows


def first_forward_scalar_match(reference,variant):
    traces=[]
    step=min(reference['run']['config']['guidance']['guidance_steps'])
    for campaign in (reference,variant):
        path=Path(campaign['summary_path']).parent/'guidance_step_traces.csv'
        if file_hash(path)!=campaign['analysis']['output_hashes'][path.name]:raise ValueError('Forward diagnostic CSV changed')
        with path.open() as stream:
            traces.append({(r['case_id'],r['seed'],r['method']):r for r in csv.DictReader(stream) if int(r['step'])==step})
    if set(traces[0])!=set(traces[1]) or not traces[0]:raise ValueError('First-correction forward diagnostics do not match units')
    fields=sorted(k for k in next(iter(traces[0].values())) if k.startswith('loss_before_'))+['branch0_latent_rms','branch1_latent_rms']
    differences=[float(traces[1][key][field])-float(row[field]) for key,row in traces[0].items() for field in fields]
    return {'step':step,'scalar_fields':fields,'comparisons':len(differences),
        'exactly_equal':sum(x==0 for x in differences),'maximum_absolute_difference':max(abs(x) for x in differences),
        'interpretation':'Equality of these scalar diagnostics does not establish equality of every intermediate tensor'}


def summarize_changes(rows, analysis_seed=689):
    scene_rows=[]
    grouped=defaultdict(list)
    for row in rows:
        grouped[(row['variant_campaign_id'],row['method'],row['scene_id'])].append(row)
    for (campaign,method,scene),members in sorted(grouped.items()):
        scene_rows.append({'variant_campaign_id':campaign,'method':method,'scene_id':scene,
            'case_seed_units':len(members),'strength':members[0]['strength'],
            **{metric:summarize_values([r[metric] for r in members])['mean'] for metric in METRICS}})
    summaries={}
    rng=np.random.default_rng(analysis_seed)
    for campaign,method in sorted({(r['variant_campaign_id'],r['method']) for r in scene_rows}):
        selected=[r for r in scene_rows if r['variant_campaign_id']==campaign and r['method']==method]
        values={}
        for metric in METRICS:
            data=np.array([r[metric] for r in selected if r[metric] is not None],dtype=float)
            item=summarize_values(data)
            item['descriptive_declared_scene_bootstrap_95_percent']=None
            if len(data)>=3:
                means=data[rng.integers(0,len(data),size=(10000,len(data)))].mean(axis=1)
                item['descriptive_declared_scene_bootstrap_95_percent']=np.quantile(means,[.025,.975]).tolist()
            values[metric]=item
        summaries.setdefault(campaign,{})[method]=values
    return scene_rows,summaries


def strength_figure(campaigns,output,backward_match=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ordered=sorted(campaigns,key=lambda c:c['run']['config']['guidance']['step_size'])
    x=[c['run']['config']['guidance']['step_size'] for c in ordered]
    fig,axes=plt.subplots(1,3,figsize=(10.6,3.2),constrained_layout=True)
    for ax,metric,title in zip(axes,('background_drift_mean','pair_background_difference','outside_mask_change_mean'),
            ('Background drift','Between-branch background difference','Image change outside mask')):
        for method in GUIDED_METHODS:
            y=[c['analysis']['methods'][method]['scene_equal_weight_metrics'][metric]['mean'] for c in ordered]
            ax.plot(x,y,'o-',label=LABELS[method],color=COLORS[method])
        baseline=campaigns[0]['analysis']['methods']['M0']['scene_equal_weight_metrics'][metric]['mean']
        if baseline is not None:
            ax.axhline(baseline,color=COLORS['M0'],ls='--',lw=1,label='M0 baseline reference')
        trust=campaigns[0]['run']['config']['guidance']['trust_ratio']
        ax.set_xticks(x,[f'{v:g}' for v in x]);ax.set_xlabel(f'Requested step size; trust ratio {trust:g}')
        ax.set_title(title,fontsize=9);ax.set_ylabel('Mean absolute RGB difference [0,1]');ax.grid(alpha=.2)
        if metric=='outside_mask_change_mean':
            ax.set_ylim(bottom=0,top=max(.04,ax.get_ylim()[1]*1.05))
            ax.set_title('Image change outside mask\n(descriptive; not action accuracy)',fontsize=9)
    axes[0].legend(fontsize=7)
    title='Exploratory strength sensitivity: same cases and seeds at every setting'
    if backward_match is False:
        title+='\nFirst-step backward gradients vary across runs; cause remains unproven'
    fig.suptitle(title,fontsize=10)
    for extension in ('png','pdf'):
        fig.savefig(Path(output)/('strength_sensitivity.'+extension),dpi=200)
    plt.close(fig)


def analyze(baseline, variants, output, decode_videos=False):
    output=Path(output).resolve()
    entries=[('baseline',Path(baseline).resolve())]+[(label,Path(path).resolve()) for label,path in variants]
    labels=[label for label,_ in entries];paths=[path for _,path in entries]
    if len(labels)!=len(set(labels)) or len(paths)!=len(set(paths)) or not variants:
        raise ValueError('Specify distinct campaign labels and paths, with at least one variant')
    if any(not re.fullmatch(r'[A-Za-z0-9_-]+',label) for label in labels):
        raise ValueError('Campaign labels must use letters, digits, underscores or hyphens')
    if any(output==path or path in output.parents for path in paths):
        raise ValueError('Sensitivity analysis must stay outside immutable run artifacts')
    if (output/'summary.json').exists():
        raise ValueError('Completed sensitivity analysis exists; use a new versioned output directory')
    output.mkdir(parents=True,exist_ok=True)
    campaigns=[];failures=[]
    for label,path in entries:
        try:
            validation=validate_pilot_artifacts(path,verify_video_decode=decode_videos)
            run=json.loads((path/'run.json').read_text())
            if run['config'].get('stage')!='pilot':
                raise ValueError('Smoke or equivalence controls cannot enter strength sensitivity')
            campaigns.append({'label':label,'path':str(path),'run':run,'validation':validation,
                'core_hashes':archived_core_hashes(path),'sigmas':saved_sigmas(path,run),
                'run_record_sha256':file_hash(path/'run.json')})
        except (ValueError,OSError,KeyError,TypeError) as error:
            failures.append({'label':label,'path':str(path),'status':'not_comparable','reason':str(error)})
    atomic_json(output/'campaign_validation.json',{'campaigns':campaigns,'failures':failures})
    if failures:
        raise ValueError('One or more campaigns failed strict validation; reasons retained in campaign_validation.json')
    strengths=[c['run']['config']['guidance']['step_size'] for c in campaigns]
    if len(strengths)!=len(set(strengths)):
        raise ValueError('Duplicate strength levels must remain separate replication studies')
    for campaign in campaigns:
        destination=output/'campaigns'/campaign['label']
        campaign['analysis']=evaluate_pilot(campaign['path'],destination)
        campaign['summary_path']=str(destination/'summary.json')
        campaign['summary_sha256']=file_hash(destination/'summary.json')
    changes=[];gradient_changes=[];input_matches=[];forward_matches={}
    for candidate in campaigns[1:]:
        changes.extend(match_strength(campaigns[0],candidate))
        input_matches.extend(cached_input_matches(campaigns[0],candidate))
        forward_matches[candidate['run']['run_id']]=first_forward_scalar_match(campaigns[0],candidate)
        gradient_changes.extend(first_gradient_changes(campaigns[0],candidate))
    scene_changes,effects=summarize_changes(changes)
    metrics=[]
    for campaign in campaigns:
        for method,item in campaign['analysis']['methods'].items():
            if not item['attempted']:continue
            metrics.append({'campaign_id':campaign['run']['run_id'],'label':campaign['label'],
                'strength':campaign['run']['config']['guidance']['step_size'],'method':method,
                'case_seed_units':item['valid_completed'],'attempted':item['attempted'],
                'declared_scene_labels':item['declared_scene_labels'],
                **{key:value['mean'] for key,value in item['scene_equal_weight_metrics'].items()}})
        render(campaign['summary_path'],output/'campaigns'/campaign['label']/'figures')
    write_csv(output/'metrics_by_strength.csv',metrics)
    write_csv(output/'paired_strength_changes.csv',changes)
    write_csv(output/'scene_strength_changes.csv',scene_changes)
    write_csv(output/'first_step_gradient_comparisons.csv',gradient_changes)
    strength_figure(campaigns,output,backward_match=all(r['within_tolerance'] for r in gradient_changes))
    result={'analysis_type':'exploratory_step_strength_sensitivity','status':'completed','split':'dev',
        'campaigns':[{k:v for k,v in c.items() if k!='analysis'} for c in campaigns],
        'identity_key':['campaign_id','strength','case_id','seed','method'],
        'within_strength_M2_minus_Anchor':{c['run']['run_id']:c['analysis']['contrast'] for c in campaigns},
        'same_method_variant_minus_baseline':effects,
        'full_cached_input_matches':input_matches,'first_forward_scalar_checks':forward_matches,
        'first_step_gradient_comparison':{c['run']['run_id']:{
            'arrays_compared':sum(r['variant_campaign_id']==c['run']['run_id'] for r in gradient_changes),
            'exactly_equal':sum(r['variant_campaign_id']==c['run']['run_id'] and r['exactly_equal'] for r in gradient_changes),
            'within_tolerance':sum(r['variant_campaign_id']==c['run']['run_id'] and r['within_tolerance'] for r in gradient_changes),
            'atol':1e-10,'rtol':1e-5} for c in campaigns[1:]},
        'realized_step_summaries':{c['run']['run_id']:realized_step_summary(c) for c in campaigns},
        'strength_parameter_semantics':'Requested normalized step size; realized BF16 delta RMS need not scale exactly and trust ratio remains fixed',
        'guidance_trace_summaries':{c['run']['run_id']:c['analysis']['guidance_trace_summary'] for c in campaigns},
        'matched_case_seed_units_per_method':len(guided_rows(campaigns[0]['analysis']))//2,
        'physical_scene_independence_verified':False,'calibrated_action_evaluations':0,
        'all_first_step_gradients_within_tolerance':all(r['within_tolerance'] for r in gradient_changes),
        'interpretation':['Every strength uses the same cases/seeds; settings are not independent extra cases',
            'Scene-label bootstrap is descriptive; physical independence is unverified',
            'All tested strengths remain reported; development tuning does not provide held-out confirmation',
            'Local loss changes and sparse BF16 updates are diagnostics, not proof of final efficacy or quantization causation'],
        'analysis_code_sha256':file_hash(__file__),
        'output_hashes':{p.name:file_hash(p) for p in output.iterdir() if p.is_file() and p.name!='summary.json'}}
    if not result['all_first_step_gradients_within_tolerance']:
        result['interpretation'].append('First-step gradients differ before any correction despite matched inputs/settings/core; requested-strength effects cannot be uniquely separated from cross-run backward numerical variability')
    atomic_json(output/'summary.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--variant',action='append',required=True,help='LABEL=CAMPAIGN_DIRECTORY; repeat per strength')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--decode-videos',action='store_true')
    args=parser.parse_args(argv)
    try:
        variants=[item.split('=',1) for item in args.variant]
        if any(len(item)!=2 for item in variants):raise ValueError('Variant must be LABEL=PATH')
        result=analyze(args.baseline,variants,args.output,args.decode_videos)
        print(json.dumps({'status':result['status'],'campaigns':len(result['campaigns']),'output':str(args.output)}))
    except (ValueError,OSError,KeyError,TypeError) as error:
        print(json.dumps({'status':'not_comparable','reason':str(error)}));return 2
    return 0


if __name__=='__main__':raise SystemExit(main())
