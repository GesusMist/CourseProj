#!/usr/bin/env python3
"""Independent CPU audit of the conditional 3-window x 2-seed strict matrix.

Completed artifacts only. No GPU/model calls or mutation of experiment outputs.
Quarter-weight analysis is gated on the baseline bridge and all six zero controls.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import traceback

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'scripts'),str(ROOT/'src')]
import numpy as np
import yaml
from causal_guidance.utils.provenance import atomic_json
from validate_pilot_artifacts import validate_pilot_artifacts
from evaluate_pilot import measure_pair
from verify_strict_rollouts import (audit_run as audit_sentinel, compare_npz, different_paths,
    scientific_pair, scientific_diagnostics, sha, require, json_load, BASELINE, BASELINE_RUN_SHA,
    FIXED_STRICT, FIXED_STRICT_RUN_SHA, scheduler_semantics)

CASES=['official_899_start8','official_1799_start23','official_18599_start14']
IDENTITIES=[(case,seed) for case in CASES for seed in (0,1)]
MANIFEST_SHA='6767e68238de56d70889ad09864f4f1e561169dbe43187f5a86eda09b14e7655'
MANIFEST_RELATIVE='configs/milestone2/strict_weight_cache_20261128.json'
COHORT_SHA='138f4405bf84ef4433ab5d5d1ebc18e8a119766cb193b333aca6a01edd325404'
POLICY='strict_weight_study_20261128'
MATRIX_SOURCE_SHA='9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59'
MATRIX_CONFIG_SHA={
 'weight_baseline':'927993a289adc48a5736d34613546f8717a1b8605195b592ea093ed8080d1e97',
 'weight_zero_pair':'ae709f9bceb6ed6b9c1154b02c5397bf63860ce810fe09c930a5bce38b4fb812',
 'weight_quarter':'30087aa8dd7108dc32e20744f9e9ff10ed86c5db165b7f06ccab738f6c04ed1f'}
SENTINEL_RUN='strict_pilot_69ffb77c1783aa0cb137'
SENTINEL_RUN_SHA='f33c7079a5c4b7f71173151d1f9da7971af086c9489aa5ad091f568e8f535c0e'
SENTINEL_SOURCE_SHA='d352e859ba5885159bee6afd269c3f4aff6a4d68cdd4d5494c62bd2f3a36341e'
WEIGHTS={'weight_baseline':1.,'weight_zero_pair':0.,'weight_quarter':.25}


def load_manifest():
    path=HERE/'matrix_cache_manifest.json'
    require(sha(path)==MANIFEST_SHA,'Prespecified six-input manifest changed')
    manifest=json_load(path)
    require(manifest['reference_campaign']==BASELINE and manifest['reference_run_sha256']==BASELINE_RUN_SHA,'Manifest baseline pin differs')
    require(manifest['cohort_sha256']==COHORT_SHA and manifest['split']=='dev' and manifest['heldout_consumed'] is False,'Manifest cohort/split differs')
    require([(item['case_id'],item['seed']) for item in manifest['cases']]==IDENTITIES,'Manifest case/seed order differs')
    require([item['selected_view'] for item in manifest['cases']]==[1,1,0,0,0,0],'Manifest selected camera differs')
    return manifest


def archived_pins(directory,run):
    require(json_load(directory/'source_manifest.json')==run['source_manifest'],'Source manifest records disagree')
    require(run['source_digest']==run['launch_source_digest'] and run.get('sources_unchanged') is True,'Executed source/launch guard failed')
    with tarfile.open(directory/'source_snapshot.tar.gz','r:gz') as archive:
        for name,digest in run['source_manifest'].items():
            content=archive.extractfile(name)
            require(content is not None and hashlib.sha256(content.read()).hexdigest()==digest,'Archived source hash mismatch: '+name)
        config_paths=[name for name,digest in run['source_manifest'].items() if name.endswith('.yaml') and digest==run['launch_config_sha256']]
        require(len(config_paths)==1,'Launch config not uniquely pinned in source manifest')
        require(yaml.safe_load(archive.extractfile(config_paths[0]).read())==run['config'],'Executed config differs from pinned archived YAML')
        require(run['source_manifest'].get(MANIFEST_RELATIVE)==MANIFEST_SHA,'Matrix input manifest missing from executed-source manifest')
        content=archive.extractfile(MANIFEST_RELATIVE)
        require(content is not None and hashlib.sha256(content.read()).hexdigest()==MANIFEST_SHA,'Archived matrix manifest changed')
    return config_paths[0]


def audit_matrix(directory,role,manifest):
    directory=Path(directory).resolve();run=json_load(directory/'run.json');cfg=run['config'];spec=run['specification']
    require(run.get('status')=='completed' and run.get('holdout_consumed') is False,'Matrix run is incomplete or used holdout')
    require(cfg.get('budget_policy')==POLICY and cfg.get('control_role')==role,'Wrong matrix policy/role')
    require(run.get('source_digest')==run.get('launch_source_digest')==MATRIX_SOURCE_SHA,'Matrix differs from the reviewed frozen executable source')
    require(run.get('launch_config_sha256')==MATRIX_CONFIG_SHA[role],'Matrix differs from the prespecified launch config bytes')
    require(cfg.get('active_phase')==2 and cfg.get('split')=='dev' and cfg.get('stage')=='pilot','Wrong development phase/stage')
    require(cfg.get('case_ids')==CASES and cfg.get('seeds')==[0,1],'Wrong matrix identities/order')
    require(cfg.get('cache_manifest')==MANIFEST_RELATIVE and cfg.get('cache_manifest_sha256')==MANIFEST_SHA,'Configured six-input manifest is not pinned')
    require(cfg.get('numerical_mode')=='strict_deterministic' and cfg.get('cublas_workspace_config')==':4096:8','Strict numerical configuration missing')
    methods=['M0','B_anchor','M2'] if role=='weight_baseline' else ['M2']
    require(cfg.get('methods')==methods,'Matrix methods/order differ')
    guidance={'guidance_steps':[30,40,45],'step_size':.001,'trust_ratio':.001,'anchor_weight':1.,
        'pair_weight':WEIGHTS[role],'gradient_mode':'exact_current_step'}
    require(cfg.get('guidance')==guidance,'Matrix changes a prespecified scientific setting')
    expected_pairs=[case+'_seed'+str(seed)+'_'+method for case,seed in IDENTITIES for method in methods]
    require(run['pairs']==expected_pairs,'Matrix completion list lacks the exact ordered identities/methods')
    require(run.get('observation_encodings')==0 and run.get('noise_draws')==0,'Matrix changed stochastic inputs')
    require(run.get('precision')=='bfloat16','Matrix changed frozen network precision')
    require(run.get('frozen_state_unchanged') is True and run.get('frozen_state_sha256')==run.get('frozen_state_after_sha256'),'Frozen-state evidence failed')
    baseline=ROOT/'results/milestone2'/BASELINE
    require(sha(baseline/'run.json')==BASELINE_RUN_SHA,'Original reference record changed')
    require(run['frozen_state_sha256']==json_load(baseline/'run.json')['frozen_state_sha256'],'Model differs from original baseline')
    require(run['cohort_sha256']==COHORT_SHA,'Selected cohort differs')
    strict_path=ROOT/'results/milestone2'/FIXED_STRICT/'run.json'
    require(sha(strict_path)==FIXED_STRICT_RUN_SHA,'Strict fixed-state reference changed')
    reference=json_load(strict_path)['numerical_backend'];backend=run['numerical_backend']
    expected_backend={'deterministic_algorithms':True,'deterministic_warn_only':False,'cudnn_deterministic':True,
        'cudnn_benchmark':False,'cublas_workspace_config':':4096:8','cudnn_allow_tf32':reference['cudnn_allow_tf32'],
        'matmul_allow_tf32':reference['matmul_allow_tf32'],'float32_matmul_precision':reference['float32_matmul_precision'],
        'cuda_runtime':reference['cuda'],'cudnn_version':reference['cudnn']}
    require(backend==expected_backend and run['torch']==reference['torch'] and run['gpu']==reference['gpu'],'Strict backend differs')
    require(spec.get('cache_manifest_sha256')==MANIFEST_SHA and spec.get('pairs')==len(expected_pairs),'Planned matrix scope/pins differ')
    require([(item['case_id'],item['seed']) for item in spec['units']]==IDENTITIES,'Planned cache units differ')
    input_checks=[]
    for entry,unit in zip(manifest['cases'],spec['units']):
        case,seed=entry['case_id'],entry['seed'];folder=directory/'inputs'/(case+'_seed'+str(seed))
        original=baseline/'inputs'/folder.name
        require(sha(original/'inputs.npz')==entry['inputs_sha256'] and sha(original/'provenance.json')==entry['provenance_sha256'],'Historical cache manifest binding failed')
        require(sha(folder/'inputs.npz')==entry['inputs_sha256'],'Copied cache is not byte-identical')
        provenance=json_load(folder/'provenance.json');old=json_load(original/'provenance.json')
        for key,value in old.items(): require(provenance.get(key)==value,'Copied original provenance changed: '+folder.name+'/'+key)
        for key,value in {'inputs_sha256':entry['inputs_sha256'],'reference_provenance_sha256':entry['provenance_sha256'],
            'reference_run_sha256':BASELINE_RUN_SHA,'selected_view':entry['selected_view'],'matched_inputs':entry['matched_inputs']}.items():
            require(unit.get(key)==value,'Planned cached unit changed: '+folder.name+'/'+key)
        require(provenance.get('cached_from_campaign')==BASELINE and provenance.get('cached_source_run_sha256')==BASELINE_RUN_SHA
            and provenance.get('cached_source_provenance_sha256')==entry['provenance_sha256'],'Cached lineage missing')
        require(provenance.get('observation_reencoded') is False and provenance.get('noise_resampled') is False,'Cache reuse declarations missing')
        input_checks.append({'case_id':case,'seed':seed,'selected_view':entry['selected_view'],'inputs_sha256':entry['inputs_sha256']})
    config_path=archived_pins(directory,run)
    validation=validate_pilot_artifacts(directory,verify_video_decode=True)
    return run,{'run':str(directory),'role':role,'run_sha256':sha(directory/'run.json'),
        'source_digest':run['source_digest'],'launch_config_sha256':run['launch_config_sha256'],
        'archived_config_path':config_path,'cache_manifest_sha256':MANIFEST_SHA,'inputs':input_checks,
        'artifact_validation':validation,'strict_backend':backend,'gpu':run['gpu'],'host':run['host']}


def pair_compare(left,right,*,zero=False,bridge=False):
    left,right=Path(left),Path(right)
    metadata=[json_load(folder/'pair.json') for folder in (left,right)]
    diagnostic=[json_load(folder/'guidance_diagnostics.json') for folder in (left,right)]
    objects=[scientific_pair(item,zero_pair=zero) for item in metadata]
    normalization=[]
    if zero:
        require([item['method'] for item in metadata]==['B_anchor','M2'],'Zero recovery comparison identities differ')
        require([item['settings']['pair_weight'] for item in metadata]==[1.,0.],'Expected declared config weight1→0 change missing')
        for value in objects: value['settings']=dict(value['settings'],pair_weight=0.)
        normalization.append('Declared settings.pair_weight 1→0; B_anchor already overrides its effective weight to0')
        for item in diagnostic:
            require(item['anchor_weight']==1. and item['pair_weight']==0. and item['step_size']==item['trust_ratio']==.001,'Zero recovery lacks active equivalent weights')
            require([record['step'] for record in item['guidance_records']]==[30,40,45],'Zero recovery guidance schedule differs')
            require(all(branch['status']=='applied' and branch['gradient_nonzero'] and branch['realized_delta_rms']>0
                for record in item['guidance_records'] for branch in record['branches']),'Zero recovery did not exercise all six applied corrections')
    if bridge:
        require(not zero,'Bridge source exception cannot weaken zero-pair source guard')
        for value in objects: value.pop('source_digest',None)
        normalization.append('source_digest differs only for the explicit pre-extension numerical bridge; both digests retained')
    else:
        require(metadata[0]['source_digest']==metadata[1]['source_digest'],'Matrix controls used different executable sources')
    arrays={'arrays.npz':compare_npz(left/'arrays.npz',right/'arrays.npz')}
    exists=[(folder/'gradient_evidence.npz').is_file() for folder in (left,right)]
    require(exists[0]==exists[1],'Gradient evidence availability differs')
    if exists[0]: arrays['gradient_evidence.npz']=compare_npz(left/'gradient_evidence.npz',right/'gradient_evidence.npz')
    if zero:require(exists[0],'Active zero recovery lacks first-step gradient evidence')
    metadata_differences=different_paths(objects[0],objects[1])
    scientific_differences=different_paths(scientific_diagnostics(diagnostic[0],zero),scientific_diagnostics(diagnostic[1],zero))
    return {'left':str(left),'right':str(right),'source_digests':[item['source_digest'] for item in metadata],
        'normalizations':normalization,'arrays':arrays,'metadata_differences':metadata_differences,
        'scientific_diagnostic_differences':scientific_differences,
        'exact_equal':not metadata_differences and not scientific_differences and all(item['native_bytes_equal'] for values in arrays.values() for item in values.values())}


def campaign_invariants(baseline,other,baseline_dir,other_dir):
    fields=('source_digest','launch_source_digest','cohort_sha256','frozen_state_sha256',
        'frozen_state_after_sha256','precision','torch','gpu','numerical_backend','environment_lock_sha256')
    for field in fields:require(baseline.get(field)==other.get(field),'Campaign invariant changed: '+field)
    scheduler=scheduler_semantics(baseline['scheduler_config'],other['scheduler_config'])
    require(scheduler['scientific_equal'],'Scientific scheduler configuration changed across matrix campaigns')
    configs=[]
    for run in (baseline,other):
        config={key:value for key,value in run['config'].items() if key not in ('control_role','methods','submission_preflight_path')}
        config['guidance']={key:value for key,value in config['guidance'].items() if key!='pair_weight'}
        configs.append(config)
    require(configs[0]==configs[1],'Unprescribed cross-campaign config change')
    scientific_fields=('sigmas','solver_advances','scheduler_step_trace','effective_poses_a','effective_poses_b',
        'future_slots','guidance_steps','gradient_mode','guidance_decode_policy','correction_semantics')
    checks={}
    for case,seed in IDENTITIES:
        name=case+'_seed'+str(seed)+'_M2'
        first=json_load(Path(baseline_dir)/name/'guidance_diagnostics.json')
        second=json_load(Path(other_dir)/name/'guidance_diagnostics.json')
        require(all(first[key]==second[key] for key in scientific_fields),'Scheduler/action/interface changed: '+name)
        checks[name]='exact'
    return {'run_fields':list(fields),'scheduler_comparison':scheduler,'scheduler_action_interface_fields':list(scientific_fields),'case_seed_checks':checks,
        'config_differences_allowed':['control_role','methods','submission_preflight_path','guidance.pair_weight']}


def independent_ssim(x,y):
    from scipy.ndimage import convolve1d
    x,y=np.asarray(x,np.float64),np.asarray(y,np.float64)
    index=np.arange(-5,6,dtype=np.float64);weights=np.exp(-.5*(index/1.5)**2);weights/=weights.sum()
    def smooth(value):return convolve1d(convolve1d(value,weights,axis=-2,mode='reflect'),weights,axis=-1,mode='reflect')
    mx,my=smooth(x),smooth(y)
    vx,vy=np.maximum(smooth(x*x)-mx*mx,0),np.maximum(smooth(y*y)-my*my,0)
    covariance=smooth(x*y)-mx*my
    score=((2*mx*my+.01**2)*(2*covariance+.03**2))/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
    return float(score[...,5:-5,5:-5].mean())


def independent_metrics(a,b,initial,mask,reference):
    a,b,initial,reference=[np.asarray(value,np.float64) for value in (a,b,initial,reference)]
    mask=np.asarray(mask,bool);af,bf=a[1:5],b[1:5]
    drift_a=float(np.abs(af-initial)[...,mask].mean());drift_b=float(np.abs(bf-initial)[...,mask].mean())
    outside_a=float(np.abs(af-initial)[...,~mask].mean());outside_b=float(np.abs(bf-initial)[...,~mask].mean())
    mse=float(np.square(af-reference[1:5]).mean())
    return {'background_drift_a':drift_a,'background_drift_b':drift_b,'background_drift_mean':.5*(drift_a+drift_b),
        'pair_background_difference':float(np.abs(af-bf)[...,mask].mean()),
        'outside_mask_change_a':outside_a,'outside_mask_change_b':outside_b,'outside_mask_change_mean':.5*(outside_a+outside_b),
        'outside_mask_temporal_a':float(np.abs(af[1:]-af[:-1])[...,~mask].mean()),
        'outside_mask_temporal_b':float(np.abs(bf[1:]-bf[:-1])[...,~mask].mean()),
        'outside_mask_pair_difference':float(np.abs(af-bf)[...,~mask].mean()),
        'factual_replay_mse':mse,'factual_replay_psnr_db':None if mse==0 else -10*np.log10(mse),
        'factual_replay_ssim':independent_ssim(af,reference[1:5])}


def measure_campaign(directory,role):
    rows=[]
    methods=['M0','B_anchor','M2'] if role=='weight_baseline' else ['M2']
    for case,seed in IDENTITIES:
        for method in methods:
            folder=Path(directory)/(case+'_seed'+str(seed)+'_'+method);metadata=json_load(folder/'pair.json');view=metadata['selected_view']
            with np.load(folder/'arrays.npz',allow_pickle=False) as values:
                a,b,initial,mask,reference=values['generated_a'][view],values['generated_b'][view],values['initial'][view],values['mask'],values['factual_reference'][view]
                scores=independent_metrics(a,b,initial,mask,reference)
                checked,_=measure_pair(a,b,initial,mask,reference)
            errors={}
            for key,value in scores.items():
                if value is None: require(checked[key] is None,'Factual exact-match PSNR disagreement')
                else:
                    error=abs(value-checked[key]);errors[key]=error
                    require(error<=5e-12,'Independent metric mismatch: '+folder.name+'/'+key)
            diagnostic=json_load(folder/'guidance_diagnostics.json')
            records=diagnostic['guidance_records']
            rows.append({'case_id':case,'seed':seed,'method':method,'campaign_role':role,'pair_weight':WEIGHTS[role],
                'selected_view':view,'metrics':scores,'evaluator_check_max_abs':max(errors.values()),
                'correction_records':records,'local_total_loss_increase_steps':sum(item['loss_after']['total']>item['loss_before']['total'] for item in records),
                'first_gradient_archive_sha256':sha(folder/'gradient_evidence.npz') if (folder/'gradient_evidence.npz').exists() else None})
    return rows


def alpha_contrasts(rows):
    lookup={(row['campaign_role'],row['case_id'],row['seed'],row['method']):row['metrics'] for row in rows}
    result={'per_case_seed':[],'per_case_seed_mean':[],'descriptive_case_mean':[]}
    keys=('background_drift_mean','pair_background_difference','outside_mask_change_mean','factual_replay_mse','factual_replay_psnr_db','factual_replay_ssim')
    for role in WEIGHTS:
        if not any(key[0]==role for key in lookup):continue
        for case,seed in IDENTITIES:
            candidate=lookup[(role,case,seed,'M2')];anchor=lookup[('weight_baseline',case,seed,'B_anchor')]
            unguided=lookup[('weight_baseline',case,seed,'M0')]
            def delta(reference):return {key:None if candidate[key] is None or reference[key] is None else candidate[key]-reference[key] for key in keys}
            result['per_case_seed'].append({'role':role,'pair_weight':WEIGHTS[role],'case_id':case,'seed':seed,'M2_minus_B_anchor':delta(anchor),'M2_minus_M0':delta(unguided)})
        for case in CASES:
            selected=[row for row in result['per_case_seed'] if row['role']==role and row['case_id']==case]
            result['per_case_seed_mean'].append({'role':role,'pair_weight':WEIGHTS[role],'case_id':case,
                'seeds':[0,1],'M2_minus_B_anchor':{key:float(np.mean([row['M2_minus_B_anchor'][key] for row in selected]))
                    if all(row['M2_minus_B_anchor'][key] is not None for row in selected) else None for key in keys}})
        selected=[row for row in result['per_case_seed_mean'] if row['role']==role]
        result['descriptive_case_mean'].append({'role':role,'pair_weight':WEIGHTS[role],'windows':3,'case_seed_units':6,
            'M2_minus_B_anchor':{key:float(np.mean([row['M2_minus_B_anchor'][key] for row in selected]))
                if all(row['M2_minus_B_anchor'][key] is not None for row in selected) else None for key in keys}})
    result['note']='Exploratory descriptive differences; three windows, six case/seed units, physical scene independence unverified. Lower drift/pair-gap/MSE is better; higher PSNR/SSIM is better.'
    return result


def self_test():
    load_manifest()
    for role,digest in MATRIX_CONFIG_SHA.items():
        require(sha(ROOT/'configs/milestone2'/('strict_'+role+'_20261128.yaml'))==digest,'Frozen matrix config pin differs')
    initial=np.full((3,16,16),.25,dtype=np.float32)
    a=np.full((5,3,16,16),.35,dtype=np.float32);b=np.full_like(a,.45);reference=np.full_like(a,.33)
    mask=np.zeros((16,16),bool);mask[:2]=True
    scores=independent_metrics(a,b,initial,mask,reference);checked,_=measure_pair(a,b,initial,mask,reference)
    require(abs(scores['background_drift_mean']-.15)<1e-7,'Independent drift arithmetic failed')
    require(abs(scores['pair_background_difference']-.1)<1e-7,'Independent pair arithmetic failed')
    require(max(abs(scores[key]-checked[key]) for key in scores)<=5e-12,'Independent metric control failed')
    a[0]=0.;b[0]=1.;reference[0]=1.
    require(independent_metrics(a,b,initial,mask,reference)==scores,'Current slot leaked into metrics')
    require(alpha_contrasts([])['per_case_seed']==[],'Empty contrast incorrectly populated')
    with tempfile.TemporaryDirectory() as folder:
        left,right=Path(folder)/'anchor',Path(folder)/'zero'
        diagnostics=[]
        for directory,method,weight in ((left,'B_anchor',1.),(right,'M2',0.)):
            directory.mkdir()
            np.savez(directory/'arrays.npz',saved=np.array([.1,.2],np.float32))
            np.savez(directory/'gradient_evidence.npz',gradient=np.array([.3,.4],np.float32))
            metadata={'method':method,'source_digest':'a'*64,'settings':{'pair_weight':weight},'timing':{'seconds':weight}}
            diagnostic={'method':method,'denoising_seconds':weight,'anchor_weight':1.,'pair_weight':0.,'step_size':.001,'trust_ratio':.001,
                'sigmas':[1.],'guidance_records':[{'step':step,'branches':[{'status':'applied','gradient_nonzero':True,'realized_delta_rms':.001} for _ in range(2)]} for step in (30,40,45)]}
            (directory/'pair.json').write_text(json.dumps(metadata));(directory/'guidance_diagnostics.json').write_text(json.dumps(diagnostic));diagnostics.append(diagnostic)
        require(pair_compare(left,right,zero=True)['exact_equal'],'Active-zero normalization test failed')
        diagnostics[1]['sigmas']=[2.];(right/'guidance_diagnostics.json').write_text(json.dumps(diagnostics[1]))
        require(not pair_compare(left,right,zero=True)['exact_equal'],'Changed scientific scheduler record was ignored')
        metadata=json_load(right/'pair.json');metadata['source_digest']='b'*64;(right/'pair.json').write_text(json.dumps(metadata))
        try:pair_compare(left,right,zero=True)
        except ValueError:pass
        else:raise AssertionError('Zero-pair source mismatch accepted')
    print(json.dumps({'self_test':'passed','manifest_entries':6,'new_model_or_gpu_calls':0}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sentinel',type=Path);parser.add_argument('--baseline',type=Path)
    parser.add_argument('--zero',type=Path);parser.add_argument('--quarter',type=Path)
    parser.add_argument('--output',type=Path);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test();return
    require(args.baseline is not None and args.sentinel is not None and args.output is not None,'Provide baseline, sentinel and output')
    require(args.quarter is None or args.zero is not None,'Quarter analysis requires all six active-zero controls')
    policy_path=HERE/'scheduler_metadata_order_policy.json'
    report={'status':'running','script_sha256':sha(Path(__file__)),'cache_manifest_sha256':MANIFEST_SHA,
        'scheduler_metadata_policy':json_load(policy_path),'scheduler_metadata_policy_sha256':sha(policy_path),
        'new_model_or_gpu_calls':0,'holdout_consumed':False,'runs':{},'controls':{},'metric_rows':[],
        'prespecified_source_sha256':MATRIX_SOURCE_SHA,'prespecified_config_sha256':MATRIX_CONFIG_SHA,
        'prespecified_sentinel_run_sha256':SENTINEL_RUN_SHA,
        'limitations':['Strict repeatability does not establish exact gradients, action accuracy or generalization.',
            'Only first-step gradient arrays are saved; later scientific correction records are compared exactly.',
            'Prior default-backend outputs supply cached inputs only; all scientific controls are recomputed strict runs.']}
    try:
        manifest=load_manifest()
        require(sha(args.sentinel/'run.json')==SENTINEL_RUN_SHA,'Approved bridge sentinel record changed')
        sentinel,sentinel_audit=audit_sentinel(args.sentinel,'sentinel');report['runs']['prior_sentinel']=sentinel_audit
        require(sentinel['run_id']==SENTINEL_RUN and sentinel['source_digest']==SENTINEL_SOURCE_SHA,'Bridge sentinel identity/source differs')
        baseline,report['runs']['weight_baseline']=audit_matrix(args.baseline,'weight_baseline',manifest)
        bridge_scheduler=scheduler_semantics(sentinel['scheduler_config'],baseline['scheduler_config'])
        report['controls']['bridge_scheduler_semantics']=bridge_scheduler
        require(bridge_scheduler['scientific_equal'],'Scientific scheduler configuration changed across source bridge')
        bridge={method:pair_compare(args.sentinel/(CASES[0]+'_seed0_'+method),args.baseline/(CASES[0]+'_seed0_'+method),bridge=True) for method in ('M0','B_anchor','M2')}
        report['controls']['prior_sentinel_numerical_bridge']=bridge
        count=sum(len(values) for item in bridge.values() for values in item['arrays'].values())
        report['controls']['prior_sentinel_bridge_native_array_count']=count
        require(count==39,'Sentinel bridge lacks the exact39saved arrays/first-gradient records')
        require(all(result['exact_equal'] for result in bridge.values()),'Prior sentinel numerical bridge failed')
        report['metric_rows']+=measure_campaign(args.baseline,'weight_baseline')
        if args.zero is not None:
            zero,report['runs']['weight_zero_pair']=audit_matrix(args.zero,'weight_zero_pair',manifest)
            report['controls']['zero_campaign_invariants']=campaign_invariants(baseline,zero,args.baseline,args.zero)
            recovery={case+'_seed'+str(seed):pair_compare(args.baseline/(case+'_seed'+str(seed)+'_B_anchor'),args.zero/(case+'_seed'+str(seed)+'_M2'),zero=True) for case,seed in IDENTITIES}
            report['controls']['all_six_active_zero_recoveries']=recovery
            require(len(recovery)==6 and all(result['exact_equal'] for result in recovery.values()),'At least one active-zero recovery failed')
            report['metric_rows']+=measure_campaign(args.zero,'weight_zero_pair')
        if args.quarter is not None:
            quarter,report['runs']['weight_quarter']=audit_matrix(args.quarter,'weight_quarter',manifest)
            report['controls']['quarter_campaign_invariants']=campaign_invariants(baseline,quarter,args.baseline,args.quarter)
            report['metric_rows']+=measure_campaign(args.quarter,'weight_quarter')
        report['alpha_contrasts']=alpha_contrasts(report['metric_rows'])
        report['status']='passed'
    except BaseException as exc:
        report.update(status='failed',reason=repr(exc),traceback=traceback.format_exc());raise
    finally:atomic_json(args.output,report)
    print(json.dumps({'status':report['status'],'output':str(args.output),'metric_rows':len(report['metric_rows'])},indent=2))


if __name__=='__main__':main()
