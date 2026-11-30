#!/usr/bin/env python3
"""Independent CPU artifact audit and exact strict-rollout comparisons.

Reads immutable completed runs. Writes only the explicitly chosen audit JSON.
No model loading, GPU calls, training, submission or historical artifact edits.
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

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import yaml
from causal_guidance.utils.provenance import atomic_json
from validate_pilot_artifacts import validate_pilot_artifacts

CASE = 'official_899_start8'
BASELINE = 'pilot_a7a01624017344a5e44d'
INPUT_SHA = '203228a92525ff37b8318fa381a62390f1b65455299f15e41a75f9d80bc09ec8'
BASELINE_RUN_SHA = '466df11c12259a90fabf29ade8368cafc206111d8784fec57f3f73c39fab1e91'
BASELINE_PROVENANCE_SHA = '1e738e746de3894ac1585f1ca9e8021b4e7ba71fea877eee88053835bf27c6e1'
FIXED_STRICT = 'guidance_diagnostic_strict_retry_20261128_1db5cd58472334106183'
FIXED_STRICT_RUN_SHA = 'abd152b4ffa33873a931f08d14ad303f5a064536cfd1d3154ad1abad5e9b42be'
PAIR_ADMIN_FIELDS = ('run_id', 'experiment_id', 'slurm_job_id', 'started_utc', 'finished_utc',
                     'timing', 'artifacts', 'arrays_sha256')
CONFIG_ADMIN_FIELDS = ('control_role', 'submission_preflight_path')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value: raise ValueError(message)


def json_load(path): return json.loads(Path(path).read_text())


def different_paths(left, right, path=''):
    if type(left) != type(right): return [path + ':type']
    if isinstance(left, dict):
        result=[path+'/'+key+':missing' for key in sorted(set(left)^set(right))]
        for key in sorted(set(left)&set(right)): result.extend(different_paths(left[key],right[key],path+'/'+key))
        return result
    if isinstance(left, list):
        if len(left)!=len(right): return [path+':length']
        return [item for i,(a,b) in enumerate(zip(left,right)) for item in different_paths(a,b,path+'/'+str(i))]
    return [] if left==right else [path]


def scientific_pair(metadata, zero_pair=False):
    ignored=set(PAIR_ADMIN_FIELDS) | ({'method'} if zero_pair else set())
    return {key:value for key,value in metadata.items() if key not in ignored}


def scientific_diagnostics(diagnostic, zero_pair=False):
    ignored={'denoising_seconds'} | ({'method'} if zero_pair else set())
    return {key:value for key,value in diagnostic.items() if key not in ignored}


def compare_npz(left, right):
    with np.load(left,allow_pickle=False) as a, np.load(right,allow_pickle=False) as b:
        require(set(a.files)==set(b.files),'Array key sets differ: '+str(left))
        result={}
        for key in sorted(a.files):
            x,y=a[key],b[key]
            require(x.shape==y.shape and x.dtype==y.dtype,'Array native shape/dtype differs: '+key)
            require(np.isfinite(x).all() and np.isfinite(y).all(),'Nonfinite array: '+key)
            raw_x,raw_y=x.tobytes(),y.tobytes()
            delta=y.astype(np.float64)-x.astype(np.float64)
            norm=float(np.linalg.norm(x.astype(np.float64).ravel()))
            result[key]={'native_bytes_equal':raw_x==raw_y,'shape':list(x.shape),'dtype':str(x.dtype),
                'left_bytes_sha256':hashlib.sha256(raw_x).hexdigest(),'right_bytes_sha256':hashlib.sha256(raw_y).hexdigest(),
                'max_abs_difference':float(np.abs(delta).max()) if delta.size else 0.,
                'relative_l2':float(np.linalg.norm(delta.ravel()))/norm if norm else None,
                'different_elements':int(np.count_nonzero(x!=y))}
    return result


def compare_pairs(left, right, zero_pair=False):
    left,right=Path(left),Path(right)
    metadata=[json_load(folder/'pair.json') for folder in (left,right)]
    diagnostics=[json_load(folder/'guidance_diagnostics.json') for folder in (left,right)]
    arrays={'arrays.npz':compare_npz(left/'arrays.npz',right/'arrays.npz')}
    has_gradient=[(folder/'gradient_evidence.npz').is_file() for folder in (left,right)]
    require(has_gradient[0]==has_gradient[1],'First-step gradient evidence availability differs')
    if has_gradient[0]: arrays['gradient_evidence.npz']=compare_npz(left/'gradient_evidence.npz',right/'gradient_evidence.npz')
    if zero_pair:
        require([item['method'] for item in metadata]==['B_anchor','M2'],'Zero-pair identities must be B_anchor then M2')
        for item,diag in zip(metadata,diagnostics):
            require(item['settings']['pair_weight']==0. and item['settings']['anchor_weight']==1.,'Zero-pair weights incorrect')
            require(item['settings']['step_size']>0 and item['settings']['trust_ratio']>0,'Zero-pair control accidentally uses zero strength')
            corrections=diag['guidance_records']
            require([entry['step'] for entry in corrections]==[30,40,45],'Active correction schedule missing')
            require(all(branch['status']=='applied' and branch['realized_delta_rms']>0 and branch['gradient_nonzero']
                for entry in corrections for branch in entry['branches']),'Zero-pair control lacks active applied branch corrections')
        require(has_gradient[0],'Zero-pair lacks first-step gradient evidence')
    meta_diff=different_paths(scientific_pair(metadata[0],zero_pair),scientific_pair(metadata[1],zero_pair))
    diag_diff=different_paths(scientific_diagnostics(diagnostics[0],zero_pair),scientific_diagnostics(diagnostics[1],zero_pair))
    return {'left':str(left),'right':str(right),'zero_pair_active_control':zero_pair,'arrays':arrays,
        'scientific_pair_metadata_differences':meta_diff,'scientific_diagnostic_differences':diag_diff,
        'exact_equal':not meta_diff and not diag_diff and all(item['native_bytes_equal'] for values in arrays.values() for item in values.values()),
        'excluded_pair_fields':list(PAIR_ADMIN_FIELDS)+(['method'] if zero_pair else []),
        'excluded_diagnostic_fields':['denoising_seconds']+(['method'] if zero_pair else [])}


def audit_run(directory, role):
    directory=Path(directory).resolve()
    run=json_load(directory/'run.json'); cfg=run['config']; spec=run['specification']
    require(run.get('status')=='completed' and run.get('sources_unchanged') is True,'Strict run incomplete or sources changed')
    require(cfg.get('budget_policy')=='strict_rollout_20261128' and cfg.get('control_role')==role,'Wrong strict control role/policy')
    require(cfg.get('case_ids')==[CASE] and cfg.get('seeds')==[0],'Unexpected case/seed matrix')
    require(cfg.get('numerical_mode')=='strict_deterministic' and cfg.get('cublas_workspace_config')==':4096:8','Strict configuration missing')
    methods=['B_anchor','M2'] if role=='zero_pair' else ['M0','B_anchor','M2']
    require(cfg.get('methods')==methods,'Method order differs from prespecified control')
    expected_guidance={'guidance_steps':[30,40,45],'step_size':.001,'trust_ratio':.001,'anchor_weight':1.,
                       'pair_weight':0. if role=='zero_pair' else 1.,'gradient_mode':'exact_current_step'}
    require(cfg.get('guidance')==expected_guidance,'Unexpected guidance settings')
    require(run.get('observation_encodings')==0 and run.get('noise_draws')==0,'Run generated new stochastic inputs')
    require(run.get('source_digest')==run.get('launch_source_digest'),'Launch/executed source pin mismatch')
    require(run.get('frozen_state_unchanged') is True and run.get('frozen_state_sha256')==run.get('frozen_state_after_sha256'),'Frozen state evidence invalid')
    baseline=ROOT/'results/milestone2'/BASELINE
    require(sha(baseline/'run.json')==BASELINE_RUN_SHA,'Original baseline record changed')
    require(run['frozen_state_sha256']==json_load(baseline/'run.json')['frozen_state_sha256'],'Frozen model differs from baseline')
    strict_path=ROOT/'results/milestone2'/FIXED_STRICT/'run.json'
    require(sha(strict_path)==FIXED_STRICT_RUN_SHA,'Fixed-state strict reference changed')
    strict=json_load(strict_path); ref_backend=strict['numerical_backend']; backend=run['numerical_backend']
    expected_backend={'deterministic_algorithms':True,'deterministic_warn_only':False,'cudnn_deterministic':True,
        'cudnn_benchmark':False,'cublas_workspace_config':':4096:8','cudnn_allow_tf32':ref_backend['cudnn_allow_tf32'],
        'matmul_allow_tf32':ref_backend['matmul_allow_tf32'],'float32_matmul_precision':ref_backend['float32_matmul_precision'],
        'cuda_runtime':ref_backend['cuda'],'cudnn_version':ref_backend['cudnn']}
    require(backend==expected_backend and run['torch']==ref_backend['torch'] and run['gpu']==ref_backend['gpu'],'Strict numerical backend differs')
    unit=directory/'inputs'/(CASE+'_seed0'); provenance=json_load(unit/'provenance.json')
    require(sha(unit/'inputs.npz')==INPUT_SHA and spec['inputs_sha256']==INPUT_SHA,'Cached baseline archive is not byte-identical')
    require(spec['reference_run_sha256']==BASELINE_RUN_SHA and spec['reference_provenance_sha256']==BASELINE_PROVENANCE_SHA,'Reference provenance pins differ')
    require(provenance.get('cached_from_campaign')==BASELINE and provenance.get('cached_source_run_sha256')==BASELINE_RUN_SHA
        and provenance.get('cached_source_provenance_sha256')==BASELINE_PROVENANCE_SHA,'Copied-input lineage missing')
    require(provenance.get('observation_reencoded') is False and provenance.get('noise_resampled') is False,'Observation/noise reuse declarations missing')
    original_provenance_path=baseline/'inputs'/(CASE+'_seed0')/'provenance.json'
    require(sha(original_provenance_path)==BASELINE_PROVENANCE_SHA,'Original input provenance changed')
    original_provenance=json_load(original_provenance_path)
    for key,value in original_provenance.items(): require(provenance.get(key)==value,'Copied provenance changed: '+key)
    require(json_load(directory/'source_manifest.json')==run['source_manifest'],'Source manifest records disagree')
    with tarfile.open(directory/'source_snapshot.tar.gz','r:gz') as archive:
        for name,digest in run['source_manifest'].items():
            stream=archive.extractfile(name); require(stream is not None,'Archived source missing: '+name)
            require(hashlib.sha256(stream.read()).hexdigest()==digest,'Archived source hash differs: '+name)
        config_paths=[name for name,digest in run['source_manifest'].items() if name.endswith('.yaml') and digest==run['launch_config_sha256']]
        require(len(config_paths)==1,'Launch configuration is not uniquely pinned in snapshot')
        require(yaml.safe_load(archive.extractfile(config_paths[0]).read())==cfg,'Archived launch config differs from executed config')
    validation=validate_pilot_artifacts(directory,verify_video_decode=True)
    return run,{'run':str(directory),'role':role,'run_sha256':sha(directory/'run.json'),
        'source_digest':run['source_digest'],'launch_config_sha256':run['launch_config_sha256'],
        'numerical_backend':backend,'torch':run['torch'],'gpu':run['gpu'],'host':run['host'],
        'strict_and_cached_input_guards':'passed','artifact_validation':validation}


def scheduler_semantics(left,right):
    """Ignore only order of Diffusers' uniquely named default-membership set.

    Raw metadata remains visible. No scheduler values or numeric tolerances change.
    Policy and installed-code SHA were saved before the repeat comparison.
    """
    key='_use_default_values'
    a,b=left.get(key,[]),right.get(key,[])
    valid=all(isinstance(value,list) and all(isinstance(name,str) for name in value)
        and len(value)==len(set(value)) for value in (a,b))
    presence_equal=(key in left)==(key in right)
    members_equal=valid and presence_equal and set(a)==set(b)
    other_equal={k:v for k,v in left.items() if k!=key}=={k:v for k,v in right.items() if k!=key}
    raw_differences=different_paths(left,right,'scheduler_config')
    order_difference={key:{'left':a,'right':b,'same_unique_members':True}} if members_equal and a!=b else {}
    return {'raw_exact_equal':left==right,'scientific_equal':bool(members_equal and other_equal),
        'unique_string_default_names':valid,'default_field_presence_equal':presence_equal,'default_members_equal':bool(members_equal),
        'all_other_scheduler_fields_exact':other_equal,'raw_differences':raw_differences,
        'metadata_order_differences':order_difference,
        'policy':'scheduler_default_name_order_only_v1'}


def compare_complete(left_dir,left,right_dir,right):
    require(left['config']['control_role']=='sentinel' and right['config']['control_role']=='process_repeat','Expected sentinel then independent process repeat')
    config_left={k:v for k,v in left['config'].items() if k not in CONFIG_ADMIN_FIELDS}
    config_right={k:v for k,v in right['config'].items() if k not in CONFIG_ADMIN_FIELDS}
    require(config_left==config_right,'Scientific or resource config differs across repeat')
    require(left['slurm_job_id']!=right['slurm_job_id'],'Repeat is not an independent Slurm process')
    fields=('source_digest','launch_source_digest','cohort_sha256','frozen_state_sha256','frozen_state_after_sha256',
            'environment_lock_sha256','numerical_backend','torch','gpu','precision')
    run_differences={key:different_paths(left.get(key),right.get(key),key) for key in fields if left.get(key)!=right.get(key)}
    scheduler=scheduler_semantics(left['scheduler_config'],right['scheduler_config'])
    if not scheduler['scientific_equal']:run_differences['scheduler_config']=scheduler['raw_differences'] or ['invalid default-name metadata']
    pairs={method:compare_pairs(Path(left_dir)/(CASE+'_seed0_'+method),Path(right_dir)/(CASE+'_seed0_'+method)) for method in ('M0','B_anchor','M2')}
    return {'run_scientific_differences':run_differences,'pairs':pairs,'scheduler_comparison':scheduler,
        'metadata_order_differences':scheduler['metadata_order_differences'],
        'raw_scheduler_config_equal':scheduler['raw_exact_equal'],
        'exact_equal':not run_differences and all(result['exact_equal'] for result in pairs.values()),
        'excluded_config_fields':list(CONFIG_ADMIN_FIELDS),'independent_job_ids':[left['slurm_job_id'],right['slurm_job_id']],
        'hosts':[left['host'],right['host']]}


def self_test():
    require(different_paths({'a':[1,2]},{'a':[1,3]})==['/a/1'],'JSON comparison control failed')
    require(scientific_diagnostics({'method':'M2','denoising_seconds':3,'solver_advances':[50,50]},True)=={'solver_advances':[50,50]},'Declared ignore policy failed')
    first={'prediction_type':'v_prediction','_use_default_values':['a','b']}
    second={'prediction_type':'v_prediction','_use_default_values':['b','a']}
    comparison=scheduler_semantics(first,second)
    require(comparison['scientific_equal'] and not comparison['raw_exact_equal'] and comparison['metadata_order_differences'],'Set-order policy control failed')
    require(not scheduler_semantics(first,{**second,'_use_default_values':['b','c']})['scientific_equal'],'Changed default member accepted')
    require(not scheduler_semantics(first,{**second,'_use_default_values':['a','a']})['scientific_equal'],'Duplicate default member accepted')
    require(not scheduler_semantics(first,{**second,'prediction_type':'epsilon'})['scientific_equal'],'Changed scheduler value accepted')
    require(not scheduler_semantics({'_use_default_values':[]},{})['scientific_equal'],'Missing metadata field silently normalized')
    with tempfile.TemporaryDirectory() as folder:
        a,b=Path(folder)/'a.npz',Path(folder)/'b.npz'
        np.savez(a,x=np.array([1.,2.],dtype=np.float32));np.savez(b,x=np.array([1.,2.],dtype=np.float32))
        require(compare_npz(a,b)['x']['native_bytes_equal'],'Identical arrays rejected')
        np.savez(b,x=np.array([1.,3.],dtype=np.float32))
        require(not compare_npz(a,b)['x']['native_bytes_equal'],'Changed array missed')
        np.savez(b,x=np.array([1.,2.],dtype=np.float64))
        try: compare_npz(a,b)
        except ValueError: pass
        else: raise AssertionError('Changed native dtype accepted')
    print(json.dumps({'self_test':'passed','gpu_or_model_calls':0}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sentinel',type=Path);parser.add_argument('--repeat',type=Path)
    parser.add_argument('--zero-pair',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test: self_test();return
    require(args.output is not None and (args.sentinel is not None or args.zero_pair is not None),'Provide input run(s) and --output')
    require(args.repeat is None or args.sentinel is not None,'Repeat comparison requires sentinel')
    policy_path=Path(__file__).with_name('scheduler_metadata_order_policy.json')
    report={'status':'running','script_sha256':sha(Path(__file__)),'model_or_gpu_calls':0,
        'scheduler_metadata_policy':json_load(policy_path),'scheduler_metadata_policy_sha256':sha(policy_path),
        'holdout_consumed':False,'runs':{},'comparisons':{},
        'limitations':['Saved first-step gradients do not include every later gradient tensor.',
            'Exact repeatability on one input does not establish action accuracy or generalization.',
            'Video files are decoded and validated separately; scientific equality uses saved numeric arrays.']}
    try:
        loaded={}
        for role,path in (('sentinel',args.sentinel),('process_repeat',args.repeat),('zero_pair',args.zero_pair)):
            if path is not None: loaded[role],report['runs'][role]=audit_run(path,role)
        if args.repeat is not None:
            report['comparisons']['independent_full_rollout']=compare_complete(args.sentinel,loaded['sentinel'],args.repeat,loaded['process_repeat'])
        if args.zero_pair is not None:
            report['comparisons']['active_zero_pair_vs_anchor']=compare_pairs(args.zero_pair/(CASE+'_seed0_B_anchor'),args.zero_pair/(CASE+'_seed0_M2'),True)
        report['status']='passed' if all(item['exact_equal'] for item in report['comparisons'].values()) else 'comparison_mismatch'
    except BaseException as exc:
        report.update(status='failed_integrity',reason=repr(exc),traceback=traceback.format_exc())
        raise
    finally: atomic_json(args.output,report)
    print(json.dumps({'status':report['status'],'output':str(args.output),'runs':list(report['runs'])},indent=2))
    if report['status']!='passed': raise SystemExit(2)


if __name__=='__main__': main()
