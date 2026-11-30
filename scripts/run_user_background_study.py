#!/usr/bin/env python3
"""Bounded strict two-camera guidance study using exact user-selected masks.

Historical cached observations/noise/actions and sampler remain unchanged. New
loss masks are separate from the old cached-mask provenance. Controls gate all
subsequent work; an incomplete allocation preserves every completed artifact.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import random
import resource
import signal
import socket
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from causal_guidance.utils.provenance import atomic_json,digest_json,source_digest
from diagnose_guidance import sha,utc,verify_launch_snapshot,configure_launch_environment

POLICY='user_background_20261130'
CASES=['official_899_start8','official_1799_start23','official_18599_start14']
METHODS=['B_anchor','M2_full','M2_quarter']
METHOD_SETTINGS={'M0_control':('M0',1.),'B_anchor':('B_anchor',1.),
                 'M2_zero_control':('M2',0.),'M2_full':('M2',1.),'M2_quarter':('M2',.25)}
MANIFEST='annotations/user_background_20261130/manifest.json'
MANIFEST_SHA='fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
HISTORICAL_CONFIG='configs/milestone2/strict_weight_baseline_20261128.yaml'
HISTORICAL_CONFIG_SHA='927993a289adc48a5736d34613546f8717a1b8605195b592ea093ed8080d1e97'
PROTOCOL='docs/environment/user_background_20261130/protocol.json'
PROTOCOL_SHA='2e5f680d8e7ee618ab59bef2c12717b531e85512957c88241ef737e010eb9f00'
M0_ARRAY_KEYS=['generated_a','generated_b','raw_vae_a','raw_vae_b','latents_a','latents_b','initial','factual_reference']
EXPECTED_COUNTS={'denoiser_forwards':2228,'solver_advances':2000,'decoder_vjps':114,
                 'denoiser_vjps':114,'guidance_per_view_decodes':684}


def validate_configuration(config):
    expected={'active_phase':2,'split':'dev','budget_policy':POLICY,'case_ids':CASES,'seeds':[0,1],
              'methods':METHODS,'mask_manifest':MANIFEST,'mask_manifest_sha256':MANIFEST_SHA,
              'historical_config':HISTORICAL_CONFIG,'protocol_path':PROTOCOL,'protocol_sha256':PROTOCOL_SHA,
              'guidance_views':[0,1],'numerical_mode':'strict_deterministic','cublas_workspace_config':':4096:8',
              'network_precision':'native_bfloat16','phase2_gpu_hours_cap':14.,'host_memory':'24G','gpu_type':'a100',
              'gpu_walltime_hours':.5,'soft_budget_seconds':1500,'cleanup_reserve_seconds':90,
              'submission_preflight_path':'docs/environment/user_background_20261130/submission_preflight.json',
              'guidance':{'guidance_steps':[30,40,45],'step_size':.001,'trust_ratio':.001,
                          'anchor_weight':1.,'gradient_mode':'exact_current_step'}}
    for key,value in expected.items():
        if config.get(key)!=value:
            raise ValueError('Unexpected bounded user-background setting: '+key)
    if any(type(v) is not int for v in config['seeds']+config['guidance_views']+config['guidance']['guidance_steps']):
        raise ValueError('Unit/view/step identities must be integers')
    return config


def read_native_mask(row,root=None):
    """Load exact authorized binary pixels, including coverage above old80% cap."""
    import numpy as np
    root=ROOT if root is None else Path(root)
    path=root/row['mask_path']
    if sha(path)!=row['mask_sha256']:
        raise ValueError('User mask file changed: '+row['task_id'])
    mask=np.load(path,allow_pickle=False)
    if mask.dtype!=np.uint8 or mask.shape!=(192,320) or not np.isin(mask,[0,1]).all():
        raise ValueError('User mask must remain native binary uint8')
    if int(mask.sum())!=row['selected_pixels'] or mask.mean()<.01:
        raise ValueError('User mask pixel count/coverage differs or is negligible')
    import hashlib
    if hashlib.sha256(mask.tobytes()).hexdigest()!=row['native_binary_raster_sha256']:
        raise ValueError('User mask native raster changed')
    return mask


def execution_schedule(units):
    expected=[(case,seed) for case in CASES for seed in (0,1)]
    if [(u['case_id'],u['seed']) for u in units]!=expected:
        raise ValueError('Expected exactly six ordered cached units')
    schedule=[]
    for index,unit in enumerate(units):
        labels=['M0_control','B_anchor','M2_zero_control','M2_full','M2_quarter'] if index==0 else METHODS
        for method in labels:
            schedule.append({'unit_index':index,'case_id':unit['case_id'],'seed':unit['seed'],
                             'method':method,'pair_id':f"{unit['case_id']}_seed{unit['seed']}_{method}",
                             'technical_control':method in ('M0_control','M2_zero_control')})
    return schedule


def require_execution_gate(entry,checks):
    if entry['method']!='M0_control' and not checks.get('m0_bridge',{}).get('passed'):
        raise RuntimeError('M0 bridge must pass before guided model calls')
    if entry['method'] not in ('M0_control','B_anchor','M2_zero_control') or entry['unit_index']>0:
        if not checks.get('active_zero_pair',{}).get('passed'):
            raise RuntimeError('Active zero-pair recovery must pass before guided expansion')


def plan(config):
    import yaml
    from run_strict_pilot import plan_weight_study
    validate_configuration(config)
    for path,digest in ((MANIFEST,MANIFEST_SHA),(HISTORICAL_CONFIG,HISTORICAL_CONFIG_SHA),(PROTOCOL,PROTOCOL_SHA)):
        if sha(ROOT/path)!=digest:raise ValueError('Pinned study input changed: '+path)
    manifest=json.loads((ROOT/MANIFEST).read_text());protocol=json.loads((ROOT/PROTOCOL).read_text())
    if manifest['status']!='completed' or manifest['counts']!={'cases':15,'tasks':30,'direct_masks':18,'inherited_masks':12,'direct_nonempty_drafts':7}:
        raise ValueError('Incomplete user mask import')
    if protocol['mask_manifest_sha256']!=MANIFEST_SHA or protocol['expected_counts']!=EXPECTED_COUNTS:
        raise ValueError('Protocol differs from prespecified study')
    for key in ('raw_return','authorization'):
        if sha(ROOT/manifest[key+'_path'])!=manifest[key+'_sha256']:
            raise ValueError('Mask authorization/return changed')
    indexed={(r['case_id'],r['view_index']):r for r in manifest['tasks']}
    if len(indexed)!=30 or len(manifest['tasks'])!=30:raise ValueError('Duplicate/missing user masks')
    masks={}
    for case in CASES:
        masks[case]={}
        for view in (0,1):
            row=indexed[(case,view)];read_native_mask(row)
            if row['mask_origin']!='direct' or row['source_task_id']!=row['task_id']:
                raise ValueError('This strict matrix must use the three directly marked starts')
            masks[case][str(view)]={key:row[key] for key in ('task_id','case_id','view_index','mask_path','mask_sha256',
                'mask_png_path','mask_png_sha256','native_binary_raster_sha256','selected_pixels','coverage',
                'mask_origin','source_task_id','source_ui_status','target_ui_status','target_image_path','target_image_sha256')}
    base=plan_weight_study(yaml.safe_load((ROOT/HISTORICAL_CONFIG).read_text()))
    reference=protocol['reference_run']
    if sha(ROOT/reference['path'])!=reference['sha256']:raise ValueError('Strict M0 reference run changed')
    reference_run=json.loads((ROOT/reference['path']).read_text())
    if (reference_run['status']!='completed' or reference_run['frozen_state_unchanged'] is not True
            or reference_run['frozen_state_sha256']!=base['reference_frozen_state_sha256']):
        raise ValueError('Strict reference is not a completed frozen-model result')
    for filename,digest in protocol['m0_reference']['files'].items():
        if sha(ROOT/protocol['m0_reference']['directory']/filename)!=digest:raise ValueError('M0 reference artifact changed')
    pair=json.loads((ROOT/protocol['m0_reference']['directory']/'pair.json').read_text())
    if (pair['status'],pair['case_id'],pair['seed'],pair['method'])!=('completed',CASES[0],0,'M0'):
        raise ValueError('M0 reference identity differs')
    schedule=execution_schedule(base['units'])
    return {**base,'budget_policy':POLICY,'control_role':'user_background_two_camera_study','methods':METHODS,
            'pairs':20,'main_pairs':18,'control_pairs':2,'schedule':schedule,'user_masks':masks,
            'mask_manifest':MANIFEST,'mask_manifest_sha256':MANIFEST_SHA,'protocol_path':PROTOCOL,'protocol_sha256':PROTOCOL_SHA,
            'm0_reference':protocol['m0_reference'],'strict_reference_run':reference,'guidance_views':[0,1],
            'expected_counts':EXPECTED_COUNTS,'observation_encodings':0,'noise_draws':0,'holdout_consumed':False}


def scientific_diagnostics(record):
    return {key:value for key,value in record.items() if key not in ('method','denoising_seconds')}


def exact_arrays(first,second,keys=None):
    import numpy as np
    with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
        if keys is None and set(a.files)!=set(b.files):raise RuntimeError('Different native array key sets')
        selected=list(a.files) if keys is None else list(keys)
        if any(k not in a.files or k not in b.files for k in selected):raise RuntimeError('Missing native comparison array')
        checks={k:bool(a[k].shape==b[k].shape and a[k].dtype==b[k].dtype and np.array_equal(a[k],b[k])) for k in selected}
    if not all(checks.values()):raise RuntimeError('Native exact-array comparison failed: '+str(checks))
    return checks


def compare_control(folder,reference,zero=False):
    arrays=exact_arrays(folder/'arrays.npz',reference/'arrays.npz',None if zero else M0_ARRAY_KEYS)
    current=json.loads((folder/'guidance_diagnostics.json').read_text())
    prior=json.loads((reference/'guidance_diagnostics.json').read_text())
    result={'native_arrays':arrays,'scientific_diagnostics_equal':scientific_diagnostics(current)==scientific_diagnostics(prior)}
    if zero:
        result['native_first_gradients']=exact_arrays(folder/'gradient_evidence.npz',reference/'gradient_evidence.npz')
        branches=[b for r in current['guidance_records'] for b in r['branches']]
        result['branch_corrections']=len(branches)
        result['active_corrections']=sum(b['status']=='applied' and b['realized_delta_rms']>0 for b in branches)
        result['active_control_exercised']=len(branches)==6 and result['active_corrections']==6
    result['passed']=result['scientific_diagnostics_equal'] and (not zero or result['active_control_exercised'])
    if not result['passed']:raise RuntimeError('Scientific diagnostics or active-control scope failed: '+str(result))
    return result


def check_sampling_counters(diagnostics,sampling_method):
    guided=sampling_method!='M0'
    expected=[56,56] if guided else [50,50]
    if diagnostics['denoiser_evaluations']!=expected or diagnostics['solver_advances']!=[50,50]:
        raise RuntimeError('Unexpected native50-step sampler counters')
    trace=[[{'before':i,'after':i+1} for i in range(50)]]*2
    if diagnostics['scheduler_step_trace']!=trace:raise RuntimeError('Solver failed exact native-step trace')
    records=diagnostics['guidance_records']
    if [r['step'] for r in records]!=([30,40,45] if guided else []):raise RuntimeError('Unexpected guidance steps')
    if any(len(r['branches'])!=2 for r in records):raise RuntimeError('Missing branch correction record')
    if diagnostics['guidance_decoder_evaluations']!=(36 if guided else 0):
        raise RuntimeError('Both selected cameras must be decoded for guidance')
    return {'denoiser_forwards':sum(expected),'solver_advances':100,
            'decoder_vjps':6 if guided else 0,'denoiser_vjps':6 if guided else 0,
            'guidance_per_view_decodes':36 if guided else 0}


def per_view_metrics(generated_a,generated_b,initial,masks,factual_reference):
    """FP64 bookkeeping on stored clamped arrays; equal mean of camera means."""
    import numpy as np
    rows=[]
    for view in (0,1):
        mask=masks[view].astype(bool);frames=[]
        for t in range(5):
            a=generated_a[view,t].astype(np.float64);b=generated_b[view,t].astype(np.float64)
            target=initial[view].astype(np.float64);factual=factual_reference[view,t].astype(np.float64)
            anchor_a=float(np.abs(a-target)[:,mask].mean());anchor_b=float(np.abs(b-target)[:,mask].mean())
            frames.append({'slot':t,'anchor_a':anchor_a,'anchor_b':anchor_b,'drift':(anchor_a+anchor_b)/2,
                           'pair_gap':float(np.abs(a-b)[:,mask].mean()),
                           'replay_factual_masked_l1':float(np.abs(a-factual)[:,mask].mean())})
        keys=[key for key in frames[0] if key!='slot']
        rows.append({'view_index':view,'mask_pixels':int(mask.sum()),'mask_coverage':float(mask.mean()),
                     'frames':frames,'future_mean':{key:sum(f[key] for f in frames[1:])/4 for key in keys},
                     'final_future':{key:frames[4][key] for key in keys}})
    keys=list(rows[0]['future_mean'])
    return {'arithmetic':'float64 differences from stored native clamped float32 arrays',
            'future_slots':[1,2,3,4],'camera_reduction':'equal mean of per-camera normalized means',
            'per_view':rows,'equal_view_mean':{horizon:{key:sum(r[horizon][key] for r in rows)/2 for key in keys}
                                               for horizon in ('future_mean','final_future')},
            'factual_usage':'Recorded replay reference only; no held-pose counterfactual ground truth.'}


def execute_pair(agent,inputs,case,seed,label,base_settings,masks,mask_metadata,folder,provenance):
    import numpy as np
    import torch
    import mediapy
    from causal_guidance.sampling.guided import sample_guided_pair
    from causal_guidance.backbone.ctrl_world_adapter import decode_views
    folder.mkdir(parents=True,exist_ok=False)
    sampling_method,pair_weight=METHOD_SETTINGS[label]
    settings={**copy.deepcopy(base_settings),'pair_weight':pair_weight}
    record={'status':'running','run_id':folder.name,'case_id':case['case_id'],'scene_id':case['scene_id'],
            'seed':seed,'method':label,'sampling_method':sampling_method,'settings':settings,'split':'dev',
            'guidance_views':[0,1],'historical_selected_view':case['selected_view'],'matched_inputs':inputs['matched'],
            'mask_manifest_sha256':MANIFEST_SHA,'user_masks':mask_metadata,'arrays_file':'arrays.npz',
            'future_slots':[1,2,3,4],'technical_control':label in ('M0_control','M2_zero_control'),
            'started_utc':utc(),'decoder_policy':'sequence_safe',**provenance}
    atomic_json(folder/'pair.json',record)
    try:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic()
        result=sample_guided_pair(agent,inputs['controls']['replay'],inputs['controls']['hold'],
            inputs['condition'],inputs['history'],inputs['noise'],torch.from_numpy(inputs['initial']).to(agent.device),
            {view:torch.from_numpy(masks[view]).to(agent.device) for view in (0,1)},method=sampling_method,**settings)
        torch.cuda.synchronize();sample_seconds=time.monotonic()-begin
        diagnostics=result['diagnostics'];atomic_json(folder/'guidance_diagnostics.json',diagnostics)
        record['counters']=check_sampling_counters(diagnostics,sampling_method)
        raw={b:decode_views(agent.model.pipeline.vae,result['latents_'+b],'sequence_safe',5).float().cpu().numpy() for b in ('a','b')}
        generated={b:np.clip(raw[b]/2+.5,0,1) for b in ('a','b')}
        native={'initial':inputs['initial'],'mask0':masks[0],'mask1':masks[1],
                'factual_reference':inputs['arrays']['factual_reference']}
        for b in ('a','b'):
            if raw[b].shape!=(3,5,3,192,320) or not np.isfinite(raw[b]).all():raise RuntimeError('Invalid native decoded output')
            native.update({f'latents_{b}':result[f'latents_{b}'].detach().float().cpu().numpy(),
                           f'raw_vae_{b}':raw[b],f'generated_{b}':generated[b]})
        np.savez_compressed(folder/'arrays.npz',**native)
        evidence={}
        for branch,item in result['gradient_evidence'].items():
            for key,value in item.items():
                evidence[f'branch{branch}_{key}']=value.detach().float().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)
        if sampling_method=='M0':
            if evidence:raise RuntimeError('Unguided control unexpectedly has gradients')
        else:
            expected={f'branch{b}_{key}' for b in (0,1) for key in ('step','latent_gradient','clean_gradient')}
            if set(evidence)!=expected:raise RuntimeError('Missing native first-step gradient evidence')
            np.savez_compressed(folder/'gradient_evidence.npz',**evidence)
        for b in ('a','b'):
            requested=inputs['controls']['replay' if b=='a' else 'hold']
            effective=agent.normalize_bound(requested,agent.state_p01,agent.state_p99)
            if not np.array_equal(np.asarray(diagnostics['effective_poses_'+b]),effective):raise RuntimeError('Effective controls changed')
            for view in range(3):
                path=folder/f'{b}_view{view}.mp4'
                mediapy.write_video(path,(generated[b][view].transpose(0,2,3,1)*255).astype(np.uint8),fps=5,ffmpeg_args=['-threads','1'])
                if mediapy.read_video(path).shape!=(5,192,320,3):raise RuntimeError('Invalid display video')
        for key,cached in (('condition','condition_latents'),('history','history_latents'),('noise','raw_noise')):
            if not np.array_equal(inputs[key].detach().float().cpu().numpy(),inputs['arrays'][cached]):
                raise RuntimeError('Immutable cached model tensor changed')
        metrics=per_view_metrics(generated['a'],generated['b'],inputs['initial'],masks,inputs['arrays']['factual_reference'])
        atomic_json(folder/'metrics.json',metrics)
        torch.cuda.synchronize()
        record.update(status='completed',arrays_sha256=sha(folder/'arrays.npz'),metrics=metrics,
            timing={'sampling_seconds':sample_seconds,'pair_seconds':time.monotonic()-begin,
                    'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                    'process_peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
            artifacts=[{'path':p.name,'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(folder.iterdir()) if p.name!='pair.json'])
    except BaseException as error:
        record.update(status='failed',reason=repr(error));raise
    finally:
        record['finished_utc']=utc();atomic_json(folder/'pair.json',record)
    print(json.dumps({key:record[key] for key in ('run_id','status','timing','counters')}),flush=True)
    return record


def main(argv=None):
    started=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--plan',action='store_true')
    args=parser.parse_args(argv)
    import yaml
    config_path=Path(args.config);config_path=config_path if config_path.is_absolute() else ROOT/config_path
    config=yaml.safe_load(config_path.read_text())
    if not args.plan:
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('This study requires a bounded Slurm allocation')
        verify_launch_snapshot(config_path);configure_launch_environment(config)
    specification=plan(config)
    if args.plan:print(json.dumps(specification,indent=2));return
    code_hash=source_digest(ROOT)
    identifier=digest_json({'config':config,'source':code_hash,'cohort':specification['cohort_sha256'],'masks':MANIFEST_SHA})[:20]
    output=Path(os.environ['PROJECT_STORAGE'])/'results/milestone2'/('user_background_20261130_'+identifier)
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((ROOT/MANIFEST).read_text())
    paths=sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'scripts').rglob('*.py'))
    paths += [config_path,ROOT/MANIFEST,ROOT/HISTORICAL_CONFIG,ROOT/PROTOCOL,ROOT/'slurm/user_background.sbatch',
              ROOT/'scripts/env_paths.sh',ROOT/'scripts/activate_env.sh',ROOT/'docs/environment/requirements.lock.txt',
              ROOT/'annotations/validated_review/cohort.json',ROOT/specification['cache_manifest'],
              ROOT/manifest['raw_return_path'],ROOT/manifest['authorization_path'],ROOT/manifest['catalog_path'],
              ROOT/specification['strict_reference_run']['path'],
              ROOT/'results/milestone2/pilot_a7a01624017344a5e44d/run.json']
    for row in manifest['tasks']:
        paths += [ROOT/row[key] for key in ('mask_path','mask_png_path','target_image_path')]
    for filename in specification['m0_reference']['files']:
        paths.append(ROOT/specification['m0_reference']['directory']/filename)
    for unit in specification['units']:
        unitpath=ROOT/'results/milestone2/pilot_a7a01624017344a5e44d/inputs'/f"{unit['case_id']}_seed{unit['seed']}"
        paths += [unitpath/'inputs.npz',unitpath/'provenance.json']
        cached_provenance=json.loads((unitpath/'provenance.json').read_text())
        paths.append(ROOT/cached_provenance['case']['mask_path'])
    sources={str(path.relative_to(ROOT)):sha(path) for path in sorted(set(paths))}
    record={'status':'running','run_id':output.name,'config':config,'specification':specification,
        'source_digest':code_hash,'source_manifest':sources,'launch_source_digest':os.environ['DIAGNOSTIC_EXPECTED_SOURCE_DIGEST'],
        'launch_config_sha256':os.environ['DIAGNOSTIC_EXPECTED_CONFIG_SHA256'],'started_utc':utc(),
        'slurm_job_id':os.environ['SLURM_JOB_ID'],'host':socket.gethostname(),'precision':'bfloat16',
        'evidence_type':'revised_user_background_two_camera_guidance','pairs':[],'checks':{},
        'holdout_consumed':False,'observation_encodings':0,'noise_draws':0,'startup_timing':{},
        'current_stage':'source_snapshot','counts':{k:0 for k in EXPECTED_COUNTS}}
    atomic_json(output/'run.json',record);atomic_json(output/'source_manifest.json',sources)
    def checkpoint(stage=None):
        if stage:record['current_stage']=stage
        record['elapsed_seconds']=time.monotonic()-started;atomic_json(output/'run.json',record)
        if stage:print(json.dumps({'stage':stage,'elapsed_seconds':record['elapsed_seconds']}),flush=True)
    def startup(stage):
        record['startup_timing'][stage]={'elapsed_seconds':time.monotonic()-started,'utc':utc()};checkpoint(stage)
    def budget():
        if time.monotonic()-started>config['soft_budget_seconds']-config['cleanup_reserve_seconds']:
            raise TimeoutError('Soft deadline reached; completed artifacts preserved')
    def interrupted(signum,frame):
        record.update(received_signal=signum,signal_received_utc=utc(),signal_stage=record['current_stage'])
        atomic_json(output/'signal.json',{key:record[key] for key in ('received_signal','signal_received_utc','signal_stage')})
        raise InterruptedError('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    agent=None;before=None
    try:
        with tarfile.open(output/'source_snapshot.tar.gz','w:gz') as archive:
            archived=set()
            for top in ('src','scripts','configs','protocols'):
                for path in sorted((ROOT/top).rglob('*')):
                    if path.is_file() and '__pycache__' not in path.parts and path!=ROOT/'configs/local.yaml':
                        name=str(path.relative_to(ROOT));archive.add(path,arcname=name);archived.add(name)
            for name in sources:
                if name not in archived:archive.add(ROOT/name,arcname=name)
        startup('runtime_import_started')
        import numpy as np
        import torch
        import mediapy
        import imageio_ffmpeg
        from causal_guidance.backbone.ctrl_world_adapter import load_native_agent,frozen_state_digest
        from run_strict_pilot import prepare_cached_inputs
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        if not torch.cuda.is_available():raise RuntimeError('No allocated CUDA device')
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        record['torch']=torch.__version__;record['gpu']=torch.cuda.get_device_name()
        record['numerical_backend']={'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only':torch.is_deterministic_algorithms_warn_only_enabled(),
            'cudnn_deterministic':torch.backends.cudnn.deterministic,'cudnn_benchmark':torch.backends.cudnn.benchmark,
            'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision':torch.get_float32_matmul_precision(),'cuda_runtime':torch.version.cuda,
            'cudnn_version':torch.backends.cudnn.version(),'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
        budget();startup('model_load_started');assets=Path(os.environ['PROJECT_STORAGE'])/'assets'
        agent,_=load_native_agent({'upstream_path':str(ROOT/'third_party/Ctrl-World'),
            'svd_model_path':str(assets/'stabilityai--stable-video-diffusion-img2vid'),
            'clip_model_path':str(assets/'openai--clip-vit-base-patch32'),
            'checkpoint_path':str(assets/'yjguo--Ctrl-World/checkpoint-10000.pt'),'steps':50})
        startup('model_constructed');record['model_loading_seconds']=record['startup_timing']['model_constructed']['elapsed_seconds']-record['startup_timing']['model_load_started']['elapsed_seconds']
        before=frozen_state_digest(agent.model);record['frozen_state_sha256']=before
        if before!=specification['reference_frozen_state_sha256']:raise RuntimeError('Frozen model differs from historical baseline')
        record['scheduler_config']=dict(agent.model.pipeline.scheduler.config)
        record['environment_lock_sha256']=sha(ROOT/'docs/environment/requirements.lock.txt')
        budget();startup('frozen_model_verified')
        active_unit=None;inputs=None
        for entry in specification['schedule']:
            require_execution_gate(entry,record['checks']);budget()
            if active_unit!=entry['unit_index']:
                unit=specification['units'][entry['unit_index']]
                inputs,case=prepare_cached_inputs(agent,unit,output/'inputs'/f"{unit['case_id']}_seed{unit['seed']}")
                active_unit=entry['unit_index']
                metadata=specification['user_masks'][case['case_id']]
                masks={view:read_native_mask(metadata[str(view)]) for view in (0,1)}
                checkpoint('cached_inputs_restored_'+case['case_id']+'_seed'+str(unit['seed']))
            folder=output/entry['pair_id'];record['pairs'].append(entry['pair_id']);checkpoint('sampling_'+entry['pair_id'])
            pair=execute_pair(agent,inputs,case,entry['seed'],entry['method'],config['guidance'],masks,metadata,folder,
                              {'source_digest':code_hash,'experiment_id':output.name,'slurm_job_id':os.environ['SLURM_JOB_ID'],'stage':'pilot'})
            for key,value in pair['counters'].items():record['counts'][key]+=value
            checkpoint('completed_'+entry['pair_id'])
            if entry['method']=='M0_control':
                record['checks']['m0_bridge']=compare_control(folder,ROOT/specification['m0_reference']['directory'])
                checkpoint('m0_bridge_passed')
            elif entry['method']=='M2_zero_control':
                anchor=output/f"{entry['case_id']}_seed{entry['seed']}_B_anchor"
                record['checks']['active_zero_pair']=compare_control(folder,anchor,zero=True)
                checkpoint('active_zero_pair_passed')
            torch.cuda.empty_cache()
        if record['counts']!=EXPECTED_COUNTS or len(record['pairs'])!=20:raise RuntimeError('Incomplete planned study counters')
        record['status']='completed'
    except BaseException as error:
        record.update(status='interrupted' if isinstance(error,InterruptedError) else 'budget_exhausted' if isinstance(error,TimeoutError) else 'failed',reason=repr(error),traceback=traceback.format_exc());raise
    finally:
        if agent is not None and before is not None:
            try:
                from causal_guidance.backbone.ctrl_world_adapter import frozen_state_digest
                record['current_stage']='final_frozen_state_check'
                after=frozen_state_digest(agent.model);record['frozen_state_after_sha256']=after;record['frozen_state_unchanged']=before==after
                if before!=after:record.update(status='failed',reason='Frozen weights changed')
            except BaseException as error:record.update(status='failed',frozen_state_check_error=repr(error))
        record['sources_unchanged']=source_digest(ROOT)==record['launch_source_digest'] and all((ROOT/name).is_file() and sha(ROOT/name)==digest for name,digest in sources.items())
        if not record['sources_unchanged']:record.update(status='failed',reason='Executed sources or pinned inputs changed')
        record['finished_utc']=utc();checkpoint();print(json.dumps({'status':record['status'],'output':str(output)}),flush=True)
    if record['status']!='completed':raise RuntimeError('Study failed final integrity checks')


if __name__=='__main__':main()
