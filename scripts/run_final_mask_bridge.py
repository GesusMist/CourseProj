#!/usr/bin/env python3
"""Bounded same-camera user-mask bridge for the original six development units.

Only the prespecified historical camera receives its exact user mask in guidance.
Both user masks remain saved/scored. Numerical sampler and prior outputs stay fixed.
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
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from causal_guidance.utils.provenance import atomic_json,digest_json,source_digest
from diagnose_guidance import sha,utc,verify_launch_snapshot,configure_launch_environment
import run_user_background_study as previous
from run_user_background_study import read_native_mask,per_view_metrics,compare_control,require_execution_gate

POLICY='final_mask_bridge_20261206'
CASES=['official_899_start8', 'official_1799_start23', 'official_18599_start14']
METHODS=['B_anchor', 'M2_full']
SELECTED_VIEWS={'official_899_start8': 1, 'official_1799_start23': 0, 'official_18599_start14': 0}
METHOD_SETTINGS={'M0_control':('M0',1.),'B_anchor':('B_anchor',1.),'M2_zero_control':('M2',0.),'M2_full':('M2',1.)}
MANIFEST=previous.MANIFEST
MANIFEST_SHA=previous.MANIFEST_SHA
HISTORICAL_CONFIG=previous.HISTORICAL_CONFIG
HISTORICAL_USER_CONFIG='configs/milestone2/user_background_20261130.yaml'
HISTORICAL_USER_CONFIG_SHA='4b5beb85ea69f3fe9e4d2834481c3b0ec370db234c58800999a83563ec5e2629'
PROTOCOL='docs/environment/final_mask_bridge_20261206/protocol.json'
PROTOCOL_SHA='f6f54a81915b394b772e881c0cc55ede926955ef246d55c2492847345da92d1e'
EXPECTED_COUNTS={'denoiser_forwards': 1556, 'solver_advances': 1400, 'decoder_vjps': 78, 'denoiser_vjps': 78, 'guidance_per_view_decodes': 234}

def validate_configuration(config):
    expected={'active_phase':2,'split':'dev','budget_policy':POLICY,'case_ids':CASES,'seeds':[0,1],
      'methods':METHODS,'mask_manifest':MANIFEST,'mask_manifest_sha256':MANIFEST_SHA,
      'historical_user_config':HISTORICAL_USER_CONFIG,'protocol_path':PROTOCOL,'protocol_sha256':PROTOCOL_SHA,
      'guidance_views_by_case':{key:[value] for key,value in SELECTED_VIEWS.items()},'evaluation_views':[0,1],
      'numerical_mode':'strict_deterministic','cublas_workspace_config':':4096:8','network_precision':'native_bfloat16',
      'phase2_gpu_hours_cap':15.5,'host_memory':'24G','gpu_type':'a100','gpu_walltime_hours':.5,
      'soft_budget_seconds':1500,'cleanup_reserve_seconds':90,
      'submission_preflight_path':'docs/environment/final_mask_bridge_20261206/submission_preflight.json',
      'guidance':{'guidance_steps':[30,40,45],'step_size':.001,'trust_ratio':.001,'anchor_weight':1.,'gradient_mode':'exact_current_step'}}
    if set(config)!=set(expected):raise ValueError('Unexpected same-camera configuration fields')
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError('Changed prespecified same-camera setting: '+key)
    integers=config['seeds']+config['evaluation_views']+config['guidance']['guidance_steps']
    integers += [view for values in config['guidance_views_by_case'].values() for view in values]
    if any(type(value) is not int for value in integers):raise ValueError('Seed/view/step identities must be integers')
    return config


def guidance_views_for_case(case):
    case_id=case['case_id'];view=case['selected_view']
    if case_id not in SELECTED_VIEWS or type(view) is not int or view!=SELECTED_VIEWS[case_id]:
        raise ValueError('Historical selected camera changed')
    return [view]


def guidance_masks_for_case(case,masks):
    views=guidance_views_for_case(case)
    if set(masks)!={0,1}:raise ValueError('Preserve both user masks for output/evaluation')
    return {view:masks[view] for view in views}


def execution_schedule(units):
    expected=[(case,seed) for case in CASES for seed in (0,1)]
    if [(u['case_id'],u['seed']) for u in units]!=expected:
        raise ValueError('Expected exactly six ordered historical cached units')
    schedule=[]
    for index,unit in enumerate(units):
        labels=['M0_control','B_anchor','M2_zero_control','M2_full'] if index==0 else METHODS
        for method in labels:
            schedule.append({'unit_index':index,'case_id':unit['case_id'],'seed':unit['seed'],'method':method,
                'pair_id':f"{unit['case_id']}_seed{unit['seed']}_{method}",
                'technical_control':method in ('M0_control','M2_zero_control')})
    return schedule


def check_sampling_counters(diagnostics,sampling_method):
    # Reuse full native-step/branch checks; account for exactly one decoded view.
    expected=18 if sampling_method!='M0' else 0
    if diagnostics['guidance_decoder_evaluations']!=expected:
        raise RuntimeError('Guidance must decode exactly the original single camera')
    two_camera=copy.deepcopy(diagnostics);two_camera['guidance_decoder_evaluations']*=2
    counters=previous.check_sampling_counters(two_camera,sampling_method)
    counters['guidance_per_view_decodes']=expected
    return counters


def plan(config):
    import yaml
    validate_configuration(config)
    if sha(ROOT/PROTOCOL)!=PROTOCOL_SHA:raise ValueError('Frozen bridge protocol changed')
    if sha(ROOT/HISTORICAL_USER_CONFIG)!=HISTORICAL_USER_CONFIG_SHA:
        raise ValueError('Historical user-mask configuration changed')
    protocol=json.loads((ROOT/PROTOCOL).read_text())
    base=previous.plan(yaml.safe_load((ROOT/HISTORICAL_USER_CONFIG).read_text()))
    for unit in base['units']:guidance_views_for_case(unit)
    if protocol['expected_counts']!=EXPECTED_COUNTS or protocol['guidance_views_by_case']!=config['guidance_views_by_case']:
        raise ValueError('Protocol differs from same-camera design')
    references={}
    for role,item in protocol['reference_runs'].items():
        path=ROOT/item['path']
        if sha(path)!=item['sha256']:raise ValueError('Comparison run changed: '+role)
        run=json.loads(path.read_text())
        if (run['status']!='completed' or run['sources_unchanged'] is not True or run['frozen_state_unchanged'] is not True
            or run['holdout_consumed'] is not False or run['frozen_state_sha256']!=base['reference_frozen_state_sha256']):
            raise ValueError('Comparison reference is not an intact development result')
        if run['numerical_backend']!=protocol['reference_numerical_backend'] or run['torch']!=protocol['reference_torch'] or run['gpu']!=protocol['reference_gpu']:
            raise ValueError('Comparison reference numerical environment differs')
        references[role]=item
    indexed={(u['case_id'],u['seed']):u for u in base['units']};seen=set()
    for item in protocol['comparison_artifacts']:
        key=(item['reference_role'],item['case_id'],item['seed'],item['method'])
        if key in seen:raise ValueError('Duplicate comparison unit')
        seen.add(key);directory=ROOT/item['directory']
        for filename,digest in item['files'].items():
            if sha(directory/filename)!=digest:raise ValueError('Pinned comparison artifact changed: '+str(directory/filename))
        pair=json.loads((directory/'pair.json').read_text());unit=indexed[(item['case_id'],item['seed'])]
        if (pair['status'],pair['case_id'],pair['seed'],pair['method'])!=('completed',item['case_id'],item['seed'],item['recorded_method']):
            raise ValueError('Comparison pair identity changed')
        if pair['matched_inputs']!=unit['matched_inputs']:raise ValueError('Comparison cached tensors differ')
        views=pair.get('guidance_views',[pair.get('selected_view')])
        wanted=[SELECTED_VIEWS[item['case_id']]] if item['reference_role']=='old_mask_single_view' else [0,1]
        if views!=wanted:raise ValueError('Comparison guidance camera identity changed')
        expected_settings={**config['guidance'],'pair_weight':0. if item['method']=='B_anchor' else 1.}
        actual_settings={**pair['settings']}
        # B_anchor records requested weight1; sampler explicitly forces it to zero.
        if item['method']=='B_anchor':actual_settings['pair_weight']=0.
        if actual_settings!=expected_settings:raise ValueError('Comparison guidance settings differ')
        diagnostics=json.loads((directory/'guidance_diagnostics.json').read_text())
        if diagnostics['pair_weight']!=expected_settings['pair_weight']:raise ValueError('Comparison effective pair weight differs')
    expected_keys={(role,case,seed,method) for role in references for case in CASES for seed in (0,1) for method in METHODS}
    if seen!=expected_keys:raise ValueError('Missing prespecified comparison pair')
    return {**base,'budget_policy':POLICY,'control_role':'same_camera_user_mask_bridge','methods':METHODS,
      'pairs':14,'main_pairs':12,'control_pairs':2,'schedule':execution_schedule(base['units']),
      'guidance_views_by_case':config['guidance_views_by_case'],'guidance_views':'historical_selected_view_per_case','evaluation_views':[0,1],
      'protocol_path':PROTOCOL,'protocol_sha256':PROTOCOL_SHA,'expected_counts':EXPECTED_COUNTS,
      'comparison_runs':references,'comparison_artifacts':protocol['comparison_artifacts'],
      'reference_numerical_backend':protocol['reference_numerical_backend'],'reference_torch':protocol['reference_torch'],
      'reference_gpu':protocol['reference_gpu'],'observation_encodings':0,'noise_draws':0,'holdout_consumed':False}


def execute_pair(agent,inputs,case,seed,label,base_settings,masks,mask_metadata,folder,provenance):
    import numpy as np
    import torch
    import mediapy
    from causal_guidance.sampling.guided import sample_guided_pair
    from causal_guidance.backbone.ctrl_world_adapter import decode_views
    folder.mkdir(parents=True,exist_ok=False)
    views=guidance_views_for_case(case)
    selected_masks=guidance_masks_for_case(case,masks)
    sampling_method,pair_weight=METHOD_SETTINGS[label]
    settings={**copy.deepcopy(base_settings),'pair_weight':pair_weight}
    record={'status':'running','run_id':folder.name,'case_id':case['case_id'],'scene_id':case['scene_id'],
            'seed':seed,'method':label,'sampling_method':sampling_method,'settings':settings,'split':'dev',
            'guidance_views':views,'evaluation_views':[0,1],'historical_selected_view':case['selected_view'],'matched_inputs':inputs['matched'],
            'mask_manifest_sha256':MANIFEST_SHA,'user_masks':mask_metadata,'arrays_file':'arrays.npz',
            'future_slots':[1,2,3,4],'technical_control':label in ('M0_control','M2_zero_control'),
            'started_utc':utc(),'decoder_policy':'sequence_safe',**provenance}
    atomic_json(folder/'pair.json',record)
    try:
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic()
        result=sample_guided_pair(agent,inputs['controls']['replay'],inputs['controls']['hold'],
            inputs['condition'],inputs['history'],inputs['noise'],torch.from_numpy(inputs['initial']).to(agent.device),
            {view:torch.from_numpy(mask).to(agent.device) for view,mask in selected_masks.items()},method=sampling_method,**settings)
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
    output=Path(os.environ['PROJECT_STORAGE'])/'results/milestone2'/(POLICY+'_'+identifier)
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads((ROOT/MANIFEST).read_text())
    paths=sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'scripts').rglob('*.py'))
    paths += [config_path,ROOT/MANIFEST,ROOT/HISTORICAL_CONFIG,ROOT/HISTORICAL_USER_CONFIG,ROOT/PROTOCOL,ROOT/previous.PROTOCOL,ROOT/'slurm/final_mask_bridge.sbatch',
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
    paths += [ROOT/item['path'] for item in specification['comparison_runs'].values()]
    for item in specification['comparison_artifacts']:
        paths += [ROOT/item['directory']/filename for filename in ('pair.json','guidance_diagnostics.json')]
    sources={str(path.relative_to(ROOT)):sha(path) for path in sorted(set(paths))}
    record={'status':'running','run_id':output.name,'config':config,'specification':specification,
        'source_digest':code_hash,'source_manifest':sources,'launch_source_digest':os.environ['DIAGNOSTIC_EXPECTED_SOURCE_DIGEST'],
        'launch_config_sha256':os.environ['DIAGNOSTIC_EXPECTED_CONFIG_SHA256'],'started_utc':utc(),
        'slurm_job_id':os.environ['SLURM_JOB_ID'],'host':socket.gethostname(),'precision':'bfloat16',
        'evidence_type':'same_camera_user_mask_bridge','pairs':[],'checks':{},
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
        if record['numerical_backend']!=specification['reference_numerical_backend'] or record['torch']!=specification['reference_torch'] or record['gpu']!=specification['reference_gpu']:
            raise RuntimeError('Runtime numerical environment differs from pinned comparison references')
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
        if record['counts']!=EXPECTED_COUNTS or len(record['pairs'])!=14:raise RuntimeError('Incomplete planned study counters')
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
