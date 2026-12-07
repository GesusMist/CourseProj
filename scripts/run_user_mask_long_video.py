#!/usr/bin/env python3
"""Two bounded six-chunk replay/hold continuations using exact user camera masks.

No historical sampler, cache, mask or output is modified. Each method/branch keeps
its own generated endpoint history. All methods share each case's per-chunk noise.
"""
from __future__ import annotations
import argparse,copy,json,os,random,shutil,signal,socket,sys,tarfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from causal_guidance.utils.provenance import atomic_json,digest_json,source_digest
from diagnose_guidance import sha,utc,verify_launch_snapshot,configure_launch_environment
from run_user_background_study import read_native_mask,check_sampling_counters,scientific_diagnostics

POLICY='user_mask_long_video_20261130'
CASES=['official_18599_start14','official_199_start6']
STARTS=dict(zip(CASES,[14,6]))
METHODS=['M0','B_anchor','M2_full','M2_quarter']
METHOD_SETTINGS={'M0':('M0',0.),'B_anchor':('B_anchor',0.),'M2_full':('M2',1.),'M2_quarter':('M2',.25)}
PROTOCOL='docs/environment/user_mask_long_video_20261130/protocol.json'
INPUT_PLAN='docs/environment/user_mask_long_video_20261130/input_plan.json'
MASK_MANIFEST='annotations/user_background_20261130/manifest.json'
MASK_SHA='fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
NATIVE_KEYS=['latents_a','latents_b','raw_vae_a','raw_vae_b','generated_a','generated_b']
EXPECTED_COUNTS={'denoiser_forwards':5456,'solver_advances':5000,'decoder_vjps':228,'denoiser_vjps':228,'guidance_per_view_decodes':1368}


def validate_configuration(config):
    expected={'active_phase':2,'split':'dev','budget_policy':POLICY,'case_ids':CASES,'seed':0,'chunks':6,
        'methods':METHODS,'guidance_views':[0,1],'numerical_mode':'strict_deterministic',
        'cublas_workspace_config':':4096:8','network_precision':'native_bfloat16',
        'phase2_gpu_hours_cap':15.,'host_memory':'24G','gpu_type':'a100','gpu_walltime_hours':1.,
        'soft_budget_seconds':3400,'cleanup_reserve_seconds':120,'zero_pair_control_chunk':2,
        'noise_seed_base':2026113000,'mask_manifest':MASK_MANIFEST,'mask_manifest_sha256':MASK_SHA,
        'protocol_path':PROTOCOL,'submission_preflight_path':'docs/environment/user_mask_long_video_20261130/submission_preflight.json',
        'guidance':{'guidance_steps':[30,40,45],'step_size':.001,'trust_ratio':.001,'anchor_weight':1.,'gradient_mode':'exact_current_step'}}
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError('Unexpected bounded long-video setting: '+key)
    for value in [config['seed'],config['chunks'],config['zero_pair_control_chunk'],config['noise_seed_base'],*config['guidance_views'],*config['guidance']['guidance_steps']]:
        if type(value) is not int:raise ValueError('Indices and seeds must be integers')
    digest=config.get('protocol_sha256','')
    if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):raise ValueError('Protocol requires a SHA256 pin')


def project_path(value):
    path=Path(value)
    if not path.is_absolute():
        if '..' in path.parts:raise ValueError('Project path cannot traverse parents')
        return ROOT/path
    try:path.relative_to(ROOT);return path
    except ValueError:
        try:return ROOT/'results'/path.resolve().relative_to((ROOT/'results').resolve())
        except ValueError:raise ValueError('Input must belong to this project: '+str(path))


def load_cached_case(specification):
    """Verify old cache under its own source contract; never reinterpret its mask."""
    import numpy as np
    from validate_pilot_artifacts import verify_inputs
    cache=specification['cached_inputs'];reference=project_path(cache['reference']);folder=project_path(cache['inputs'])
    case_id=specification['case_id']
    if folder!=reference/'inputs'/f'{case_id}_seed0':raise ValueError('Cache directory identity differs')
    for p,h in [(reference/'run.json',cache['reference_run_sha256']),(folder/'inputs.npz',cache['inputs_sha256']),(folder/'provenance.json',cache['provenance_sha256'])]:
        if sha(p)!=h:raise ValueError('Pinned cache source changed: '+str(p))
    run=json.loads((reference/'run.json').read_text());provenance=json.loads((folder/'provenance.json').read_text());case=provenance['case']
    if run.get('status')!='completed' or run.get('frozen_state_unchanged') is not True or run['frozen_state_sha256']!=specification['reference_frozen_state_sha256']:
        raise ValueError('Cached source is not a completed matching frozen-model result')
    if case['case_id']!=case_id or case['start_idx']!=STARTS[case_id]:raise ValueError('Cached case/frame mismatch')
    oldmask=project_path(case['mask_path'])
    if sha(oldmask)!=case['mask_sha256']:raise ValueError('Historical mask changed')
    arrays,matched=verify_inputs(reference.resolve(),case,0,np.load(oldmask,allow_pickle=False)>0)
    return arrays,provenance,matched


def plan(config):
    import numpy as np
    from causal_guidance.sampling.long_rollout import make_pose_sequences,timeline
    validate_configuration(config)
    if sha(ROOT/PROTOCOL)!=config['protocol_sha256']:raise ValueError('Protocol changed')
    protocol=json.loads((ROOT/PROTOCOL).read_text())
    for key in ('active_phase','split','case_ids','seed','chunks','methods','guidance_views','guidance','noise_seed_base','zero_pair_control_chunk','mask_manifest','mask_manifest_sha256'):
        if protocol.get(key)!=config[key]:raise ValueError('Protocol/config disagree: '+key)
    if protocol.get('pair_weights')!={m:METHOD_SETTINGS[m][1] for m in METHODS}:raise ValueError('Protocol method weights differ')
    if protocol.get('expected_counts')!={'main_pairs':48,'control_pairs':2,'pairs':50,**EXPECTED_COUNTS}:raise ValueError('Protocol operation counts differ')
    if protocol['input_plan_path']!=INPUT_PLAN or sha(ROOT/INPUT_PLAN)!=protocol['input_plan_sha256']:raise ValueError('Independent input plan changed')
    checked=json.loads((ROOT/INPUT_PLAN).read_text())
    if checked['status']!='passed' or set(checked['cases'])!=set(CASES):raise ValueError('Input plan must pass for both requested cases')
    if sha(ROOT/MASK_MANIFEST)!=MASK_SHA:raise ValueError('Canonical user masks changed')
    manifest=json.loads((ROOT/MASK_MANIFEST).read_text());indexed={(r['case_id'],r['view_index']):r for r in manifest['tasks']}
    cases={};frozen=set()
    for case_id in CASES:
        item=copy.deepcopy(checked['cases'][case_id]);item['case_id']=case_id
        arrays,provenance,matched=load_cached_case(item);frozen.add(item['reference_frozen_state_sha256'])
        annotation_path=project_path(item['annotation_path'])
        if sha(annotation_path)!=item['annotation_sha256']:raise ValueError('Recorded annotation changed')
        annotation=json.loads(annotation_path.read_text());states=np.asarray(annotation['states']);poses=make_pose_sequences(states,STARTS[case_id],6)
        if str(annotation['episode_id'])!=str(provenance['case']['episode_id']):raise ValueError('Annotation episode differs')
        for branch in ('replay','hold'):
            if not np.array_equal(poses[branch][:5],arrays[branch+'_requested_poses'][6:]):raise ValueError('First-chunk requested poses changed')
        masks={}
        for view in (0,1):
            row=indexed[(case_id,view)];read_native_mask(row)
            if row['mask_origin']!='direct' or row['source_task_id']!=row['task_id']:raise ValueError('Requested cases must use direct exact user drawings')
            masks[str(view)]=row
        if set(item['reference_videos'])!={'0','1','2'}:raise ValueError('All three source cameras must be pinned')
        for view,video in item['reference_videos'].items():
            if sha(project_path(video['path']))!=video['sha256']:raise ValueError('Source video changed')
        refs=item['first_chunk_references'];expected=METHODS if case_id==CASES[0] else ['M0']
        if set(refs)!=set(expected):raise ValueError('Unexpected first-chunk reference coverage')
        for method,reference in refs.items():
            policy='exact' if case_id==CASES[0] else 'diagnostic_only'
            if reference['bridge_policy']!=policy:raise ValueError('Historical numerical bridge policy changed')
            directory=project_path(reference['directory']);required={'pair.json','arrays.npz','guidance_diagnostics.json'}
            if method!='M0':required.add('gradient_evidence.npz')
            if not required.issubset(reference['files']):raise ValueError('Incomplete pinned reference files')
            for filename,h in reference['files'].items():
                if '/' in filename or sha(directory/filename)!=h:raise ValueError('First-chunk reference changed')
            pair=json.loads((directory/'pair.json').read_text())
            if pair['status']!='completed' or pair['case_id']!=case_id or pair['seed']!=0 or pair['method']!=method:raise ValueError('Historical pair identity differs')
        item.update(timeline=timeline(STARTS[case_id],6,len(states)),user_masks=masks,matched_inputs=matched,
            cached_case=provenance['case'],main_pairs=24,control_pairs=1)
        cases[case_id]=item
    if len(frozen)!=1:raise ValueError('Cases do not share one frozen model')
    return {'status':'planned','budget_policy':POLICY,'case_ids':CASES,'seed':0,'chunks':6,'methods':METHODS,
        'cases':cases,'main_pairs':48,'control_pairs':2,'pairs':50,'guidance_views':[0,1],
        'protocol_path':PROTOCOL,'protocol_sha256':config['protocol_sha256'],'input_plan_path':INPUT_PLAN,
        'input_plan_sha256':protocol['input_plan_sha256'],'mask_manifest':MASK_MANIFEST,'mask_manifest_sha256':MASK_SHA,
        'reference_frozen_state_sha256':next(iter(frozen)),'expected_counts':EXPECTED_COUNTS,
        'observation_encodings':0,'new_noise_draws':10,'holdout_consumed':False}


def compare_npz(first,second,keys=None,require=True):
    import numpy as np
    with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
        if keys is None:
            if set(a.files)!=set(b.files):raise ValueError('Different array key sets')
            keys=list(a.files)
        result={}
        for key in keys:
            if key not in a.files or key not in b.files:raise ValueError('Missing comparison array: '+key)
            equal=a[key].dtype==b[key].dtype and a[key].shape==b[key].shape and np.array_equal(a[key],b[key])
            result[key]=bool(equal)
    if require and not all(result.values()):raise RuntimeError('Exact native comparison failed: '+str(result))
    return result


def compare_first_chunk(folder,reference,method):
    ref=project_path(reference['directory']);required=reference['bridge_policy']=='exact'
    result={'bridge_policy':reference['bridge_policy'],'arrays':compare_npz(folder/'arrays.npz',ref/'arrays.npz',NATIVE_KEYS,required)}
    current=json.loads((folder/'diagnostics.json').read_text());prior=json.loads((ref/'guidance_diagnostics.json').read_text())
    result['scientific_diagnostics_equal']=scientific_diagnostics(current)==scientific_diagnostics(prior)
    if method!='M0':result['gradients']=compare_npz(folder/'gradient_evidence.npz',ref/'gradient_evidence.npz',require=required)
    result['exact_match']=all(result['arrays'].values()) and result['scientific_diagnostics_equal'] and all(result.get('gradients',{}).values())
    result['gate_passed']=result['exact_match'] if required else True
    if not result['gate_passed']:raise RuntimeError('Required first-chunk bridge failed')
    if not required:result['interpretation']='Historical default-backend comparison only; equality is measured, never assumed or required.'
    return result


def zero_control_checks(folder,anchor_folder,blocks,diagnostics,anchor_diagnostics):
    import numpy as np
    checks={name:compare_npz(folder/filename,anchor_folder/filename) for name,filename in
            [('inputs','inputs.npz'),('arrays','arrays.npz'),('gradients','gradient_evidence.npz')]}
    checks['scientific_diagnostics_equal']=scientific_diagnostics(diagnostics)==scientific_diagnostics(anchor_diagnostics)
    checks['conditions_differ']=not np.array_equal(blocks['a']['condition_latents'],blocks['b']['condition_latents'])
    checks['histories_differ']=not np.array_equal(blocks['a']['history_latents'],blocks['b']['history_latents'])
    records=diagnostics['guidance_records'];active=[sum(r['branches'][b]['status']=='applied' and r['branches'][b]['realized_delta_rms']>0 for r in records) for b in (0,1)]
    checks['active_corrections_by_branch']=active;checks['scheduled_corrections']=sum(len(r['branches']) for r in records)
    checks['active_control_exercised']=checks['scheduled_corrections']==6 and all(n>0 for n in active)
    checks['passed']=all(checks[k] for k in ('scientific_diagnostics_equal','conditions_differ','histories_differ','active_control_exercised'))
    if not checks['passed']:raise RuntimeError('Zero-control equivalence or active branch-history scope failed')
    return checks


def require_continuation_gates(case_id,chunk,first_bridges,controls):
    if chunk>0:
        expected=METHODS if case_id==CASES[0] else ['M0']
        if any(not first_bridges.get(m,{}).get('gate_passed') for m in expected):raise RuntimeError('First-chunk gates incomplete')
    if chunk>2 and not controls.get('zero_pair_chunk02',{}).get('checks',{}).get('passed'):
        raise RuntimeError('Active zero-pair continuation gate incomplete')


def restore_inputs(agent,specification,folder):
    import numpy as np,torch
    arrays,provenance,matched=load_cached_case(specification);cache=specification['cached_inputs']
    restored={}
    for key in ('condition_latents','history_latents','raw_noise'):
        value=torch.from_numpy(arrays[key]).to(agent.device,agent.dtype)
        if not np.array_equal(value.float().cpu().numpy(),arrays[key]):raise ValueError('Cached model-dtype roundtrip changed')
        restored[key]=value
    for branch in ('replay','hold'):
        effective=agent.normalize_bound(arrays[branch+'_requested_poses'],agent.state_p01,agent.state_p99)
        if not np.array_equal(effective,arrays[branch+'_effective_poses']):raise ValueError('Native action normalization changed')
    folder.mkdir(parents=True,exist_ok=False);shutil.copyfile(project_path(cache['inputs'])/'inputs.npz',folder/'inputs.npz')
    if sha(folder/'inputs.npz')!=cache['inputs_sha256']:raise RuntimeError('Copied cache changed')
    provenance.update(cached_from_campaign=project_path(cache['reference']).name,cached_source_run_sha256=cache['reference_run_sha256'],
        cached_source_provenance_sha256=cache['provenance_sha256'],observation_reencoded=False,noise_resampled=False)
    atomic_json(folder/'provenance.json',provenance)
    return arrays,restored


def source_paths(config_path,spec):
    paths=sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'scripts').rglob('*.py'))
    paths += [config_path,ROOT/PROTOCOL,ROOT/INPUT_PLAN,ROOT/MASK_MANIFEST,ROOT/'slurm/user_mask_long_video.sbatch',
        ROOT/'scripts/env_paths.sh',ROOT/'scripts/activate_env.sh',ROOT/'docs/environment/requirements.lock.txt']
    manifest=json.loads((ROOT/MASK_MANIFEST).read_text())
    paths += [ROOT/manifest[k] for k in ('raw_return_path','authorization_path','catalog_path')]
    for item in spec['cases'].values():
        cache=item['cached_inputs'];paths += [project_path(cache['reference'])/'run.json',project_path(cache['inputs'])/'inputs.npz',project_path(cache['inputs'])/'provenance.json',
            project_path(item['annotation_path']),project_path(item['cached_case']['mask_path'])]
        for video in item['reference_videos'].values():paths.append(project_path(video['path']))
        for row in item['user_masks'].values():paths += [project_path(row[k]) for k in ('mask_path','mask_png_path','target_image_path')]
        for ref in item['first_chunk_references'].values():paths += [project_path(ref['directory'])/name for name in ref['files']]
    return sorted(set(paths))


def main(argv=None):
    import yaml
    started=time.monotonic();parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',required=True);parser.add_argument('--plan',action='store_true');args=parser.parse_args(argv)
    config_path=project_path(args.config);config=yaml.safe_load(config_path.read_text())
    if not args.plan:
        if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Long video requires a Slurm GPU allocation')
        verify_launch_snapshot(config_path);configure_launch_environment(config)
    spec=plan(config)
    if args.plan:print(json.dumps(spec,indent=2));return
    paths=source_paths(config_path,spec);sources={str(p.relative_to(ROOT)):sha(p) for p in paths};code_hash=source_digest(ROOT)
    run_id=POLICY+'_'+digest_json({'config':config,'source':code_hash,'inputs':sources})[:20]
    output=Path(os.environ['PROJECT_STORAGE'])/'results/milestone2'/run_id;output.mkdir(parents=True,exist_ok=False)
    record={'status':'running','run_id':run_id,'config':config,'specification':spec,'source_manifest':sources,'source_digest':code_hash,
        'launch_source_digest':os.environ['DIAGNOSTIC_EXPECTED_SOURCE_DIGEST'],'launch_config_sha256':os.environ['DIAGNOSTIC_EXPECTED_CONFIG_SHA256'],
        'started_utc':utc(),'slurm_job_id':os.environ['SLURM_JOB_ID'],'host':socket.gethostname(),
        'evidence_type':'exploratory_user_mask_two_case_long_rollout','holdout_consumed':False,'observation_encodings':0,'noise_draws':0,
        'chunks':[],'controls':{c:{} for c in CASES},'first_chunk_bridges':{c:{} for c in CASES},'rollouts':{},'current_stage':'snapshot',
        'counts':{k:0 for k in EXPECTED_COUNTS}}
    atomic_json(output/'source_manifest.json',sources);atomic_json(output/'input_manifest.json',spec);atomic_json(output/'run.json',record)
    def checkpoint(stage=None):
        if stage:record['current_stage']=stage
        record['elapsed_seconds']=time.monotonic()-started;atomic_json(output/'run.json',record)
        if stage:print(json.dumps({'stage':stage,'elapsed_seconds':record['elapsed_seconds']}),flush=True)
    def budget():
        if time.monotonic()-started>config['soft_budget_seconds']-config['cleanup_reserve_seconds']:raise TimeoutError('Soft deadline reached; completed chunks preserved')
    def interrupted(signum,frame):
        record.update(signal=signum,signal_stage=record['current_stage']);checkpoint();raise InterruptedError('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    agent=None;before=None
    try:
        with tarfile.open(output/'source_snapshot.tar.gz','w:gz') as archive:
            for p in paths:archive.add(p,arcname=str(p.relative_to(ROOT)))
        checkpoint('runtime_import_started')
        import numpy as np,torch,mediapy,imageio_ffmpeg
        from diffusers.utils.torch_utils import randn_tensor
        from causal_guidance.backbone.ctrl_world_adapter import load_native_agent,frozen_state_digest,decode_views
        from causal_guidance.sampling.guided import sample_guided_pair
        from causal_guidance.sampling.long_rollout import initialize_branch,prepare_chunk,append_endpoint,pack_endpoint,make_pose_sequences,stitch_chunks
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe());torch.use_deterministic_algorithms(True,warn_only=False)
        torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        if not torch.cuda.is_available():raise RuntimeError('No allocated CUDA device')
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        record['numerical_backend']={'torch':torch.__version__,'gpu':torch.cuda.get_device_name(),'cuda_runtime':torch.version.cuda,
            'cudnn_version':torch.backends.cudnn.version(),'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'deterministic_warn_only':torch.is_deterministic_algorithms_warn_only_enabled(),'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
            'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'float32_matmul_precision':torch.get_float32_matmul_precision(),
            'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
        budget();checkpoint('model_loading');loading=time.monotonic();assets=Path(os.environ['PROJECT_STORAGE'])/'assets'
        agent,_=load_native_agent({'upstream_path':str(ROOT/'third_party/Ctrl-World'),'svd_model_path':str(assets/'stabilityai--stable-video-diffusion-img2vid'),
            'clip_model_path':str(assets/'openai--clip-vit-base-patch32'),'checkpoint_path':str(assets/'yjguo--Ctrl-World/checkpoint-10000.pt'),'steps':50})
        record['model_loading_seconds']=time.monotonic()-loading;checkpoint('model_constructed')
        before=frozen_state_digest(agent.model);record['frozen_state_sha256']=before
        if before!=spec['reference_frozen_state_sha256']:raise RuntimeError('Frozen model differs from all cached sources')
        record['scheduler_config']=dict(agent.model.pipeline.scheduler.config)
        if agent.model.pipeline.scheduler.__class__.__name__!='EulerDiscreteScheduler' or record['scheduler_config']['prediction_type']!='v_prediction':raise RuntimeError('Requires native Euler v-prediction scheduler')
        checkpoint('frozen_model_verified')
        def tensor(x):
            value=torch.from_numpy(x.copy()).to(agent.device,agent.dtype)
            if not np.array_equal(value.float().cpu().numpy(),x):raise ValueError('Native latent roundtrip differs')
            return value
        for case_id in CASES:
            budget();item=spec['cases'][case_id];case_output=output/case_id
            cached,restored=restore_inputs(agent,item,case_output/'inputs');initial=cached['initial']
            masks={v:read_native_mask(item['user_masks'][str(v)]) for v in (0,1)}
            initial_t=torch.from_numpy(initial).to(agent.device);mask_t={v:torch.from_numpy(masks[v]).to(agent.device) for v in (0,1)}
            annotation=json.loads(project_path(item['annotation_path']).read_text());poses=make_pose_sequences(np.asarray(annotation['states']),STARTS[case_id],6)
            np.savez_compressed(case_output/'requested_poses.npz',**poses)
            noises=[restored['raw_noise'].detach().clone()]
            for k in range(1,6):
                noises.append(randn_tensor((1,5,4,72,40),generator=torch.Generator(device=agent.device).manual_seed(config['noise_seed_base']+k),device=agent.device,dtype=agent.dtype));record['noise_draws']+=1
            noise_arrays={f'noise_{k}':value.float().cpu().numpy() for k,value in enumerate(noises)}
            np.savez_compressed(case_output/'inputs/chunk_noises.npz',**noise_arrays)
            atomic_json(case_output/'inputs/continuation_sources.json',{'noise_seeds':{'0':'exact historical cached noise',**{str(k):config['noise_seed_base']+k for k in range(1,6)}},
                'chunk_noises_sha256':sha(case_output/'inputs/chunk_noises.npz'),'requested_poses_sha256':sha(case_output/'requested_poses.npz'),
                'shared_across_methods_and_branches':True,'later_chunk_seed_schedule_shared_across_cases':True,'conditioning':'own generated endpoint; original initial RGB remains anchor target'})
            branches={m:{b:initialize_branch(cached['condition_latents'],poses[p][0],STARTS[case_id]) for b,p in [('a','replay'),('b','hold')]} for m in METHODS}
            def execute(method,k,blocks,relative,zero=False):
                budget();checkpoint('sampling_'+case_id+'_'+relative);folder=case_output/relative;folder.mkdir(parents=True,exist_ok=False)
                actual_method,pair_weight=('M2',0.) if zero else METHOD_SETTINGS[method]
                settings={**copy.deepcopy(config['guidance']),'pair_weight':pair_weight}
                arrays={'raw_noise':noise_arrays[f'noise_{k}'],'initial':initial,'mask0':masks[0],'mask1':masks[1]};metadata={}
                for b in ('a','b'):
                    block=blocks[b]
                    for key in ('condition','history'):arrays[key+'_'+b]=block[key+'_latents']
                    arrays['requested_poses_'+b]=block['requested_poses'];arrays['effective_poses_'+b]=agent.normalize_bound(block['requested_poses'],agent.state_p01,agent.state_p99)
                    metadata[b]={key:value for key,value in block.items() if key not in ('condition_latents','history_latents','requested_poses')}
                np.savez_compressed(folder/'inputs.npz',**arrays)
                chunk={'status':'running','case_id':case_id,'seed':0,'method':method,'sampling_method':actual_method,'chunk_index':k,'is_zero_control':zero,
                    'settings':settings,'input_metadata':metadata,'guidance_views':[0,1],'started_utc':utc()};atomic_json(folder/'chunk.json',chunk)
                try:
                    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic()
                    result=sample_guided_pair(agent,arrays['requested_poses_a'],arrays['requested_poses_b'],tensor(arrays['condition_a']),tensor(arrays['history_a']),noises[k].clone(),initial_t,mask_t,
                        method=actual_method,condition_b=tensor(arrays['condition_b']),history_b=tensor(arrays['history_b']),**settings)
                    native={}
                    for b in ('a','b'):
                        raw=decode_views(agent.model.pipeline.vae,result['latents_'+b],'sequence_safe',5).float().cpu().numpy()
                        if raw.shape!=(3,5,3,192,320) or not np.isfinite(raw).all():raise RuntimeError('Invalid native temporal decode')
                        native.update({f'latents_{b}':result['latents_'+b].detach().float().cpu().numpy(),f'raw_vae_{b}':raw,f'generated_{b}':np.clip(raw/2+.5,0,1)})
                    np.savez_compressed(folder/'arrays.npz',**native);diagnostics=result['diagnostics'];atomic_json(folder/'diagnostics.json',diagnostics)
                    gradients={}
                    for b,values in result['gradient_evidence'].items():
                        for key,value in values.items():gradients[f'branch{b}_{key}']=value.detach().float().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)
                    expected=set() if actual_method=='M0' else {f'branch{b}_{key}' for b in (0,1) for key in ('step','latent_gradient','clean_gradient')}
                    if set(gradients)!=expected:raise RuntimeError('Missing or unexpected first-step gradient evidence')
                    if gradients:np.savez_compressed(folder/'gradient_evidence.npz',**gradients)
                    for b in ('a','b'):
                        if not np.array_equal(np.asarray(diagnostics['effective_poses_'+b]),arrays['effective_poses_'+b]):raise RuntimeError('Effective actions differ')
                    counters=check_sampling_counters(diagnostics,actual_method)
                    if not np.array_equal(noises[k].float().cpu().numpy(),noise_arrays[f'noise_{k}']):raise RuntimeError('Cached chunk noise changed')
                    torch.cuda.synchronize();chunk.update(status='completed',counters=counters,elapsed_seconds=time.monotonic()-begin,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                        artifacts=[{'path':p.name,'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(folder.iterdir()) if p.name!='chunk.json'])
                except BaseException as error:chunk.update(status='failed',reason=repr(error));raise
                finally:chunk['finished_utc']=utc();atomic_json(folder/'chunk.json',chunk)
                entry={'case_id':case_id,'method':method,'sampling_method':actual_method,'chunk_index':k,'is_zero_control':zero,
                    'path':str((folder/'chunk.json').relative_to(output)),'record_sha256':sha(folder/'chunk.json')}
                for key,value in counters.items():record['counts'][key]+=value
                if k==0 and not zero and method in item['first_chunk_references']:
                    record['first_chunk_bridges'][case_id][method]=compare_first_chunk(folder,item['first_chunk_references'][method],method)
                return entry,native,diagnostics
            for k in range(6):
                require_continuation_gates(case_id,k,record['first_chunk_bridges'][case_id],record['controls'][case_id])
                for method in METHODS:
                    blocks={b:prepare_chunk(branches[method][b],poses[p],k) for b,p in [('a','replay'),('b','hold')]}
                    relative=f'{method}/chunk_{k:02d}';entry,native,diagnostics=execute(method,k,blocks,relative)
                    record['chunks'].append(entry);checkpoint('completed_'+case_id+'_'+relative)
                    if method=='B_anchor' and k==2:
                        control,_,control_diag=execute(method,k,blocks,'controls/zero_pair_chunk02',True)
                        checks=zero_control_checks(case_output/'controls/zero_pair_chunk02',case_output/relative,blocks,control_diag,diagnostics)
                        record['controls'][case_id]['zero_pair_chunk02']={'entry':control,'checks':checks};checkpoint('zero_pair_control_passed_'+case_id)
                    for b in ('a','b'):branches[method][b]=append_endpoint(branches[method][b],pack_endpoint(native['latents_'+b]),blocks[b]['requested_poses'][-1],k)
                budget()
            del branches,noises,restored;torch.cuda.empty_cache()
        if record['counts']!=EXPECTED_COUNTS or len(record['chunks'])!=48 or record['noise_draws']!=10:raise RuntimeError('Incomplete native continuation counts')
        # Factual future RGB is decoded only after ALL model calls, for evaluation.
        for case_id in CASES:
            item=spec['cases'][case_id];case_output=output/case_id;cached,_,_=load_cached_case(item)
            initial=cached['initial'];masks={v:read_native_mask(item['user_masks'][str(v)]) for v in (0,1)}
            indices=np.arange(STARTS[case_id],STARTS[case_id]+25);seconds=np.arange(25)/5.
            for method in METHODS:
                budget();checkpoint('export_'+case_id+'_'+method);folder=case_output/method;full={};seams={}
                for b in ('a','b'):
                    chunks=[]
                    for k in range(6):
                        with np.load(folder/f'chunk_{k:02d}/arrays.npz',allow_pickle=False) as z:chunks.append(z['generated_'+b].copy())
                    full[b],seams[b]=stitch_chunks(chunks)
                    if full[b].shape!=(3,25,3,192,320):raise RuntimeError('Invalid stitched output shape')
                    for v in range(3):
                        target=folder/f'{b}_view{v}.mp4';display=(full[b][v].transpose(0,2,3,1)*255).astype(np.uint8)
                        mediapy.write_video(target,display,fps=5,ffmpeg_args=['-threads','1'])
                        if mediapy.read_video(target).shape!=(25,192,320,3):raise RuntimeError('Invalid long display clip')
                np.savez_compressed(folder/'rollout.npz',generated_a=full['a'],generated_b=full['b'],initial=initial,mask0=masks[0],mask1=masks[1],frame_indices=indices,nominal_seconds=seconds)
                names=['rollout.npz']+[f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)]
                summary={'status':'completed','case_id':case_id,'seed':0,'method':method,'guidance_views':[0,1],'frames':25,'future_slots':list(range(1,25)),
                    'fps':5,'container_seconds':5.,'nominal_span_seconds':4.8,'stitch_policy':'first chunk slots0..4, later slots1..4','seams':seams,
                    'artifacts':[{'path':n,'sha256':sha(folder/n),'bytes':(folder/n).stat().st_size} for n in names]}
                atomic_json(folder/'rollout.json',summary);record['rollouts'][case_id+'/'+method]={'path':str((folder/'rollout.json').relative_to(output)),'record_sha256':sha(folder/'rollout.json')}
            budget();checkpoint('evaluation_reference_only_'+case_id);references=[]
            for v in range(3):
                source=item['reference_videos'][str(v)];path=project_path(source['path'])
                if sha(path)!=source['sha256']:raise RuntimeError('Factual video changed')
                frames=mediapy.read_video(path)[STARTS[case_id]:STARTS[case_id]+25]
                if frames.shape!=(25,192,320,3):raise RuntimeError('Insufficient unpadded factual frames')
                references.append(frames.transpose(0,3,1,2).astype(np.float32)/255.)
            factual=np.stack(references)
            if not np.array_equal(factual[:,:5],cached['factual_reference']):raise RuntimeError('Factual first chunk changed')
            np.savez_compressed(case_output/'reference.npz',factual_reference=factual,initial=initial,mask0=masks[0],mask1=masks[1],frame_indices=indices,nominal_seconds=seconds)
            atomic_json(case_output/'reference.json',{'sha256':sha(case_output/'reference.npz'),'usage':'All25source RGB frames decoded after all model calls, evaluation only. Historical first5factual frames existed in unchanged cached archive; never used for guidance or continuation.'})
        if len(record['rollouts'])!=8:raise RuntimeError('Incomplete long outputs')
        record['status']='completed'
    except BaseException as error:
        record.update(status='interrupted' if isinstance(error,InterruptedError) else 'budget_exhausted' if isinstance(error,TimeoutError) else 'failed',reason=repr(error),traceback=traceback.format_exc());raise
    finally:
        if agent is not None and before is not None:
            try:
                record['current_stage']='final_frozen_state_check';checkpoint();after=frozen_state_digest(agent.model)
                record['frozen_state_after_sha256']=after;record['frozen_state_unchanged']=before==after
                if before!=after:record.update(status='failed',reason='Frozen weights changed')
            except BaseException as error:record.update(status='failed',frozen_state_check_error=repr(error))
        record['sources_unchanged']=source_digest(ROOT)==record['launch_source_digest'] and all(project_path(name).is_file() and sha(project_path(name))==h for name,h in sources.items())
        if not record['sources_unchanged']:record.update(status='failed',reason='Executed sources or pinned inputs changed')
        record['finished_utc']=utc();checkpoint();print(json.dumps({'status':record['status'],'output':str(output)}),flush=True)
    if record['status']!='completed':raise RuntimeError('Long-video run failed final integrity checks')


if __name__=='__main__':main()
