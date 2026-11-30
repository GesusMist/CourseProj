#!/usr/bin/env python3
"""Bounded genuine autoregressive development continuation of the audited pilot."""
from __future__ import annotations
import argparse,copy,json,os,random,signal,socket,sys,tarfile,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from causal_guidance.utils.provenance import atomic_json,digest_json,source_digest
from diagnose_guidance import sha,utc,verify_launch_snapshot,configure_launch_environment
POLICY='long_rollout_20261130'
PROTOCOL='docs/environment/long_rollout_20261130/protocol.json'
METHODS=['M0','B_anchor','M2']


def validate_configuration(config):
    expected={'active_phase':2,'split':'dev','budget_policy':POLICY,'case_id':'official_899_start8',
        'seed':0,'chunks':6,'methods':METHODS,'numerical_mode':'strict_deterministic',
        'cublas_workspace_config':':4096:8','network_precision':'native_bfloat16',
        'phase2_gpu_hours_cap':14.,'host_memory':'24G','gpu_type':'a100',
        'gpu_walltime_hours':.5,'soft_budget_seconds':1500,'cleanup_reserve_seconds':90,
        'zero_pair_control_chunk':2,'noise_seed_base':2026113000,'protocol_path':PROTOCOL,
        'submission_preflight_path':'docs/environment/long_rollout_20261130/submission_preflight.json',
        'guidance':{'guidance_steps':[30,40,45],'step_size':.001,'trust_ratio':.001,
                    'anchor_weight':1.,'pair_weight':1.,'gradient_mode':'exact_current_step'}}
    for key,value in expected.items():
        if config.get(key)!=value:raise ValueError('Unexpected bounded long-rollout setting: '+key)
    if type(config['seed']) is not int or type(config['chunks']) is not int:raise ValueError('Invalid integer setting')


def plan(config):
    import numpy as np,yaml
    from run_strict_pilot import plan as strict_plan
    from causal_guidance.sampling.long_rollout import make_pose_sequences,timeline
    validate_configuration(config)
    if sha(ROOT/PROTOCOL)!=config.get('protocol_sha256'):raise ValueError('Protocol hash changed')
    protocol=json.loads((ROOT/PROTOCOL).read_text())
    base=strict_plan(yaml.safe_load((ROOT/'configs/milestone2/strict_sentinel_20261128.yaml').read_text()))
    if sha(ROOT/protocol['annotation'])!=protocol['annotation_sha256']:raise ValueError('Annotation changed')
    annotation=json.loads((ROOT/protocol['annotation']).read_text())
    states=np.asarray(annotation['states']);poses=make_pose_sequences(states,8,6)
    with np.load(Path(base['inputs'])/'inputs.npz',allow_pickle=False) as z:
        for name in ('replay','hold'):
            if not np.array_equal(poses[name][:5],z[name+'_requested_poses'][6:]):raise ValueError('Initial recorded poses differ')
    references=protocol['first_chunk_references']
    for method,ref in references.items():
        for name,digest in ref['files'].items():
            if sha(ROOT/ref['directory']/name)!=digest:raise ValueError('Historical bridge source changed')
        pair=json.loads((ROOT/ref['directory']/'pair.json').read_text())
        if pair['status']!='completed' or pair['method']!=method or pair['seed']!=0:raise ValueError('Invalid reference pair')
    videos={}
    for i,item in enumerate(annotation['videos']):
        rel=str(Path(protocol['annotation']).parents[2]/item['video_path'])
        videos[str(i)]={'path':rel,'sha256':sha(ROOT/rel)}
    return {**base,'budget_policy':POLICY,'control_role':'autoregressive_long_rollout',
        'case_id':'official_899_start8','seed':0,'methods':METHODS,'chunks':6,
        'main_pairs':18,'control_pairs':1,'pairs':19,'protocol_sha256':sha(ROOT/PROTOCOL),
        'annotation_path':protocol['annotation'],'annotation_sha256':protocol['annotation_sha256'],
        'first_chunk_references':references,'reference_videos':videos,'timeline':timeline(8,6,len(states)),
        'new_noise_draws':5,'observation_encodings':0,'holdout_consumed':False,
        'expected_counts':{'denoiser_forwards':2056,'solver_advances':1900,'decoder_vjps':78,'denoiser_vjps':78}}


def exact_npz(first,second,keys=None):
    import numpy as np
    with np.load(first,allow_pickle=False) as a,np.load(second,allow_pickle=False) as b:
        keys=list(a.files) if keys is None else keys
        if keys is None or any(k not in a.files or k not in b.files for k in keys):raise ValueError('Missing comparison array')
        result={k:bool(a[k].dtype==b[k].dtype and np.array_equal(a[k],b[k])) for k in keys}
    if not all(result.values()):raise RuntimeError('Exact native-array bridge failed: '+str(result))
    return result


def scientific_diagnostics(record):
    return {k:v for k,v in record.items() if k not in ('method','denoising_seconds')}


def main():
    import yaml
    started=time.monotonic();parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--plan',action='store_true');args=parser.parse_args()
    config_path=(ROOT/args.config).resolve();config=yaml.safe_load(config_path.read_text());spec=plan(config)
    if args.plan:print(json.dumps(spec,indent=2));return
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('Long rollout requires a Slurm GPU allocation')
    verify_launch_snapshot(config_path);configure_launch_environment(config)
    paths=sorted((ROOT/'src').rglob('*.py'))+sorted((ROOT/'scripts').rglob('*.py'))
    paths += [config_path,ROOT/PROTOCOL,ROOT/spec['annotation_path'],ROOT/'configs/milestone2/strict_sentinel_20261128.yaml',
        ROOT/'scripts/env_paths.sh',ROOT/'scripts/activate_env.sh',ROOT/'slurm/long_rollout.sbatch',ROOT/'annotations/validated_review/cohort.json']
    provenance=json.loads((Path(spec['inputs'])/'provenance.json').read_text());paths.append(ROOT/provenance['case']['mask_path'])
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
    run_id=POLICY+'_'+digest_json({'config':config,'sources':sources,'inputs':spec['inputs_sha256']})[:20]
    output=Path(os.environ['PROJECT_STORAGE'])/'results/milestone2'/run_id;output.mkdir(parents=True,exist_ok=False)
    record={'status':'running','run_id':run_id,'started_utc':utc(),'slurm_job_id':os.environ['SLURM_JOB_ID'],
        'host':socket.gethostname(),'config':config,'specification':spec,'source_manifest':sources,
        'launch_source_digest':os.environ['DIAGNOSTIC_EXPECTED_SOURCE_DIGEST'],'launch_config_sha256':os.environ['DIAGNOSTIC_EXPECTED_CONFIG_SHA256'],
        'evidence_type':'exploratory_autoregressive_replay_hold','holdout_consumed':False,'observation_encodings':0,
        'noise_draws':0,'chunks':[],'controls':{},'first_chunk_bridges':{},'rollouts':{},'current_stage':'snapshot'}
    atomic_json(output/'run.json',record);atomic_json(output/'source_manifest.json',sources);atomic_json(output/'input_manifest.json',spec)
    with tarfile.open(output/'source_snapshot.tar.gz','w:gz') as tar:
        for p in paths:tar.add(p,arcname=str(p.relative_to(ROOT)))
    def checkpoint(stage=None):
        if stage:record['current_stage']=stage
        record['elapsed_seconds']=time.monotonic()-started
        atomic_json(output/'run.json',record);atomic_json(output/'summary.json',record)
        if stage:print(json.dumps({'stage':stage,'elapsed_seconds':record['elapsed_seconds']}),flush=True)
    def budget():
        if time.monotonic()-started>config['soft_budget_seconds']-config['cleanup_reserve_seconds']:raise TimeoutError('Soft budget reached; preserve partial run')
    def interrupted(signum,frame):
        record['signal']=signum;checkpoint();raise InterruptedError('Signal '+str(signum))
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    agent=None;before=None
    try:
        import numpy as np,torch,mediapy,imageio_ffmpeg
        from diffusers.utils.torch_utils import randn_tensor
        from causal_guidance.backbone.ctrl_world_adapter import load_native_agent,frozen_state_digest,decode_views
        from causal_guidance.sampling.guided import sample_guided_pair
        from causal_guidance.sampling.long_rollout import initialize_branch,prepare_chunk,append_endpoint,pack_endpoint,make_pose_sequences,stitch_chunks
        from run_strict_pilot import prepare_cached_inputs
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        torch.use_deterministic_algorithms(True,warn_only=False);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
        if not torch.cuda.is_available():raise RuntimeError('No allocated GPU')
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
        record['model_loading_seconds']=time.monotonic()-loading
        before=frozen_state_digest(agent.model);record['frozen_state_sha256']=before
        if before!=spec['reference_frozen_state_sha256']:raise RuntimeError('Frozen model differs')
        record['scheduler_config']=dict(agent.model.pipeline.scheduler.config)
        inputs,case=prepare_cached_inputs(agent,spec,output/'inputs');initial=inputs['initial'];mask=inputs['mask'];view=case['selected_view']
        annotation=json.loads((ROOT/spec['annotation_path']).read_text());pose_sequences=make_pose_sequences(np.asarray(annotation['states']),8,6)
        np.savez_compressed(output/'requested_poses.npz',**pose_sequences)
        record['requested_poses_sha256']=sha(output/'requested_poses.npz')
        noises=[inputs['noise'].detach().clone()]
        for k in range(1,6):
            noises.append(randn_tensor((1,5,4,72,40),generator=torch.Generator(device=agent.device).manual_seed(config['noise_seed_base']+k),device=agent.device,dtype=agent.dtype));record['noise_draws']+=1
        noise_arrays={f'noise_{k}':v.float().cpu().numpy() for k,v in enumerate(noises)}
        np.savez_compressed(output/'inputs/chunk_noises.npz',**noise_arrays);record['chunk_noises_sha256']=sha(output/'inputs/chunk_noises.npz')
        branches={m:{b:initialize_branch(inputs['arrays']['condition_latents'],pose_sequences[p][0],8) for b,p in [('a','replay'),('b','hold')]} for m in METHODS}
        initial_t=torch.from_numpy(initial).to(agent.device);mask_t={view:torch.from_numpy(mask).to(agent.device)}
        def tensor(x):
            t=torch.from_numpy(x.copy()).to(agent.device,agent.dtype)
            if not np.array_equal(t.float().cpu().numpy(),x):raise ValueError('Nonexact native input roundtrip')
            return t
        def execute(method,k,blocks,relative,zero=False):
            budget();checkpoint('sampling_'+relative);folder=output/relative;folder.mkdir(parents=True,exist_ok=False)
            settings=copy.deepcopy(config['guidance']);actual_method='M2' if zero else method
            if zero:settings['pair_weight']=0.
            arrays={'raw_noise':noise_arrays[f'noise_{k}'],'initial':initial,'mask':mask}
            metadata={}
            for b in ['a','b']:
                block=blocks[b];arrays['condition_'+b]=block['condition_latents'];arrays['history_'+b]=block['history_latents'];arrays['requested_poses_'+b]=block['requested_poses']
                arrays['effective_poses_'+b]=agent.normalize_bound(block['requested_poses'],agent.state_p01,agent.state_p99)
                metadata[b]={key:value for key,value in block.items() if key not in ['condition_latents','history_latents','requested_poses']}
            np.savez_compressed(folder/'inputs.npz',**arrays)
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();begin=time.monotonic()
            result=sample_guided_pair(agent,arrays['requested_poses_a'],arrays['requested_poses_b'],tensor(arrays['condition_a']),tensor(arrays['history_a']),noises[k].clone(),initial_t,mask_t,
                method=actual_method,condition_b=tensor(arrays['condition_b']),history_b=tensor(arrays['history_b']),**settings)
            raw={b:decode_views(agent.model.pipeline.vae,result['latents_'+b],'sequence_safe',5).float().cpu().numpy() for b in ['a','b']}
            generated={b:np.clip(raw[b]/2+.5,0,1) for b in ['a','b']}
            native={}
            for b in ['a','b']:
                native['latents_'+b]=result['latents_'+b].detach().float().cpu().numpy();native['raw_vae_'+b]=raw[b];native['generated_'+b]=generated[b]
            np.savez_compressed(folder/'arrays.npz',**native)
            diagnostics=result['diagnostics'];atomic_json(folder/'diagnostics.json',diagnostics)
            if result['gradient_evidence']:
                gradients={}
                for b,values in result['gradient_evidence'].items():
                    for key,value in values.items():gradients[f'branch{b}_{key}']=value.detach().float().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)
                np.savez_compressed(folder/'gradient_evidence.npz',**gradients)
            for b in ['a','b']:
                if not np.array_equal(np.asarray(diagnostics['effective_poses_'+b]),arrays['effective_poses_'+b]):raise RuntimeError('Effective actions differ')
            expected_forward=[50,50] if actual_method=='M0' else [56,56]
            if diagnostics['denoiser_evaluations']!=expected_forward or diagnostics['solver_advances']!=[50,50]:raise RuntimeError('Unexpected sampling counters')
            if diagnostics['scheduler_step_trace']!=[[{'before':i,'after':i+1} for i in range(50)]]*2:raise RuntimeError('Solver trace invalid')
            chunk={'status':'completed','method':actual_method,'chunk_index':k,'is_zero_control':zero,'settings':settings,
                'input_metadata':metadata,'selected_view':view,'finished_utc':utc(),'elapsed_seconds':time.monotonic()-begin,
                'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'artifacts':[{'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(folder.iterdir()) if p.is_file()]}
            atomic_json(folder/'chunk.json',chunk)
            entry={'method':actual_method,'chunk_index':k,'path':str((folder/'chunk.json').relative_to(output)),'record_sha256':sha(folder/'chunk.json')}
            if k==0 and not zero:
                reference=ROOT/spec['first_chunk_references'][method]['directory']
                bridge={'arrays':exact_npz(folder/'arrays.npz',reference/'arrays.npz',list(native)),
                    'scientific_diagnostics_match':scientific_diagnostics(diagnostics)==scientific_diagnostics(json.loads((reference/'guidance_diagnostics.json').read_text()))}
                if not bridge['scientific_diagnostics_match']:raise RuntimeError('First chunk diagnostic bridge differs')
                if actual_method!='M0':bridge['gradients']=exact_npz(folder/'gradient_evidence.npz',reference/'gradient_evidence.npz')
                record['first_chunk_bridges'][method]=bridge
            return entry,native,diagnostics
        for k in range(6):
            if k>0 and len(record['first_chunk_bridges'])!=3:raise RuntimeError('First-chunk gates incomplete')
            for method in METHODS:
                blocks={b:prepare_chunk(branches[method][b],pose_sequences[p],k) for b,p in [('a','replay'),('b','hold')]}
                relative=f'{method}/chunk_{k:02d}'
                entry,native,diagnostics=execute(method,k,blocks,relative);record['chunks'].append(entry);checkpoint('completed_'+relative)
                if method=='B_anchor' and k==2:
                    control,_,control_diag=execute(method,k,blocks,'controls/zero_pair_chunk02',zero=True)
                    control_folder=output/'controls/zero_pair_chunk02';anchor_folder=output/relative
                    checks={'inputs':exact_npz(control_folder/'inputs.npz',anchor_folder/'inputs.npz'),
                        'arrays':exact_npz(control_folder/'arrays.npz',anchor_folder/'arrays.npz'),
                        'gradients':exact_npz(control_folder/'gradient_evidence.npz',anchor_folder/'gradient_evidence.npz'),
                        'scientific_diagnostics_match':scientific_diagnostics(control_diag)==scientific_diagnostics(diagnostics),
                        'conditions_differ':not np.array_equal(blocks['a']['condition_latents'],blocks['b']['condition_latents']),
                        'histories_differ':not np.array_equal(blocks['a']['history_latents'],blocks['b']['history_latents'])}
                    if not all(checks[x] for x in ['scientific_diagnostics_match','conditions_differ','histories_differ']):raise RuntimeError('Zero-control scope/equivalence failed')
                    record['controls']['zero_pair_chunk02']={'entry':control,'checks':checks};checkpoint('zero_pair_control_passed')
                for b in ['a','b']:
                    branches[method][b]=append_endpoint(branches[method][b],pack_endpoint(native['latents_'+b]),blocks[b]['requested_poses'][-1],k)
            budget()
        frame_indices=np.arange(8,33);seconds=np.arange(25)/5.
        for method in METHODS:
            budget();checkpoint('export_'+method);folder=output/method;full={};seams={}
            for b in ['a','b']:
                chunks=[]
                for k in range(6):
                    with np.load(folder/f'chunk_{k:02d}/arrays.npz',allow_pickle=False) as z:chunks.append(z['generated_'+b].copy())
                full[b],seams[b]=stitch_chunks(chunks)
                if full[b].shape!=(3,25,3,192,320):raise RuntimeError('Wrong stitched output shape')
                for camera in range(3):
                    target=folder/f'{b}_view{camera}.mp4';display=(full[b][camera].transpose(0,2,3,1)*255).astype(np.uint8)
                    mediapy.write_video(target,display,fps=5)
                    if mediapy.read_video(target).shape!=(25,192,320,3):raise RuntimeError('Invalid long display clip')
            np.savez_compressed(folder/'rollout.npz',generated_a=full['a'],generated_b=full['b'],initial=initial,mask=mask,frame_indices=frame_indices,nominal_seconds=seconds)
            metrics=[]
            for t in range(25):
                a=full['a'][view,t].astype(np.float64);b=full['b'][view,t].astype(np.float64);ref=initial[view].astype(np.float64)
                metrics.append({'slot':t,'frame_index':int(frame_indices[t]),'nominal_seconds':float(seconds[t]),'anchor_a':float(np.abs(a-ref)[:,mask].mean()),'anchor_b':float(np.abs(b-ref)[:,mask].mean()),'pair_gap':float(np.abs(a-b)[:,mask].mean())})
            names=['rollout.npz']+[f'{b}_view{v}.mp4' for b in ['a','b'] for v in range(3)]
            summary={'status':'completed','method':method,'frames':25,'fps':5,'container_seconds':5.,'nominal_span_seconds':4.8,'selected_view':view,
                'stitch_policy':'first chunk slots0..4, later slots1..4','seams':seams,'metrics_per_frame':metrics,
                'artifacts':[{'path':n,'sha256':sha(folder/n),'bytes':(folder/n).stat().st_size} for n in names]}
            atomic_json(folder/'rollout.json',summary);record['rollouts'][method]={'path':method+'/rollout.json','record_sha256':sha(folder/'rollout.json')}
        budget();checkpoint('evaluation_reference_only')
        references=[]
        for camera in range(3):
            source=spec['reference_videos'][str(camera)];path=ROOT/source['path']
            if sha(path)!=source['sha256']:raise RuntimeError('Factual video changed')
            all_frames=mediapy.read_video(path);frames=all_frames[8:33]
            if frames.shape!=(25,192,320,3):raise RuntimeError('Factual reference lacks25unpaddedframes')
            references.append(frames.transpose(0,3,1,2).astype(np.float32)/255.)
        factual=np.stack(references)
        if not np.array_equal(factual[:,:5],inputs['arrays']['factual_reference']):raise RuntimeError('Factual reference firstchunk differs')
        np.savez_compressed(output/'reference.npz',factual_reference=factual,initial=initial,mask=mask,frame_indices=frame_indices,nominal_seconds=seconds)
        record['reference_sha256']=sha(output/'reference.npz');record['reference_usage']='Evaluation only; loaded after all model predictions; no encoding or feedback.'
        record['status']='completed'
    except BaseException as error:
        record.update(status='interrupted' if isinstance(error,InterruptedError) else 'budget_exhausted' if isinstance(error,TimeoutError) else 'failed',reason=repr(error),traceback=traceback.format_exc());raise
    finally:
        if agent is not None and before is not None:
            try:
                from causal_guidance.backbone.ctrl_world_adapter import frozen_state_digest
                after=frozen_state_digest(agent.model);record['frozen_state_after_sha256']=after;record['frozen_state_unchanged']=before==after
                if before!=after:record.update(status='failed',reason='Frozen weights changed')
            except BaseException as error:record.update(status='failed',frozen_state_check_error=repr(error))
        record['sources_unchanged']=source_digest(ROOT)==record['launch_source_digest'] and all(p.is_file() and sha(p)==digest for name,digest in sources.items() for p in [ROOT/name])
        if not record['sources_unchanged']:record.update(status='failed',reason='Executed sources changed')
        record['finished_utc']=utc();checkpoint();print(json.dumps({'status':record['status'],'output':str(output)}),flush=True)
    if record['status']!='completed':raise RuntimeError('Long rollout failed final checks')

if __name__=='__main__':main()
