#!/usr/bin/env python3
"""Run a bounded, development-only locality pilot inside a Slurm GPU allocation.

Initial observations alone supply conditioning and masks. Recorded future frames
are saved separately for factual replay evaluation, never used by guidance.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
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
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_array(x):
    return hashlib.sha256(str(x.shape).encode()+str(x.dtype).encode()+x.tobytes()).hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_cohort(path):
    value = json.loads(resolve(path).read_text())
    cases = value["cases"] if isinstance(value, dict) else value
    if not cases or len({x["case_id"] for x in cases}) != len(cases):
        raise ValueError("Cohort must contain distinct, reviewed cases")
    for case in cases:
        if case["selected_view"] not in (0,1):
            raise ValueError("Only external cameras can carry locality constraints")
    return cases


def read_mask(case):
    import numpy as np
    from PIL import Image
    path = resolve(case["mask_path"])
    if sha(path) != case["mask_sha256"]:
        raise ValueError("Mask file hash changed")
    a = np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.asarray(Image.open(path).convert("L"))
    mask = a > 0
    if mask.shape != (192,320) or mask.mean() < .01 or mask.mean() > .8:
        raise ValueError("Mask has invalid shape or negligible/excessive coverage")
    return mask


def prepare_inputs(agent, case, seed, folder):
    if case.get('dataset_root'):
        from causal_guidance.data.pilot_inputs import prepare_extended_inputs
        return prepare_extended_inputs(agent,case,seed,folder,ROOT)
    import numpy as np
    import torch
    from decord import VideoReader, cpu
    from PIL import Image
    from causal_guidance.sampling.paired import construct_pose_controls
    base = Path(agent.args.val_dataset_dir)
    annotation = json.loads((base / "annotation/val" / (str(case["episode_id"])+".json")).read_text())
    start = int(case["start_idx"])
    candidates=[json.loads(x) for x in (ROOT/'manifests/candidates.jsonl').read_text().splitlines() if x.strip()]
    candidate=next(x for x in candidates if x['case_id']==case['case_id'])
    if candidate['observed_initial_index']!=start or str(candidate['episode_id'])!=str(case['episode_id']):
        raise ValueError('Cohort frame/episode differs from pinned candidate')
    indices = np.arange(start, start+5)
    states = np.asarray(annotation["states"])[indices]
    if states.shape != (5,7) or not np.isfinite(states).all():
        raise ValueError("Missing finite five-frame pose conditioning")
    controls = construct_pose_controls(np.concatenate([np.repeat(states[:1],6,axis=0),states]))
    effective = {k:agent.normalize_bound(v,agent.state_p01,agent.state_p99) for k,v in controls.items()}
    if np.max(np.abs(effective['replay'][6:]-effective['hold'][6:])) <= 1e-6:
        raise ValueError("Replay and hold actions collapse after clipping")
    videos = []
    for view, item in enumerate(annotation["videos"]):
        path = base / item["video_path"]
        if sha(path)!=candidate['videos'][view]['sha256']:
            raise ValueError('Source video differs from pinned annotation input')
        reader = VideoReader(str(path),ctx=cpu(0),num_threads=1)
        raw = reader.get_batch(indices).asnumpy()
        if raw.shape != (5,192,320,3):
            raise ValueError("Unexpected reference video shape")
        annotated=np.asarray(Image.open(ROOT/'annotations/initial_views'/f"{case['case_id']}__view{view}.png").convert('RGB'))
        if not np.array_equal(raw[0],annotated):
            raise ValueError('Initial input differs from the image reviewed by the user')
        videos.append(raw)
    reference = np.stack(videos)
    initial = reference[:,0].transpose(0,3,1,2).astype(np.float32)/255
    # Encode only observed initial frames. Dedicated RNG is stable per case/seed,
    # and the resulting realization is reused by every method and both branches.
    encoding_seed = int(digest_json([case['case_id'],seed,'observed_encoding'])[:8],16)
    generator = torch.Generator(device=agent.device).manual_seed(encoding_seed)
    latents=[]
    with torch.no_grad():
        for view in initial:
            rgb=torch.from_numpy(view[None]).to(agent.device,agent.dtype)*2-1
            latents.append(agent.model.pipeline.vae.encode(rgb).latent_dist.sample(generator=generator)*agent.model.pipeline.vae.config.scaling_factor)
    condition=torch.cat(latents,dim=2)
    history=condition.unsqueeze(1).repeat(1,6,1,1,1)
    noise_seed=int(digest_json([case['case_id'],seed,'initial_noise'])[:16],16) % (2**63)
    noise=torch.randn((1,5,4,72,40),device=agent.device,dtype=agent.dtype,
                      generator=torch.Generator(device=agent.device).manual_seed(noise_seed))
    mask=read_mask(case)
    input_arrays=dict(initial=initial, factual_reference=reference.transpose(0,1,4,2,3).astype(np.float32)/255,
        reference_original_uint8=reference, condition_latents=condition.float().cpu().numpy(),
        history_latents=history.float().cpu().numpy(),raw_noise=noise.float().cpu().numpy(),mask=mask,
        replay_requested_poses=controls['replay'],hold_requested_poses=controls['hold'],
        replay_effective_poses=effective['replay'],hold_effective_poses=effective['hold'],frame_indices=indices)
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/'inputs.npz',**input_arrays)
    matched=dict(condition_sha256=hash_array(input_arrays['condition_latents']),
        history_sha256=hash_array(input_arrays['history_latents']),noise_sha256=hash_array(input_arrays['raw_noise']),
        actions_sha256=digest_json({k:v.tolist() for k,v in effective.items()}),mask_sha256=case['mask_sha256'])
    return dict(condition=condition,history=history,noise=noise,initial=initial,mask=mask,
        controls=controls,arrays=input_arrays,matched=matched,encoding_seed=encoding_seed,noise_seed=noise_seed,
        original_instruction=annotation['texts'][0])


def execute_pair(agent, inputs, case, seed, method, settings, folder, provenance):
    import numpy as np
    import torch
    import mediapy
    from causal_guidance.sampling.guided import sample_guided_pair
    from causal_guidance.backbone.ctrl_world_adapter import decode_views
    folder.mkdir(parents=True,exist_ok=False)
    record=dict(status='running',run_id=folder.name,case_id=case['case_id'],scene_id=case['scene_id'],
        seed=seed,method=method,split='dev',decoder_policy='sequence_safe',future_slots=[1,2,3,4],
        selected_view=case['selected_view'],arrays_file='arrays.npz',matched_inputs=inputs['matched'],
        mask_coverage=float(inputs['mask'].mean()),started_utc=utc(),settings=settings,
        **inputs.get('metadata',{}),**provenance)
    atomic_json(folder/'pair.json',record)
    try:
        reference_arrays={}
        if inputs.get('metadata',{}).get('factual_reference_validated',True):
            reference_arrays['factual_reference']=inputs['arrays']['factual_reference']
        elif 'factual_reference' in inputs['arrays'] or 'reference_original_uint8' in inputs['arrays']:
            raise ValueError('Unvalidated initial-only source must not carry factual targets')
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        start=time.perf_counter()
        result=sample_guided_pair(agent,inputs['controls']['replay'],inputs['controls']['hold'],
            inputs['condition'],inputs['history'],inputs['noise'],
            torch.from_numpy(inputs['initial']).to(agent.device),
            {case['selected_view']:torch.from_numpy(inputs['mask']).to(agent.device)},method=method,**settings)
        torch.cuda.synchronize();sample_seconds=time.perf_counter()-start
        raw_a=decode_views(agent.model.pipeline.vae,result['latents_a'],'sequence_safe',5).float().cpu().numpy()
        raw_b=decode_views(agent.model.pipeline.vae,result['latents_b'],'sequence_safe',5).float().cpu().numpy()
        torch.cuda.synchronize();pair_seconds=time.perf_counter()-start
        a=np.clip(raw_a/2+.5,0,1);b=np.clip(raw_b/2+.5,0,1)
        if not np.isfinite(a).all() or not np.isfinite(b).all():raise FloatingPointError('Nonfinite output')
        np.savez_compressed(folder/'arrays.npz',generated_a=a,generated_b=b,raw_vae_a=raw_a,raw_vae_b=raw_b,
            latents_a=result['latents_a'].detach().float().cpu().numpy(),latents_b=result['latents_b'].detach().float().cpu().numpy(),
            initial=inputs['initial'],mask=inputs['mask'],**reference_arrays)
        for branch,arr in [('a',a),('b',b)]:
            for view in range(3):
                path=folder/f'{branch}_view{view}.mp4'
                mediapy.write_video(path,(arr[view].transpose(0,2,3,1)*255).astype(np.uint8),fps=5)
                if mediapy.read_video(path).shape!=(5,192,320,3):raise RuntimeError('Invalid display video')
        atomic_json(folder/'guidance_diagnostics.json',result['diagnostics'])
        if result.get('gradient_evidence'):
            evidence={}
            for branch,item in result['gradient_evidence'].items():
                for key,value in item.items():
                    evidence[f'branch{branch}_{key}']=value.detach().float().cpu().numpy() if hasattr(value,'detach') else np.asarray(value)
            np.savez_compressed(folder/'gradient_evidence.npz',**evidence)
        record.update(status='completed',arrays_sha256=sha(folder/'arrays.npz'),
            timing=dict(pair_seconds=pair_seconds,sampling_seconds=sample_seconds,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            artifacts=[dict(path=p.name,sha256=sha(p),bytes=p.stat().st_size) for p in sorted(folder.iterdir()) if p.name!='pair.json'])
    except BaseException as exc:
        is_oom=isinstance(exc,torch.OutOfMemoryError) or 'out of memory' in str(exc).lower() or 'guidance oom' in str(exc).lower()
        record.update(status='oom' if is_oom else 'failed',reason=repr(exc))
        raise
    finally:
        record['finished_utc']=utc();atomic_json(folder/'pair.json',record)
    print(json.dumps({k:record[k] for k in ['run_id','case_id','seed','method','status','timing']}),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Verify and skip an already completed exact-source/config campaign')
    args=parser.parse_args()
    import yaml
    config=yaml.safe_load(resolve(args.config).read_text())
    if config.get('active_phase')!=2 or config.get('split')!='dev':raise ValueError('Development Phase2 only')
    cases=load_cohort(config['cohort'])
    requested=config.get('case_ids')
    if requested:
        cases=[c for c in cases if c['case_id'] in requested]
        if {c['case_id'] for c in cases}!=set(requested):raise ValueError('Requested cohort case unavailable')
    for case in cases:read_mask(case)
    if args.plan:
        print(json.dumps(dict(cases=[c['case_id'] for c in cases],methods=config['methods'],seeds=config['seeds'],
            pairs=len(cases)*len(config['methods'])*len(config['seeds']),stage=config['stage'],holdout_consumed=False),indent=2));return
    if not os.environ.get('SLURM_JOB_ID'):raise RuntimeError('GPU work requires Slurm')
    import numpy as np
    import torch
    import mediapy,imageio_ffmpeg
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    if not torch.cuda.is_available():raise RuntimeError('No allocated GPU')
    from causal_guidance.backbone.ctrl_world_adapter import load_native_agent,frozen_state_digest
    from causal_guidance.sampling.paired import _latent_only,compare_arrays
    storage=Path(os.environ['PROJECT_STORAGE'])
    code_hash=source_digest(ROOT)
    cohort_hash=sha(resolve(config['cohort']))
    experiment_id=digest_json(dict(config=config,source=code_hash,cohort=cohort_hash))[:20]
    output=storage/'results/milestone2'/('pilot_'+experiment_id)
    if output.exists():
        if args.resume and (output/'run.json').exists() and json.loads((output/'run.json').read_text()).get('status')=='completed':
            from validate_pilot_artifacts import validate_pilot_artifacts
            validate_pilot_artifacts(output)
            print(json.dumps(dict(status='skipped_verified_completed',output=str(output))),flush=True)
            return
        raise FileExistsError('Existing campaign preserved; inspect its status and use an explicit versioned retry if incomplete')
    output.mkdir()
    record=dict(status='running',run_id=output.name,config=config,source_digest=code_hash,cohort_sha256=cohort_hash,
        evidence_type='model_locality_pilot' if config['stage']=='pilot' else 'model_guidance_smoke',
        started_utc=utc(),slurm_job_id=os.environ['SLURM_JOB_ID'],host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),precision='bfloat16',torch=torch.__version__,pairs=[],checks={},holdout_consumed=False)
    atomic_json(output/'run.json',record)
    with tarfile.open(output/'source_snapshot.tar.gz','w:gz') as archive:
        for top in ['src','scripts','configs','protocols']:
            for path in sorted((ROOT/top).rglob('*')):
                if path.is_file() and '__pycache__' not in str(path):archive.add(path,arcname=str(path.relative_to(ROOT)))
        extra_files={config['cohort']}
        for case in cases:
            extra_files.add(case['mask_path'])
            if case.get('dataset_root'):
                extra_files.add(case['candidate_manifest'])
                extra_files.add(str(Path(case['dataset_root'])/case['annotation_path']))
                extra_files.update(case['initial_image_paths'])
        for relative in sorted(extra_files):
            archive.add(resolve(relative),arcname=relative)
    def interrupted(signum,frame):raise InterruptedError(f'Signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        torch.backends.cudnn.benchmark=False
        random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        assets=storage/'assets'
        start=time.perf_counter()
        agent,replay=load_native_agent(dict(upstream_path=str(ROOT/'third_party/Ctrl-World'),
            svd_model_path=str(assets/'stabilityai--stable-video-diffusion-img2vid'),
            clip_model_path=str(assets/'openai--clip-vit-base-patch32'),
            checkpoint_path=str(assets/'yjguo--Ctrl-World/checkpoint-10000.pt'),steps=50))
        torch.cuda.synchronize();record['model_loading_seconds']=time.perf_counter()-start
        # Record backend settings without changing the numerical path.
        record['numerical_backend']={
            'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),
            'cudnn_deterministic':torch.backends.cudnn.deterministic,
            'cudnn_benchmark':torch.backends.cudnn.benchmark,
            'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
            'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
            'float32_matmul_precision':torch.get_float32_matmul_precision(),
            'cuda_runtime':torch.version.cuda,'cudnn_version':torch.backends.cudnn.version(),
            'cublas_workspace_config':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}
        before=frozen_state_digest(agent.model);record['frozen_state_sha256']=before
        native=json.loads((ROOT/'results/milestone2/2bd76594ca8e5b086ea8/native_metrics.json').read_text())
        if before!=native['frozen_state_sha256']:
            raise RuntimeError('Loaded weights differ from verified native reproduction')
        record['scheduler_config']=dict(agent.model.pipeline.scheduler.config)
        record['environment_lock_sha256']=sha(ROOT/'docs/environment/requirements.lock.txt')
        settings=config['guidance']
        for case in cases:
            for seed in config['seeds']:
                unit=output/'inputs'/f"{case['case_id']}_seed{seed}"
                inputs=prepare_inputs(agent,case,seed,unit)
                atomic_json(unit/'provenance.json',dict(case=case,matched_inputs=inputs['matched'],
                    encoding_seed=inputs['encoding_seed'],noise_seed=inputs['noise_seed'],
                    original_instruction=inputs['original_instruction'],
                    instruction='Move the robot gripper.',conditioning='one observed initial realization repeated six times',
                    future_reference_usage=('factual evaluation only; no guidance or mask input'
                        if inputs.get('metadata',{}).get('factual_reference_validated',True)
                        else 'unavailable; only the provided initial frame/state was used'),
                    inputs_sha256=sha(unit/'inputs.npz'),**inputs.get('metadata',{})))
                for method in config['methods']:
                    name=f"{case['case_id']}_seed{seed}_{method}"
                    record['pairs'].append(name)
                    atomic_json(output/'run.json',record)
                    pair=execute_pair(agent,inputs,case,seed,method,settings,output/name,
                        dict(source_digest=code_hash,experiment_id=output.name,slurm_job_id=os.environ['SLURM_JOB_ID'],
                             gpu=record['gpu'],stage=config['stage'],human_output_review='unreviewed'))
                    atomic_json(output/'run.json',record)
                    if config['stage']=='smoke' and method=='M0':
                        # Compare the modified loop to the already audited official latent API.
                        native=_latent_only(agent,replay,inputs['controls']['replay'],inputs['condition'],inputs['history'],inputs['noise'],'Move the robot gripper.')
                        np.savez_compressed(unit/'native_reference.npz',latents=native.float().cpu().numpy())
                        with np.load(output/name/'arrays.npz',allow_pickle=False) as a:
                            check=compare_arrays(a['latents_a'],native.float().cpu().numpy())
                        record['checks']['native_vs_guided_M0']=check
                        if not check['within_tolerance']:raise RuntimeError('Native vs modified M0 mismatch')
                        zero_settings=dict(settings,step_size=0.)
                        zero=execute_pair(agent,inputs,case,seed,'M2',zero_settings,output/(name+'_zero'),
                            dict(source_digest=code_hash,experiment_id=output.name,slurm_job_id=os.environ['SLURM_JOB_ID'],
                                 gpu=record['gpu'],stage='equivalence',human_output_review='unreviewed'))
                        with np.load(output/name/'arrays.npz',allow_pickle=False) as a,np.load(output/(name+'_zero')/'arrays.npz',allow_pickle=False) as b:
                            checks={k:compare_arrays(a[k],b[k]) for k in ['latents_a','latents_b','generated_a','generated_b']}
                        record['checks']['zero_strength']=checks
                        if not all(v['within_tolerance'] for v in checks.values()):raise RuntimeError('Zero strength differs from M0')
                        del native
                del inputs
                torch.cuda.empty_cache()
        after=frozen_state_digest(agent.model)
        record['frozen_state_after_sha256']=after
        record['frozen_state_unchanged']=before==after
        if before!=after:raise RuntimeError('Frozen weights changed')
        record['status']='completed'
    except BaseException as exc:
        is_oom=isinstance(exc,torch.OutOfMemoryError) or 'out of memory' in str(exc).lower() or 'guidance oom' in str(exc).lower()
        record.update(status='oom' if is_oom else 'failed',reason=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        record['finished_utc']=utc();atomic_json(output/'run.json',record)
        print(json.dumps(dict(status=record['status'],output=str(output))),flush=True)


if __name__=='__main__':main()
