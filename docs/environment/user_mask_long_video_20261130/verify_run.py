#!/usr/bin/env python3
"""Independent CPU audit of the two-case, four-method genuine long rollout.

No production sampler, continuation helper or metric implementation is imported.
Native arrays define results; lossy MP4s are checked for frame count and timing.
"""
from pathlib import Path, PurePosixPath
import argparse, copy, datetime, hashlib, json, math, subprocess, tarfile, traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = 'docs/environment/user_mask_long_video_20261130/'
PLAN_SHA = 'c57dfd494e6e598c54e37cc971624442e5813f439bca96611613543d1db8759a'
PROTOCOL_SHA = 'd4f4fdf2eb7c4ee2eb0f383bbc15fd3b3a9b84ee8876f64140f93aa4defcbbde'
MASK_SHA = 'fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
CASES = ('official_18599_start14', 'official_199_start6')
METHODS = ('M0', 'B_anchor', 'M2_full', 'M2_quarter')
WEIGHTS = dict(zip(METHODS, (0., 0., 1., .25)))
HISTORY = (0, 0, -8, -6, -4, -2)
OUTPUT_KEYS = {f'{k}_{b}' for k in ('generated', 'raw_vae', 'latents') for b in ('a', 'b')}
INPUT_KEYS = {'raw_noise', 'initial', 'mask0', 'mask1'} | {f'{k}_{b}' for k in ('condition', 'history', 'requested_poses', 'effective_poses') for b in ('a', 'b')}
GRADIENT_KEYS = {f'branch{b}_{k}' for b in (0, 1) for k in ('step', 'latent_gradient', 'clean_gradient')}
COUNTS = {'denoiser_forwards': 5456, 'solver_advances': 5000, 'decoder_vjps': 228, 'denoiser_vjps': 228, 'guidance_per_view_decodes': 1368}
DISPLAY_MAE_LIMIT_UINT8 = 5.0  # Prespecified before new outcomes; lossy consistency, not exact identity.


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text())
def absolute(path): return Path(path) if Path(path).is_absolute() else ROOT / path
def identical(a, b): return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
def endpoint(x): return np.concatenate([x[v, -1] for v in range(3)], axis=1)[None]
def normalize(x, low, high): return np.clip(2 * (x-low) / (high-low+1e-8)-1, -1, 1)
def scientific(d): return {k: v for k, v in d.items() if k not in ('method', 'denoising_seconds')}
def stitch(chunks): return np.concatenate([chunks[0]] + [x[:, 1:] for x in chunks[1:]], axis=1)


def expected_lineage(buffers, pose_buffers, poses, start, k):
    result = {}; metadata = {}
    frames = [start]*24 + [start+4*(i+1) for i in range(k)]
    indices = [i if i >= 0 else 24+k+i for i in HISTORY]
    for j, b in enumerate(('a', 'b')):
        result['condition_'+b] = buffers[j][-1]
        result['history_'+b] = np.concatenate([buffers[j][i] for i in HISTORY], axis=0)[None]
        result['requested_poses_'+b] = np.concatenate([np.concatenate([pose_buffers[j][i] for i in HISTORY]), poses[j][4*k:4*k+5]])
        metadata[b] = dict(chunk_index=k, history_buffer_indices=indices,
            history_frame_indices=[frames[i] for i in indices], current_frame_index=start+4*k,
            predicted_frame_indices=list(range(start+4*k, start+4*k+5)))
    return result, metadata


class Audit:
    def __init__(self):
        self.checks = 0; self.exact_array_checks = 0; self.problems = []; self.files = {}; self.stats = {}
    def check(self, ok, message):
        self.checks += 1
        if not bool(ok): self.problems.append(message)
    def equal(self, a, b, message):
        self.exact_array_checks += 1; self.check(identical(a, b), message)
    def near(self, a, b, message, atol=1e-14):
        self.check(np.allclose(a, b, rtol=1e-12, atol=atol, equal_nan=False), message)
    def pin(self, path, expected=None):
        path = absolute(path); key = str(path)
        if key not in self.files:
            self.files[key] = sha(path); s = path.stat(); self.stats[key] = (s.st_size, s.st_mtime_ns)
        if expected is not None: self.check(self.files[key] == expected, 'file hash: '+key)
        return self.files[key]
    def npz(self, path):
        self.pin(path)
        with np.load(path, allow_pickle=False) as z: result = {k: z[k] for k in z.files}
        for k, v in result.items(): self.check(v.dtype.kind in 'biuf' and np.isfinite(v).all(), 'finite native array: '+str(path)+':'+k)
        return result
    def artifacts(self, folder, record, required):
        rows = record['artifacts']; self.check(len(rows) == len(required) and {x['path'] for x in rows} == set(required), 'artifact inventory: '+str(folder))
        for row in rows:
            self.check(Path(row['path']).name == row['path'], 'local artifact path')
            p = folder / row['path']; self.pin(p, row['sha256']); self.check(p.stat().st_size == row['bytes'], 'artifact bytes: '+str(p))
    def sources(self, folder, run):
        manifest = run['source_manifest']; self.pin(folder/'source_manifest.json'); self.pin(folder/'source_snapshot.tar.gz')
        self.check(read(folder/'source_manifest.json') == manifest, 'source manifest mirror')
        code = {}; names = []
        with tarfile.open(folder/'source_snapshot.tar.gz', 'r:gz') as archive:
            for member in archive:
                names.append(member.name); safe = member.isfile() and not PurePosixPath(member.name).is_absolute() and '..' not in PurePosixPath(member.name).parts
                self.check(safe, 'safe regular source archive member')
                if not safe: continue
                stream = archive.extractfile(member); h = hashlib.sha256(); keep = member.name.endswith('.py') and member.name.startswith(('src/', 'scripts/')); content = []
                for block in iter(lambda: stream.read(2**20), b''):
                    h.update(block)
                    if keep: content.append(block)
                self.check(h.hexdigest() == manifest.get(member.name), 'archived source hash: '+member.name)
                if keep: code[member.name] = b''.join(content)
        self.check(len(names) == len(set(names)) and set(names) == set(manifest), 'source archive unique exact inventory')
        h = hashlib.sha256()
        for prefix in ('src/', 'scripts/'):
            for name in sorted(n for n in code if n.startswith(prefix)): h.update(name.encode()); h.update(code[name])
        self.check(h.hexdigest() == run['launch_source_digest'] == run['source_digest'], 'archived executable source digest')
        return manifest


def inspect_chunk(a, folder, case, method, k, buffers, pose_buffers, poses, start, noise, initial, masks, low, high, sigmas, zero=False):
    label = f'{case}/{method}/{k}/zero={zero}'; record = read(folder/'chunk.json'); a.pin(folder/'chunk.json')
    actual_method = 'M2' if zero or method.startswith('M2_') else method; guided = actual_method != 'M0'
    a.check(record['status'] == 'completed' and bool(record.get('finished_utc')) and record['case_id'] == case and record['seed'] == 0 and record['method'] == method and record['sampling_method'] == actual_method and record['chunk_index'] == k and record['is_zero_control'] == zero, label+': identity')
    a.check(record['guidance_views'] == [0, 1], label+': both guidance cameras')
    a.check(record['settings'] == {'guidance_steps':[30,40,45], 'step_size':.001, 'trust_ratio':.001,
        'anchor_weight':1., 'gradient_mode':'exact_current_step', 'pair_weight':0. if zero else WEIGHTS[method]}, label+': approved requested settings')
    a.artifacts(folder, record, ['inputs.npz', 'arrays.npz', 'diagnostics.json'] + (['gradient_evidence.npz'] if guided else []))
    inp = a.npz(folder/'inputs.npz'); out = a.npz(folder/'arrays.npz'); diag = read(folder/'diagnostics.json')
    a.check(set(inp) == INPUT_KEYS and set(out) == OUTPUT_KEYS, label+': exact array inventories; no future RGB input')
    a.equal(inp['initial'], initial, label+': fixed observed anchor')
    for v in (0, 1): a.equal(inp[f'mask{v}'], masks[v], label+': exact user mask '+str(v))
    a.equal(inp['raw_noise'], noise, label+': matched per-chunk noise')
    expected, metadata = expected_lineage(buffers, pose_buffers, poses, start, k)
    a.check(record['input_metadata'] == metadata, label+': declared lineage')
    for key, value in expected.items(): a.equal(inp[key], value, label+': independently reconstructed '+key)
    for b in ('a', 'b'):
        a.equal(inp['effective_poses_'+b], normalize(expected['requested_poses_'+b], low, high), label+': normalized poses '+b)
        a.equal(np.asarray(diag['effective_poses_'+b]), inp['effective_poses_'+b], label+': diagnostics pose '+b)
        for key in ('condition_'+b, 'history_'+b): a.check(inp[key].dtype == np.float32 and np.all((inp[key].view(np.uint32)&65535) == 0), label+': BF16 inputs '+key)
        for key, shape in [('latents', (3,5,4,24,40)), ('raw_vae', (3,5,3,192,320)), ('generated', (3,5,3,192,320))]: a.check(out[key+'_'+b].shape == shape and out[key+'_'+b].dtype == np.float32, label+': output shape/dtype '+key+b)
        a.equal(out['generated_'+b], np.clip(out['raw_vae_'+b]/2+.5, 0, 1), label+': exact native display mapping '+b)
        a.check(np.all((out['latents_'+b].view(np.uint32)&65535) == 0), label+': native BF16 final latent '+b)
    a.check(diag['method'] == actual_method and diag['sigmas'] == sigmas and diag['solver_advances'] == [50,50] and diag['scheduler_step_trace'] == [[{'before': i, 'after': i+1} for i in range(50)]]*2, label+': native sampler schedule')
    a.check(diag['denoiser_evaluations'] == ([56,56] if guided else [50,50]) and diag['guidance_decoder_evaluations'] == (36 if guided else 0), label+': forward/decode counters')
    a.check(diag['future_slots'] == [1,2,3,4] and diag['guidance_steps'] == [30,40,45] and diag['gradient_mode'] == 'exact_current_step' and diag['guidance_decode_policy'] == 'sequence_safe_5_frames_per_view' and diag['guidance_intensity_range'] == 'unclamped VAE output mapped by x/2+0.5', label+': loss semantics')
    a.check(diag['anchor_weight'] == (1. if guided else 0.) and diag['pair_weight'] == (0. if zero else WEIGHTS[method]) and diag['step_size'] == .001 and diag['trust_ratio'] == .001 and diag['scale_floor'] == .1, label+': objective/controller settings')
    a.check([g['step'] for g in diag['guidance_records']] == ([30,40,45] if guided else []), label+': guidance events')
    activity = []
    for g in diag['guidance_records']:
        a.check(len(g['branches']) == 2, label+': two branch records')
        for side in ('loss_before', 'loss_after'): a.check(all(math.isfinite(v) for v in g[side].values()), label+': finite '+side)
        for branch, c in enumerate(g['branches']):
            bound = .001*max(c['latent_rms'], .1); a.near(c['trust_bound'], bound, label+': trust bound')
            a.check(c['status'] in ('applied', 'skipped') and c['realized_delta_rms'] >= 0 and c['realized_delta_rms'] <= bound*(1+1e-6) and 0 <= c['fraction_latents_changed'] <= 1 and 0 <= c['backoffs'] <= 16, label+': realized correction bounds')
            a.check((c['status'] == 'applied' and c['realized_delta_rms'] > 0 and c['fraction_latents_changed'] > 0) or (c['status'] == 'skipped' and c['realized_delta_rms'] == 0 and c['fraction_latents_changed'] == 0), label+': applied/skipped consistency')
            activity.append(dict(step=g['step'], branch=branch, **{key:c.get(key) for key in ('status','reason','gradient_nonzero','realized_delta_rms','fraction_latents_changed','backoffs')}))
    gradients = a.npz(folder/'gradient_evidence.npz') if guided else {}
    a.check(set(gradients) == (GRADIENT_KEYS if guided else set()), label+': first gradient evidence inventory')
    if guided:
        for b in (0, 1):
            x = gradients[f'branch{b}_step']; a.check(x.shape == () and x.dtype.kind in 'iu' and int(x) == 30, label+': first gradient step')
            for key in ('clean_gradient','latent_gradient'):
                x = gradients[f'branch{b}_{key}']; a.check(x.shape == (1,5,4,72,40) and x.dtype == np.float32, label+': gradient shape/dtype')
    counts = dict(denoiser_forwards=112 if guided else 100, solver_advances=100, decoder_vjps=6 if guided else 0, denoiser_vjps=6 if guided else 0, guidance_per_view_decodes=36 if guided else 0)
    a.check(record['counters'] == counts, label+': actual counter record')
    return dict(record=record, inputs=inp, arrays=out, diagnostics=diag, gradients=gradients, counts=counts, activity=activity)


def first_bridge(a, current, reference, label):
    exact = reference['bridge_policy'] == 'exact'; folder = absolute(reference['directory'])
    for name, digest in reference['files'].items(): a.pin(folder/name, digest)
    old = a.npz(folder/'arrays.npz'); result = {'bridge_policy': reference['bridge_policy'], 'arrays': {k: identical(current['arrays'][k], old[k]) for k in OUTPUT_KEYS}}
    result['scientific_diagnostics_equal'] = scientific(current['diagnostics']) == scientific(read(folder/'guidance_diagnostics.json'))
    if current['gradients']:
        oldgrad = a.npz(folder/'gradient_evidence.npz'); a.check(set(oldgrad) == set(current['gradients']), label+': old gradient inventory')
        result['gradients'] = {k: identical(current['gradients'][k], oldgrad[k]) for k in oldgrad}
    result['exact_match'] = all(result['arrays'].values()) and result['scientific_diagnostics_equal'] and all(result.get('gradients', {}).values()); result['gate_passed'] = result['exact_match'] if exact else True
    if exact: a.check(result['exact_match'], label+': externally recomputed exact first bridge')
    return result


def metrics(video_a, video_b, initial, masks):
    rows = {}
    for v in (0,1):
        x=video_a[v].astype(np.float64); y=video_b[v].astype(np.float64); i=initial[v].astype(np.float64); m=masks[v].astype(bool)
        da=np.abs(x-i)[...,m].mean(axis=(1,2)); db=np.abs(y-i)[...,m].mean(axis=(1,2)); gap=np.abs(x-y)[...,m].mean(axis=(1,2))
        rows[f'external_{v}']={'Dobs':float((da[1:].mean()+db[1:].mean())/2), 'pair_gap':float(gap[1:].mean()), 'R0':float((da[0]+db[0])/2), 'per_frame_Dobs':((da+db)/2).tolist(), 'per_frame_pair_gap':gap.tolist()}
    rows['both_external_equal']={k:float(np.mean([rows[f'external_{v}'][k] for v in (0,1)])) for k in ('Dobs','pair_gap','R0')}
    return rows


def verify(args, a, report):
    import yaml, mediapy, imageio_ffmpeg
    folder=absolute(args.run); run=read(folder/'run.json'); report['run_sha256']=a.pin(folder/'run.json'); report['run_path']=str(folder.resolve())
    a.check(run['status']=='completed' and bool(run.get('finished_utc')) and run.get('sources_unchanged') is True and run.get('frozen_state_unchanged') is True, 'terminal completed run and final integrity flags')
    if a.problems: return
    preflight_path=ROOT/HERE/'submission_preflight.json'; a.pin(preflight_path,args.preflight_sha256); preflight=read(preflight_path)
    a.check(run['launch_source_digest']==preflight['source_digest'] and run['launch_config_sha256']==preflight['config_sha256'], 'independent approved launch pins')
    command=['sacct','-j',str(int(run['slurm_job_id'])),'-X','-n','-P','--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES']
    job=subprocess.run(command,capture_output=True,text=True,check=True,timeout=30); scheduler=[line.split('|') for line in job.stdout.splitlines() if line.strip()]; parent=[x for x in scheduler if x[0]==str(run['slurm_job_id'])]
    a.check(len(parent)==1 and parent[0][1]=='COMPLETED' and parent[0][2]=='0:0', 'independent terminal Slurm record'); report['slurm_accounting_raw']=job.stdout
    manifest=a.sources(folder,run); a.pin(folder/'input_manifest.json'); a.check(read(folder/'input_manifest.json')==run['specification'],'input manifest mirror')
    config_path=ROOT/'configs/milestone2/user_mask_long_video_20261130.yaml'; a.pin(config_path,preflight['config_sha256']); a.check(yaml.safe_load(config_path.read_text())==run['config'],'approved config mirror')
    protocol_path=ROOT/HERE/'protocol.json'; plan_path=ROOT/HERE/'input_plan.json'; a.pin(protocol_path,PROTOCOL_SHA); a.pin(plan_path,PLAN_SHA); protocol=read(protocol_path); plan=read(plan_path)
    for path,digest in [(str(config_path.relative_to(ROOT)),preflight['config_sha256']),(HERE+'protocol.json',PROTOCOL_SHA),(HERE+'input_plan.json',PLAN_SHA),('annotations/user_background_20261130/manifest.json',MASK_SHA)]: a.check(manifest[path]==digest,'archived independently pinned input '+path)
    a.check(run['config']['protocol_sha256']==PROTOCOL_SHA and protocol['input_plan_sha256']==PLAN_SHA and run['specification']['input_plan_sha256']==PLAN_SHA,'protocol/plan dependency pins')
    a.check(run['config']['case_ids']==list(CASES) and run['config']['methods']==list(METHODS) and run['config']['seed']==0 and run['config']['chunks']==6 and run['config']['guidance_views']==[0,1], 'prespecified scientific scope')
    a.check(run['holdout_consumed'] is False and run['observation_encodings']==0 and run['noise_draws']==10, 'no heldout/new encoding and exact noise count')
    for key,value in {'deterministic_algorithms':True,'deterministic_warn_only':False,'cudnn_deterministic':True,'cudnn_benchmark':False,'matmul_allow_tf32':False,'float32_matmul_precision':'highest','cublas_workspace_config':':4096:8'}.items(): a.check(run['numerical_backend'][key]==value,'strict backend '+key)
    frozen=plan['cases'][CASES[0]]['reference_frozen_state_sha256']; a.check(run['frozen_state_sha256']==run['frozen_state_after_sha256']==frozen,'frozen model digest')
    old_run_path=ROOT/plan['cases'][CASES[0]]['cached_inputs']['reference']/'run.json'; a.pin(old_run_path,plan['cases'][CASES[0]]['cached_inputs']['reference_run_sha256']); old_scheduler=read(old_run_path)['scheduler_config']
    a.check(run['scheduler_config']['_class_name']=='EulerDiscreteScheduler' and
        {k:v for k,v in run['scheduler_config'].items() if not k.startswith('_')} == {k:v for k,v in old_scheduler.items() if not k.startswith('_')}, 'pinned native scheduler semantics; ignore unordered internal default-key list')
    a.check(len(run['chunks'])==48 and {(x['case_id'],x['method'],x['chunk_index']) for x in run['chunks']}=={(c,m,k) for c in CASES for m in METHODS for k in range(6)}, 'complete48main chunk identities')
    a.check(set(run['controls'])==set(CASES) and set(run['rollouts'])=={c+'/'+m for c in CASES for m in METHODS}, 'complete controls/eight rollout inventory')
    stats_path=plan['cases'][CASES[0]]['normalization']['statistics_path']; a.pin(stats_path,plan['cases'][CASES[0]]['normalization']['statistics_sha256']); stats=read(ROOT/stats_path); low=np.asarray(stats['state_01'])[None]; high=np.asarray(stats['state_99'])[None]
    total={k:0 for k in COUNTS}; activities=[]; bridges={}; zeros={}; metric_rows={}; videos=[]; prior_noises=None
    mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    for case in CASES:
        item=plan['cases'][case]; start=item['start_idx']; cp=folder/case; cache=item['cached_inputs']; a.pin(cp/'inputs/inputs.npz',cache['inputs_sha256']); cached=a.npz(cp/'inputs/inputs.npz'); initial=cached['initial']; condition=cached['condition_latents']
        a.pin(cp/'inputs/provenance.json'); copied=read(cp/'inputs/provenance.json'); a.pin(ROOT/cache['inputs']/'provenance.json',cache['provenance_sha256']); original=read(ROOT/cache['inputs']/'provenance.json'); a.check(all(copied.get(k)==v for k,v in original.items()),case+': copied original provenance'); a.check(copied['observation_reencoded'] is False and copied['noise_resampled'] is False,case+': copied cache flags')
        a.equal(cached['history_latents'],np.repeat(condition[:,None],6,axis=1),case+': original six repeated histories')
        a.pin(item['annotation_path'],item['annotation_sha256']); states=np.asarray(read(ROOT/item['annotation_path'])['states'])[start:start+25]; poses=[states,np.repeat(states[:1],25,axis=0)]
        source=read(cp/'inputs/continuation_sources.json'); a.pin(cp/'inputs/continuation_sources.json'); a.pin(cp/'inputs/chunk_noises.npz',source['chunk_noises_sha256']); a.pin(cp/'requested_poses.npz',source['requested_poses_sha256'])
        requested=a.npz(cp/'requested_poses.npz'); a.check(set(requested)=={'replay','hold'},case+': requested trajectory inventory'); a.equal(requested['replay'],poses[0],case+': unchanged25recorded poses'); a.equal(requested['hold'],poses[1],case+': original hold pose repeated25')
        expected_seeds={'0':'exact historical cached noise',**{str(k):2026113000+k for k in range(1,6)}}; a.check(source['noise_seeds']==expected_seeds and source['shared_across_methods_and_branches'] is True and source['later_chunk_seed_schedule_shared_across_cases'] is True,case+': declared shared seed schedule')
        noises=a.npz(cp/'inputs/chunk_noises.npz'); a.check(set(noises)=={f'noise_{k}' for k in range(6)},case+': six noises'); a.equal(noises['noise_0'],cached['raw_noise'],case+': original noise')
        a.check(len({hashlib.sha256(x.tobytes()).hexdigest() for x in noises.values()})==6,case+': noises distinct across chunks')
        for key,x in noises.items(): a.check(x.shape==(1,5,4,72,40) and x.dtype==np.float32 and np.all((x.view(np.uint32)&65535)==0),case+': nativeBF16 noise '+key)
        if prior_noises is not None:
            for k in range(1,6): a.equal(noises[f'noise_{k}'],prior_noises[f'noise_{k}'],'same later seeds produce same noise across cases')
        prior_noises=noises; masks={}
        for v in (0,1):
            m=item['user_masks'][str(v)]; a.pin(m['mask_path'],m['mask_sha256']); masks[v]=np.load(ROOT/m['mask_path'],allow_pickle=False); a.check(masks[v].dtype==np.uint8 and masks[v].shape==(192,320) and np.isin(masks[v],[0,1]).all() and int(masks[v].sum())==m['selected_pixels'],case+': canonical user mask '+str(v))
        refmeta=read(cp/'reference.json'); a.pin(cp/'reference.json'); a.pin(cp/'reference.npz',refmeta['sha256']); reference=a.npz(cp/'reference.npz'); a.check('evaluation only' in refmeta['usage'] and 'after all model calls' in refmeta['usage'],case+': future evaluation-only declaration')
        a.check(set(reference)=={'factual_reference','initial','mask0','mask1','frame_indices','nominal_seconds'},case+': factual archive inventory'); a.equal(reference['initial'],initial,case+': factual initial'); a.equal(reference['factual_reference'][:,:5],cached['factual_reference'],case+': factual first5exactcache')
        for v in range(3):
            src=item['reference_videos'][str(v)]; a.pin(src['path'],src['sha256']); frames=mediapy.read_video(ROOT/src['path'])[start:start+25]; a.check(frames.shape==(25,192,320,3),case+':25sourceframes'); a.equal(reference['factual_reference'][v],frames.transpose(0,3,1,2).astype(np.float32)/255,case+': exact recorded future camera'+str(v))
        a.equal(reference['frame_indices'],np.arange(start,start+25),case+': factual indices'); a.equal(reference['nominal_seconds'],np.arange(25)/5.,case+': nominal timestamps')
        for v in (0,1): a.equal(reference[f'mask{v}'],masks[v],case+': factual masks')
        chunks={}; bridges[case]={}; sigmas=read(ROOT/item['first_chunk_references']['M0']['directory']/'guidance_diagnostics.json')['sigmas']
        for method in METHODS:
            buffers=[[condition.copy() for _ in range(24)] for _ in (0,1)]; pose_buffers=[[poses[j][:1].copy() for _ in range(24)] for j in (0,1)]; chunks[method]=[]
            for k in range(6):
                entry=next(x for x in run['chunks'] if (x['case_id'],x['method'],x['chunk_index'])==(case,method,k)); path=folder/entry['path']; a.check(path==cp/method/f'chunk_{k:02d}'/'chunk.json',case+': main chunk path'); a.pin(path,entry['record_sha256'])
                chunk=inspect_chunk(a,path.parent,case,method,k,buffers,pose_buffers,poses,start,noises[f'noise_{k}'],initial,masks,low,high,sigmas); chunks[method].append(chunk)
                if k==0 and method in item['first_chunk_references']:
                    bridge=first_bridge(a,chunk,item['first_chunk_references'][method],case+'/'+method); reported=run['first_chunk_bridges'][case][method]
                    a.check(all(reported.get(key)==value for key,value in bridge.items()),case+': first bridge record '+method); bridges[case][method]=bridge
                if method=='B_anchor' and k==2:
                    ctl=run['controls'][case]['zero_pair_chunk02']; zpath=folder/ctl['entry']['path']; a.check(zpath==cp/'controls/zero_pair_chunk02/chunk.json',case+': control path'); a.pin(zpath,ctl['entry']['record_sha256']); zero=inspect_chunk(a,zpath.parent,case,method,k,buffers,pose_buffers,poses,start,noises['noise_2'],initial,masks,low,high,sigmas,zero=True)
                    for family in ('inputs','arrays','gradients'):
                        a.check(set(zero[family])==set(chunk[family]),case+': zero inventory '+family)
                        for key in chunk[family]: a.equal(zero[family][key],chunk[family][key],case+': zero equals anchor '+family+':'+key)
                    a.check(scientific(zero['diagnostics'])==scientific(chunk['diagnostics']),case+': zero scientific diagnostics')
                    distinct={key:not identical(chunk['inputs'][key+'_a'],chunk['inputs'][key+'_b']) for key in ('condition','history')}; a.check(all(distinct.values()),case+': zero tests distinct branch conditions/histories')
                    active=[sum(x['branch']==b and x['status']=='applied' and x['realized_delta_rms']>0 for x in zero['activity']) for b in (0,1)]; a.check(len(zero['activity'])==6 and all(x>0 for x in active),case+': zero requested and realized active')
                    a.check(ctl['checks']['active_corrections_by_branch']==active and ctl['checks']['scheduled_corrections']==6 and ctl['checks']['passed'] is True,case+': declared zero activity')
                    zeros[case]={'distinct_branch_inputs':distinct,'applied_by_branch':active,'scheduled':6,'activity':zero['activity']}
                    for key in total: total[key]+=zero['counts'][key]
                    activities.append(dict(case_id=case,method=method,chunk_index=k,is_zero_control=True,rows=zero['activity']))
                for key in total: total[key]+=chunk['counts'][key]
                activities.append(dict(case_id=case,method=method,chunk_index=k,is_zero_control=False,rows=chunk['activity']))
                for j,b in enumerate(('a','b')): buffers[j].append(endpoint(chunk['arrays']['latents_'+b])); pose_buffers[j].append(poses[j][4*k+4:4*k+5].copy())
            entry=run['rollouts'][case+'/'+method]; path=folder/entry['path']; a.check(path==cp/method/'rollout.json',case+': rollout path'); a.pin(path,entry['record_sha256']); rr=read(path); rp=path.parent
            a.check(rr['status']=='completed' and rr['case_id']==case and rr['method']==method and rr['seed']==0 and rr['guidance_views']==[0,1] and rr['frames']==25 and rr['fps']==5 and rr['container_seconds']==5 and rr['nominal_span_seconds']==4.8 and rr['future_slots']==list(range(1,25)),case+': rollout identity/timing')
            a.artifacts(rp,rr,['rollout.npz']+[f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)]); roll=a.npz(rp/'rollout.npz'); a.check(set(roll)=={'generated_a','generated_b','initial','mask0','mask1','frame_indices','nominal_seconds'},case+': rollout inventory')
            a.equal(roll['initial'],initial,case+': rollout observed initial'); a.equal(roll['frame_indices'],np.arange(start,start+25),case+': rollout indices'); a.equal(roll['nominal_seconds'],np.arange(25)/5.,case+': rollout time')
            for v in (0,1): a.equal(roll[f'mask{v}'],masks[v],case+': rollout mask'+str(v))
            for b in ('a','b'):
                a.equal(roll['generated_'+b],stitch([x['arrays']['generated_'+b] for x in chunks[method]]),case+'/'+method+': exact first-arrival stitching '+b); a.check(len(rr['seams'][b])==5,case+': five seams')
                for k,seam in enumerate(rr['seams'][b],1):
                    prior=chunks[method][k-1]['arrays']['generated_'+b][:,-1]; dropped=chunks[method][k]['arrays']['generated_'+b][:,0]; delta=np.abs(prior.astype(np.float64)-dropped.astype(np.float64))
                    a.check(seam['earlier_chunk']==k-1 and seam['later_chunk']==k and seam['kept_overlap_source']=={'chunk_index':k-1,'slot':4} and seam['dropped_overlap_source']=={'chunk_index':k,'slot':0} and seam['exact_equal']==bool(np.array_equal(prior,dropped)),case+': seam identity')
                    a.near([seam['max_abs'],seam['mean_abs']],[delta.max(),delta.mean()],case+': seam values'); a.check(len(seam['per_view'])==3,case+': three seam views')
                    for v,sv in enumerate(seam['per_view']): a.check(sv['view']==v and sv['exact_equal']==bool(np.array_equal(prior[v],dropped[v])),case+': seam view'); a.near([sv['max_abs'],sv['mean_abs']],[delta[v].max(),delta[v].mean()],case+': perview seam')
                if not args.skip_video_decode:
                    for v in range(3):
                        vid=mediapy.read_video(rp/f'{b}_view{v}.mp4'); a.check(vid.shape==(25,192,320,3) and vid.metadata.fps==5 and vid.metadata.num_images==25,case+'/'+method+': native25frame5FPS video')
                        display=(roll['generated_'+b][v].transpose(0,2,3,1)*255).astype(np.uint8); per_frame_mae=np.abs(vid.astype(np.int16)-display.astype(np.int16)).mean(axis=(1,2,3))
                        a.check(float(per_frame_mae.max())<=DISPLAY_MAE_LIMIT_UINT8,case+'/'+method+': all decoded frames consistent with native display under prespecified lossy bound')
                        videos.append({'path':str((rp/f'{b}_view{v}.mp4').relative_to(folder)),'frames':25,'fps':vid.metadata.fps,'seconds':vid.metadata.num_images/vid.metadata.fps,'mean_absolute_compression_difference_uint8':float(per_frame_mae.mean()),'max_per_frame_mean_absolute_difference_uint8':float(per_frame_mae.max()),'per_frame_mean_absolute_difference_uint8':per_frame_mae.tolist()})
            metric_rows[case+'/'+method]=metrics(roll['generated_a'],roll['generated_b'],initial,masks)
            # Keep only one method's large arrays in memory after its stitched check.
            chunks[method]=[]
    a.check(total==COUNTS==run['counts']==run['specification']['expected_counts'],'all50pair actual counters')
    flat=[x for item in activities for x in item['rows']]
    report.update(main_pairs=48,control_pairs=2,stitched_pair_outputs=8,actual_counts=total,first_chunk_bridges=bridges,zero_controls=zeros,
        correction_activity={'scheduled':len(flat),'applied':sum(x['status']=='applied' for x in flat),'skipped':sum(x['status']=='skipped' for x in flat),'realized_nonzero':sum(x['realized_delta_rms']>0 for x in flat),'by_chunk':activities},
        metrics_float64=metric_rows,display_videos_decoded=len(videos),display_video_metadata=videos,container_duration_checked=not args.skip_video_decode,display_per_frame_mae_limit_uint8=DISPLAY_MAE_LIMIT_UINT8,
        noise_schedule_note='Saved continuation noises share seeds across methods, branches and cases; audit checks equality, not independent regeneration of CUDA RNG.',
        limitations=['Two development inputs and one seed; no action-accuracy/generalization claim.','Masks remain exact user drawings but long-horizon unaffected status is unvalidated.','Future RGB exclusion is supported by exact saved-input lineage and the archived runner; no independent model execution occurred.','MP4 content passes a conservative per-frame mean-error bound of5uint8 levels; this is lossy consistency, not exact content identity or proof distinguishing very similar methods. Native arrays determine numerical metrics.'])
    for p,stat in a.stats.items():
        s=Path(p).stat(); a.check((s.st_size,s.st_mtime_ns)==stat,'audited file stat unchanged '+p)
    a.check(sha(folder/'run.json')==report['run_sha256'] and sha(preflight_path)==args.preflight_sha256,'terminal run/approved launch records unchanged')


def self_test():
    """Small known-fault controls for the independent array reconstruction logic."""
    checks=[]; cond=np.zeros((1,4,6,2),np.float32); poses=[np.arange(25*7,dtype=np.float64).reshape(25,7),np.zeros((25,7),np.float64)]
    buffers=[[cond.copy() for _ in range(24)]+[cond+1+j,cond+3+j] for j in (0,1)]; pb=[[poses[j][:1].copy() for _ in range(24)]+[poses[j][4:5],poses[j][8:9]] for j in (0,1)]
    expected,metadata=expected_lineage(buffers,pb,poses,6,2); checks.append(metadata['a']['history_frame_indices']==[6,6,6,6,6,10])
    checks.append(not identical(expected['condition_a'],expected['condition_b'])); checks.append(not identical(expected['history_a'],expected['history_b']))
    altered=copy.deepcopy(expected); altered['history_b']=altered['history_a'].copy(); checks.append(not identical(altered['history_b'],expected['history_b']))
    altered=expected['requested_poses_a'].copy(); altered[-1,0]+=1; checks.append(not identical(altered,expected['requested_poses_a']))
    cs=[np.arange(15,dtype=np.float32).reshape(3,5,1,1,1)+100*k for k in range(6)]; s=stitch(cs); checks.append(s.shape==(3,25,1,1,1) and identical(s[:,:5],cs[0]) and identical(s[:,-1],cs[-1][:,-1])); checks.append(not identical(s,np.concatenate([x[:,:4] for x in cs]+[cs[-1][:,-1:]],axis=1)))
    bad=s.copy(); bad[:,-1]+=1; checks.append(not identical(s,bad)); mask=np.ones((3,3),np.uint8); bad=mask.copy(); bad[1,1]=0; checks.append(not identical(mask,bad))
    raw=np.array([-2.,0.,2.],np.float32); checks.append(identical(np.clip(raw/2+.5,0,1),np.array([0.,.5,1.],np.float32))); checks.append(not identical(np.clip(raw/2+.5,0,1),np.array([0.,.6,1.],np.float32)))
    a=Audit(); a.equal(np.zeros(1,np.float32),np.ones(1,np.float32),'known fault'); checks.append(a.problems==['known fault'])
    checks.append(float(np.abs(np.zeros((2,3,3,3),np.int16)-255).mean(axis=(1,2,3)).max())>DISPLAY_MAE_LIMIT_UINT8)
    checks.append(float(np.abs(np.zeros((2,3,3,3),np.int16)-1).mean(axis=(1,2,3)).max())<=DISPLAY_MAE_LIMIT_UINT8)
    if not all(checks): raise AssertionError('Independent verifier fixture failed')
    return {'status':'passed','checks':len(checks),'scope':'Synthetic lineage, branch-swap, pose-offset, first-arrival stitching, last-frame omission/corruption, mask mutation and raw-to-clamp faults; not an end-to-end real-run audit.'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run'); p.add_argument('--output'); p.add_argument('--preflight-sha256'); p.add_argument('--skip-video-decode',action='store_true'); p.add_argument('--self-test',action='store_true'); args=p.parse_args()
    if args.self_test: print(json.dumps(self_test(),indent=2)); return
    if not all((args.run,args.output,args.preflight_sha256)): p.error('--run, --output and independently approved --preflight-sha256 required')
    out=absolute(args.output)
    if out.exists(): raise FileExistsError('Preserve existing audit: '+str(out))
    a=Audit(); report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'kind':'independent_two_case_user_mask_long_rollout_audit','new_model_or_gpu_calls':0,'synthetic_self_test':self_test()}
    try: verify(args,a,report)
    except Exception as error: a.problems.append(repr(error)); report['exception_traceback']=traceback.format_exc()
    report.update(status='passed' if not a.problems else 'failed',checks=a.checks,exact_array_checks=a.exact_array_checks,problems=a.problems,artifact_hashes=a.files,script_sha256=sha(__file__))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps({k:report[k] for k in ('status','checks','exact_array_checks','problems')},indent=2)); raise SystemExit(0 if not a.problems else 1)


if __name__=='__main__': main()
