#!/usr/bin/env python3
"""Independent CPU audit of the prespecified six-chunk November30 rollout.

Imports no production sampler, continuation helper, or measurement code. Does
not run a model. Requires a final completed run; Slurm terminal state is checked
separately by the caller. All plots/claims must retain this single-input scope.
"""
from pathlib import Path,PurePosixPath
import argparse,copy,datetime,hashlib,json,math,tarfile
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
METHODS=('M0','B_anchor','M2')
PROTOCOL='docs/environment/long_rollout_20261130/protocol.json'
PROTOCOL_SHA='9a5929023281c936cf2950310f463cf1786637ebcd5e5880d8c0e2c929fd6903'
CONFIG='configs/milestone2/long_rollout_20261130.yaml'
APPROVED_SOURCE='5a7912fa426739de9c2ca6615b6d5d40dbe44731a9ddc1bdb6c50e4b50dfa642'
APPROVED_CONFIG='6357c1fd07938eced4fe1497a642505abc518cfd05b1365969e6886929966bfd'
PREFLIGHT='docs/environment/long_rollout_20261130/submission_preflight.json'
PREFLIGHT_SHA='bc119d91b42db47fc07108480f5192a8282e60cb598a9de3766d26961544086c'
CASE='official_899_start8'
HISTORY=(0,0,-8,-6,-4,-2)
REFERENCE='strict_pilot_e345fbd3e50a20b3d9c4'
REFERENCE_SHA='551ab042b5df4e51352d9c835b2390bcebd92b2dd2ee2d4d80281cf3c049b8ca'
INPUT_SHA='203228a92525ff37b8318fa381a62390f1b65455299f15e41a75f9d80bc09ec8'
ANNOTATION=ROOT/'third_party/Ctrl-World/dataset_example/droid_subset/annotation/val/899.json'
ANNOTATION_SHA='cc7bf532144fa40492eae9e44e919290ea45fc57283304f0c5d58689785e700c'
STATISTICS=ROOT/'third_party/Ctrl-World/dataset_meta_info/droid/stat.json'
STATISTICS_SHA='1e6fa202c87d6295f8b988dfd2764dec88796c910846cecdf684670fb818f208'
FROZEN='4b8600e12583de12b93c12ca4be8f3b795c1e1b462d28bef70e56c49c1f1c5bf'
OUTPUT_KEYS={'generated_a','generated_b','raw_vae_a','raw_vae_b','latents_a','latents_b'}
INPUT_KEYS={'condition_a','condition_b','history_a','history_b','requested_poses_a','requested_poses_b','effective_poses_a','effective_poses_b','raw_noise','initial','mask'}

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def ah(a):return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def arrays(p):
 with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def endpoint(x):return np.concatenate([x[v,-1] for v in range(3)],axis=1)[None]
def normalize(x,lo,hi):return np.clip(2*(x-lo)/(hi-lo+1e-8)-1,-1,1)
def clean_diagnostics(d):
 d=copy.deepcopy(d)
 for k in ('method','denoising_seconds'):d.pop(k,None)
 return d

class Audit:
 def __init__(self):self.checks=0;self.exact_array_checks=0;self.problems=[];self.files={}
 def check(self,ok,name):
  self.checks+=1
  if not bool(ok):self.problems.append(name)
 def equal(self,a,b,name):
  self.exact_array_checks+=1
  self.check(a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes(),name)
 def near(self,a,b,name,rtol=2e-6,atol=2e-9):self.check(np.allclose(a,b,rtol=rtol,atol=atol,equal_nan=False),name)
 def npz(self,p):
  d=arrays(p);self.files[str(p)]=sha(p)
  for k,a in d.items():self.check(a.dtype.kind in 'biuf' and np.isfinite(a).all(),str(p)+':finite:'+k)
  return d
 def manifest(self,folder,record,required):
  artifacts=record['artifacts']
  if isinstance(artifacts,list):artifacts={m['path']:m for m in artifacts}
  byname={Path(k).name:(k,v) for k,v in artifacts.items()}
  self.check(len(byname)==len(artifacts) and set(byname)==set(required),str(folder)+':exact artifact manifest inventory')
  for name in required:
   self.check(name in byname,str(folder)+':recorded:'+name)
   if name not in byname:continue
   key,meta=byname[name];p=folder/name;digest=meta if isinstance(meta,str) else meta['sha256']
   self.check(sha(p)==digest,str(p)+':file_sha');self.files[str(p)]=digest
   if isinstance(meta,dict) and 'bytes' in meta:self.check(p.stat().st_size==meta['bytes'],str(p)+':bytes')
 def source(self,folder,r):
  manifest=r['source_manifest'];self.check(read(folder/'source_manifest.json')==manifest,'source manifest mirror')
  with tarfile.open(folder/'source_snapshot.tar.gz','r:gz') as t:
   members=t.getmembers();names=[m.name for m in members];self.check(len(names)==len(set(names)),'source archive unique names');self.check(all(m.isfile() and not PurePosixPath(m.name).is_absolute() and '..' not in PurePosixPath(m.name).parts for m in members),'source archive regular safe files');files={m.name:t.extractfile(m).read() for m in members if m.isfile()}
  self.check(set(files)==set(manifest),'source archive exact inventory')
  for name,digest in manifest.items():self.check(name in files and hashlib.sha256(files[name]).hexdigest()==digest,'archived source:'+name)
  h=hashlib.sha256()
  for prefix in ('src/','scripts/'):
   for name in sorted(n for n in files if n.startswith(prefix) and n.endswith('.py')):h.update(name.encode());h.update(files[name])
  self.check(h.hexdigest()==r['launch_source_digest'],'archived executable source digest')
  self.files[str(folder/'source_snapshot.tar.gz')]=sha(folder/'source_snapshot.tar.gz')
  return files

def correction_activity(diag):
 """Report requested objective separately from realized native update activity."""
 rows=[{'step':g['step'],'branch':j,'status':c['status'],'reason':c.get('reason'),
        'gradient_nonzero':c['gradient_nonzero'],'realized_delta_rms':c['realized_delta_rms'],
        'fraction_latents_changed':c['fraction_latents_changed'],'backoffs':c['backoffs']}
       for g in diag['guidance_records'] for j,c in enumerate(g['branches'])]
 skipped={}
 for row in rows:
  if row['status']=='skipped':skipped[row['reason'] or 'unspecified']=skipped.get(row['reason'] or 'unspecified',0)+1
 nonzero=sum(row['realized_delta_rms']>0 for row in rows)
 return {'requested_objective_active':diag['step_size']>0 and diag['trust_ratio']>0 and (diag['anchor_weight']>0 or diag['pair_weight']>0),
         'branch_correction_records':len(rows),'applied_status_count':sum(row['status']=='applied' for row in rows),
         'skipped_status_count':sum(row['status']=='skipped' for row in rows),'realized_nonzero_count':nonzero,
         'realized_zero_count':len(rows)-nonzero,'all_realized_nonzero':bool(rows) and nonzero==len(rows),
         'skip_reasons':skipped,'rows':rows}

def pixel_metrics(a,b,initial,mask):
 # [T,C,H,W], first stitched slot excluded from every future metric.
 a=a.astype(np.float64);b=b.astype(np.float64);initial=initial.astype(np.float64)
 mask=mask.astype(bool);drifta=np.abs(a-initial)[...,mask].mean(axis=(1,2));driftb=np.abs(b-initial)[...,mask].mean(axis=(1,2));gap=np.abs(a-b)[...,mask].mean(axis=(1,2))
 return {'background_drift_a':float(drifta[1:].mean()),'background_drift_b':float(driftb[1:].mean()),'background_drift_mean':float((drifta[1:].mean()+driftb[1:].mean())/2),'pair_background_difference':float(gap[1:].mean()),'mask_coverage':float(mask.mean()),'per_frame_drift_a':drifta.tolist(),'per_frame_drift_b':driftb.tolist(),'per_frame_drift_mean':((drifta+driftb)/2).tolist(),'per_frame_pair_difference':gap.tolist()}

def inspect_chunk(a,folder,method,index,condition_buffers,pose_buffers,noise,poses,initial,mask,lo,hi,zero=False):
 label=('zero' if zero else method)+':'+str(index);record=read(folder/'chunk.json')
 a.check(record['status']=='completed' and record['method']==method and record['chunk_index']==index and record['is_zero_control']==zero and record['selected_view']==1,label+':identity/completed');required=['inputs.npz','arrays.npz','diagnostics.json']
 if method!='M0':required.append('gradient_evidence.npz')
 a.manifest(folder,record,required)
 inp=a.npz(folder/'inputs.npz');out=a.npz(folder/'arrays.npz');a.check(set(inp)==INPUT_KEYS,label+':input inventory');a.check(set(out)==OUTPUT_KEYS,label+':output inventory')
 a.equal(inp['initial'],initial,label+':fixed original RGB');a.equal(inp['mask'],mask,label+':fixed original mask');a.equal(inp['raw_noise'],noise,label+':matched chunk noise')
 for j,b in enumerate(('a','b')):
  expected_condition=condition_buffers[j][-1];expected_history=np.concatenate([condition_buffers[j][h] for h in HISTORY],axis=0)[None]
  expected_poses=np.concatenate([np.concatenate([pose_buffers[j][h] for h in HISTORY],axis=0),poses[j][4*index:4*index+5]],axis=0)
  buffer_frames=[8]*24+[8+4*(k+1) for k in range(index)];buffer_indices=[h if h>=0 else 24+index+h for h in HISTORY]
  expected_metadata={'chunk_index':index,'history_buffer_indices':buffer_indices,'history_frame_indices':[buffer_frames[h] for h in buffer_indices],'current_frame_index':8+4*index,'predicted_frame_indices':list(range(8+4*index,13+4*index))}
  a.check(record['input_metadata'][b]==expected_metadata,label+':declared input lineage '+b)
  a.equal(inp['condition_'+b],expected_condition,label+':endpoint lineage '+b);a.equal(inp['history_'+b],expected_history,label+':history lineage '+b);a.equal(inp['requested_poses_'+b],expected_poses,label+':pose lineage '+b)
  a.equal(inp['effective_poses_'+b],normalize(expected_poses,lo,hi),label+':native action normalization '+b)
  for key in ('condition_'+b,'history_'+b):a.check(inp[key].dtype==np.float32 and np.all((inp[key].view(np.uint32)&65535)==0),label+':native BF16 representable '+key)
  for k,shape in [('latents',(3,5,4,24,40)),('raw_vae',(3,5,3,192,320)),('generated',(3,5,3,192,320))]:a.check(out[k+'_'+b].shape==shape and out[k+'_'+b].dtype==np.float32,label+':'+k+' shape/dtype '+b)
  a.equal(out['generated_'+b],np.clip(out['raw_vae_'+b]/2+.5,0,1),label+':display mapping '+b)
 diag=read(folder/'diagnostics.json');guided=method!='M0';a.check(diag['method']==method,label+':method');
 for b in ('a','b'):a.equal(np.asarray(diag['effective_poses_'+b]),inp['effective_poses_'+b],label+':diagnostic actions '+b)
 a.check(diag['sigmas']==read(ROOT/'results/milestone2'/REFERENCE/f'{CASE}_seed0_{method}'/'guidance_diagnostics.json')['sigmas'],label+':native sigma schedule');a.check(diag['future_slots']==[1,2,3,4] and diag['guidance_intensity_range']=='unclamped VAE output mapped by x/2+0.5' and diag['guidance_decode_policy']=='sequence_safe_5_frames_per_view',label+':native loss/decode semantics');a.check(diag['method']==method,label+':method');a.check(diag['gradient_mode']=='exact_current_step',label+':full mode');a.check(diag['guidance_steps']==[30,40,45],label+':schedule');a.check(diag['solver_advances']==[50,50],label+':100 solver advances');a.check(diag['denoiser_evaluations']==([56,56] if guided else [50,50]),label+':denoiser forwards');a.check(diag['guidance_decoder_evaluations']==(18 if guided else 0),label+':guidance decodes')
 a.check(diag['anchor_weight']==(1 if guided else 0) and diag['pair_weight']==(1 if method=='M2' and not zero else 0),label+':objective weights')
 for key in ('step_size','trust_ratio'):a.check(diag[key]==.001,label+':'+key)
 for trace in diag['scheduler_step_trace']:a.check(trace==[{'before':k,'after':k+1} for k in range(50)],label+':native solver trace')
 a.check([r['step'] for r in diag['guidance_records']]==([30,40,45] if guided else []),label+':guidance events')
 for g in diag['guidance_records']:
  a.check(len(g['branches'])==2,label+':two branch correction records')
  for j,correction in enumerate(g['branches']):
   a.check(correction['status'] in ('applied','skipped'),label+':valid correction status');a.check(correction['realized_delta_rms']>=0,label+':nonnegative realized RMS');a.check((correction['status']=='applied' and correction['realized_delta_rms']>0 and correction['fraction_latents_changed']>0) or (correction['status']=='skipped' and correction['realized_delta_rms']==0 and correction['fraction_latents_changed']==0),label+':status and realized update consistent')
   bound=.001*max(correction['latent_rms'],.1);a.near(correction['trust_bound'],bound,label+':trust bound',atol=1e-12);a.check(correction['realized_delta_rms']<=bound*(1+1e-6),label+':realized trust');a.check(0<=correction['backoffs']<=16 and 0<=correction['fraction_latents_changed']<=1,label+':backoff/change range')
  for side in ('loss_before','loss_after'):a.check(all(math.isfinite(v) for v in g[side].values()),label+':finite losses')
 grad=a.npz(folder/'gradient_evidence.npz') if guided else {}
 if guided:a.check(set(grad)=={f'branch{j}_{key}' for j in (0,1) for key in ('step','latent_gradient','clean_gradient')},label+':complete gradient evidence inventory')
 for j in (0,1):
  if guided:
   a.check(grad[f'branch{j}_step'].shape==() and grad[f'branch{j}_step'].dtype.kind in 'iu' and int(grad[f'branch{j}_step'])==30,label+':first gradient step')
   for key in ('latent_gradient','clean_gradient'):a.check(grad[f'branch{j}_{key}'].shape==(1,5,4,72,40) and grad[f'branch{j}_{key}'].dtype==np.float32,label+':native widened gradient shape/dtype '+key)
 return {'record':record,'inputs':inp,'arrays':out,'diagnostics':diag,'gradient':grad}

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True);parser.add_argument('--output',required=True);parser.add_argument('--skip-video-decode',action='store_true');args=parser.parse_args()
 folder=Path(args.run);folder=folder if folder.is_absolute() else ROOT/folder;output=Path(args.output);output=output if output.is_absolute() else ROOT/output
 a=Audit();r=read(folder/'run.json');report={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run_id':folder.name,'run_sha256':sha(folder/'run.json'),'scope':'One original development case/seed; six autoregressive chunks, three methods; no action accuracy or general efficacy claim.','new_model_or_gpu_calls':0}
 if not (r.get('status')=='completed' and r.get('finished_utc') and r.get('sources_unchanged') is True and r.get('frozen_state_unchanged') is True):raise RuntimeError('Run has not passed its final terminal preservation checkpoint')
 preflight=read(ROOT/PREFLIGHT);a.check(sha(ROOT/PREFLIGHT)==PREFLIGHT_SHA,'independently approved preflight hash');a.check(r['launch_source_digest']==preflight['source_digest']==APPROVED_SOURCE,'independently approved source pin');a.check(r['launch_config_sha256']==preflight['config_sha256']==APPROVED_CONFIG,'independently approved config pin');report['approved_launch']={'source_digest':APPROVED_SOURCE,'config_sha256':APPROVED_CONFIG,'preflight_sha256':PREFLIGHT_SHA}
 a.check(r['frozen_state_sha256']==r['frozen_state_after_sha256']==FROZEN,'pinned unchanged model');a.check(r['holdout_consumed'] is False,'no holdout');a.check(r['observation_encodings']==0,'zero observed encoding');a.check(r['noise_draws']==5,'five new chunk noise draws');archived=a.source(folder,r);a.check(read(folder/'summary.json')==r,'final summary mirror');a.check(read(folder/'input_manifest.json')==r['specification'],'input specification mirror')
 import yaml
 config=yaml.safe_load(archived[CONFIG]);protocol=json.loads(archived[PROTOCOL]);a.check(config==r['config'],'archived config equals executed config');a.check(hashlib.sha256(archived[CONFIG]).hexdigest()==r['launch_config_sha256'],'launch config hash');a.check(hashlib.sha256(archived[PROTOCOL]).hexdigest()==config['protocol_sha256']==PROTOCOL_SHA,'fixed prespecified protocol')
 for key,value in {'case_id':CASE,'seed':0,'chunks':6,'methods':list(METHODS),'zero_pair_control_chunk':2,'noise_seed_base':2026113000,'numerical_mode':'strict_deterministic','network_precision':'native_bfloat16','split':'dev','phase2_gpu_hours_cap':14.,'gpu_walltime_hours':.5}.items():a.check(config[key]==value,'pinned config '+key)
 for key,value in {'deterministic_algorithms':True,'deterministic_warn_only':False,'cudnn_deterministic':True,'cudnn_benchmark':False,'matmul_allow_tf32':False,'float32_matmul_precision':'highest','cublas_workspace_config':':4096:8'}.items():a.check(r['numerical_backend'][key]==value,'strict numerical backend '+key)
 a.check(r['specification']['first_chunk_references']==protocol['first_chunk_references'],'pinned first-chunk reference manifest')
 for method,refmeta in protocol['first_chunk_references'].items():
  for name,digest in refmeta['files'].items():a.check(sha(ROOT/refmeta['directory']/name)==digest,'historical reference file '+method+':'+name)
 for name,key in [('requested_poses.npz','requested_poses_sha256'),('reference.npz','reference_sha256'),('inputs/chunk_noises.npz','chunk_noises_sha256')]:a.check(sha(folder/name)==r[key],'top-level input hash '+name)
 reference=ROOT/'results/milestone2'/REFERENCE;a.check(sha(reference/'run.json')==REFERENCE_SHA,'pinned strict first-chunk reference');a.check(sha(ANNOTATION)==ANNOTATION_SHA and sha(STATISTICS)==STATISTICS_SHA,'pinned action sources');a.check(sha(folder/'inputs/inputs.npz')==INPUT_SHA,'exact original cache copy')
 cached=a.npz(folder/'inputs/inputs.npz');noises=a.npz(folder/'inputs/chunk_noises.npz');requested=a.npz(folder/'requested_poses.npz');ref=a.npz(folder/'reference.npz');initial=cached['initial'];mask=cached['mask'];condition=cached['condition_latents'];states=np.asarray(read(ANNOTATION)['states'])[8:33];poses=[states,np.repeat(states[:1],25,axis=0)];stats=read(STATISTICS);lo=np.asarray(stats['state_01'])[None];hi=np.asarray(stats['state_99'])[None]
 a.equal(requested['replay'],poses[0],'25 exact recorded states');a.equal(requested['hold'],poses[1],'25 fixed original hold states');a.equal(ref['initial'],initial,'reference original RGB');a.equal(ref['mask'],mask,'reference original mask');a.equal(ref['factual_reference'][:,0],initial,'factual initial equality');a.check(ref['factual_reference'].shape==(3,25,3,192,320),'reference 25frames');a.check(np.array_equal(ref['frame_indices'],np.arange(8,33)),'reference indices8..32');a.near(ref['nominal_seconds'],np.arange(25)/5,'nominal time indices',atol=1e-12)
 a.check(set(noises)=={f'noise_{k}' for k in range(6)},'six saved noises');a.equal(noises['noise_0'],cached['raw_noise'],'cached chunk0noise');a.check(len({ah(n) for n in noises.values()})==6,'different noises across chunks')
 for n in noises.values():a.check(n.shape==(1,5,4,72,40) and n.dtype==np.float32,'noise native widened shape/dtype');a.check(np.all((n.view(np.uint32)&65535)==0),'noise exactly BF16 representable')
 a.equal(ref['factual_reference'][:,:5],cached['factual_reference'],'factual first5 exact old cache');a.check(r['reference_usage']=='Evaluation only; loaded after all model predictions; no encoding or feedback.','factual evaluation-only declaration')
 import mediapy,imageio_ffmpeg
 mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
 for camera in range(3):
  src=r['specification']['reference_videos'][str(camera)];a.check(sha(ROOT/src['path'])==src['sha256'],'factual source video hash:'+str(camera));frames=mediapy.read_video(ROOT/src['path'])[8:33];expected=frames.transpose(0,3,1,2).astype(np.float32)/255.;a.equal(ref['factual_reference'][camera],expected,'source decoded factual frames:'+str(camera))
 a.check(len(r['chunks'])==18,'18 main chunk records');a.check({(q['method'],q['chunk_index']) for q in r['chunks']}=={(m,k) for m in METHODS for k in range(6)},'complete method/chunk matrix');chunks={};saved_inputs={};first_checks=0
 for method in METHODS:
  buffers=[[condition.copy() for _ in range(24)] for _ in (0,1)];posebuf=[[poses[j][:1].copy() for _ in range(24)] for j in (0,1)];chunks[method]=[]
  for k in range(6):
   row=next(q for q in r['chunks'] if q['method']==method and q['chunk_index']==k);path=(folder/row['path']).parent;a.check(sha(path/'chunk.json')==row['record_sha256'],method+':chunk record hash:'+str(k));a.files[str(path/'chunk.json')]=row['record_sha256'];saved_inputs[(method,k)]=(copy.deepcopy(buffers),copy.deepcopy(posebuf));chunk=inspect_chunk(a,path,method,k,buffers,posebuf,noises[f'noise_{k}'],poses,initial,mask,lo,hi);chunks[method].append(chunk)
   if k==0:
    old=a.npz(reference/f'{CASE}_seed0_{method}'/'arrays.npz');a.check(clean_diagnostics(chunk['diagnostics'])==clean_diagnostics(read(reference/f'{CASE}_seed0_{method}'/'guidance_diagnostics.json')),'historical first scientific diagnostics:'+method)
    for key in OUTPUT_KEYS:a.equal(chunk['arrays'][key],old[key],'historical first chunk:'+method+':'+key);first_checks+=1
    if method!='M0':
     oldgrad=a.npz(reference/f'{CASE}_seed0_{method}'/'gradient_evidence.npz');a.check(set(oldgrad)==set(chunk['gradient']),'historical gradient inventory:'+method)
     for key in oldgrad:a.equal(chunk['gradient'][key],oldgrad[key],'historical first gradient:'+method+':'+key);first_checks+=1
   for j,b in enumerate(('a','b')):buffers[j].append(endpoint(chunk['arrays']['latents_'+b]));posebuf[j].append(poses[j][4*k+4:4*k+5].copy())
 report['first_chunk_exact_array_checks']=first_checks
 controlrow=r['controls']['zero_pair_chunk02']['entry'];controlpath=(folder/controlrow['path']).parent;a.check(sha(controlpath/'chunk.json')==controlrow['record_sha256'],'zero control record hash');a.files[str(controlpath/'chunk.json')]=controlrow['record_sha256'];buffers,posebuf=saved_inputs[('B_anchor',2)];zero=inspect_chunk(a,controlpath,'M2',2,buffers,posebuf,noises['noise_2'],poses,initial,mask,lo,hi,zero=True);anchor=chunks['B_anchor'][2]
 for family in ('inputs','arrays','gradient'):
  a.check(set(zero[family])==set(anchor[family]),'zero control inventory:'+family)
  for key in anchor[family]:a.equal(zero[family][key],anchor[family][key],'active zero equals anchor:'+family+':'+key)
 a.check(clean_diagnostics(zero['diagnostics'])==clean_diagnostics(anchor['diagnostics']),'zero active scientific diagnostics exact');a.check(not np.array_equal(anchor['inputs']['condition_a'],anchor['inputs']['condition_b']),'zero control conditions actually differ');a.check(not np.array_equal(anchor['inputs']['history_a'],anchor['inputs']['history_b']),'zero control histories actually differ');report['zero_control_branch_conditions_distinct']=not np.array_equal(anchor['inputs']['condition_a'],anchor['inputs']['condition_b']);report['zero_control_branch_histories_distinct']=not np.array_equal(anchor['inputs']['history_a'],anchor['inputs']['history_b'])
 allchunks=[q for values in chunks.values() for q in values]+[zero];counts={'denoiser_forwards':sum(sum(q['diagnostics']['denoiser_evaluations']) for q in allchunks),'solver_advances':sum(sum(q['diagnostics']['solver_advances']) for q in allchunks),'decoder_vjps':sum(2*len(q['diagnostics']['guidance_records']) for q in allchunks),'denoiser_vjps':sum(2*len(q['diagnostics']['guidance_records']) for q in allchunks)};a.check(counts==r['specification']['expected_counts']=={'denoiser_forwards':2056,'solver_advances':1900,'decoder_vjps':78,'denoiser_vjps':78},'total actual core counts');report['actual_counts']=counts
 activity_rows=[{'method':q['record']['method'],'chunk_index':q['record']['chunk_index'],'is_zero_control':q['record']['is_zero_control'],**correction_activity(q['diagnostics'])} for q in allchunks];report['correction_activity']={'by_chunk':activity_rows,'total_branch_correction_records':sum(x['branch_correction_records'] for x in activity_rows),'applied_status_count':sum(x['applied_status_count'] for x in activity_rows),'skipped_status_count':sum(x['skipped_status_count'] for x in activity_rows),'realized_nonzero_count':sum(x['realized_nonzero_count'] for x in activity_rows),'zero_pair_control':correction_activity(zero['diagnostics']),'meaning':'Positive objective weights/strength establish requested active guidance; realized nonzero and skipped counts separately describe actual BF16 corrections. Valid skips remain included.'}
 rollouts={};seams={};video_count=0;video_metadata=[]
 for method in METHODS:
  entry=r['rollouts'][method];rp=folder/entry['path'];rp=rp.parent if rp.name=='rollout.json' else rp;rr=read(rp/'rollout.json');a.check(rr['status']=='completed' and rr['method']==method and rr['frames']==25 and rr['fps']==5 and rr['container_seconds']==5 and rr['nominal_span_seconds']==4.8 and rr['selected_view']==1,'rollout declared identity/timing:'+method);a.check(sha(rp/'rollout.json')==entry['record_sha256'],'rollout record hash:'+method);a.files[str(rp/'rollout.json')]=entry['record_sha256'];a.manifest(rp,rr,['rollout.npz']+[f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)]);ra=a.npz(rp/'rollout.npz');a.equal(ra['initial'],initial,'stitched initial:'+method);a.equal(ra['mask'],mask,'stitched mask:'+method);a.check(np.array_equal(ra['frame_indices'],np.arange(8,33)),'stitched indices:'+method);a.near(ra['nominal_seconds'],np.arange(25)/5,'stitched nominal timeline:'+method,atol=1e-12)
  seams[method]=[]
  for b in ('a','b'):
   a.check(len(rr['seams'][b])==5,'five seam records:'+method+':'+b)
   expected=np.concatenate([q['arrays']['generated_'+b] if k==0 else q['arrays']['generated_'+b][:,1:] for k,q in enumerate(chunks[method])],axis=1);a.equal(ra['generated_'+b],expected,'exact first-arrival stitching:'+method+':'+b);a.check(expected.shape==(3,25,3,192,320),'25frame stitched shape:'+method+':'+b)
   for k in range(1,6):
    previous=chunks[method][k-1]['arrays']['generated_'+b][:,-1].astype(np.float64);discarded=chunks[method][k]['arrays']['generated_'+b][:,0].astype(np.float64);diff=np.abs(previous-discarded);declared=rr['seams'][b][k-1];a.check(declared['earlier_chunk']==k-1 and declared['later_chunk']==k and declared['kept_overlap_source']=={'chunk_index':k-1,'slot':4} and declared['dropped_overlap_source']=={'chunk_index':k,'slot':0},'seam source bookkeeping:'+method+':'+b+':'+str(k));a.check(declared['exact_equal']==bool(np.array_equal(previous,discarded)),'seam exact equality');a.near([declared['max_abs'],declared['mean_abs']],[float(diff.max()),float(diff.mean())],'seam full-image metrics',rtol=1e-12,atol=1e-15)
    a.check(len(declared['per_view'])==3,'three seam views')
    for v,viewmeta in enumerate(declared['per_view']):a.check(viewmeta['view']==v and viewmeta['exact_equal']==bool(np.array_equal(previous[v],discarded[v])),'seam view identity/equality');a.near([viewmeta['max_abs'],viewmeta['mean_abs']],[float(diff[v].max()),float(diff[v].mean())],'seam view metrics',rtol=1e-12,atol=1e-15)
    seams[method].append({'branch':b,'chunk_index':k,'frame_index':8+4*k,'full_image_l1_by_view':diff.mean(axis=(1,2,3)).tolist(),'selected_mask_l1':float(diff[1][:,mask.astype(bool)].mean()),'max_abs':float(diff.max()),'previous_retained_next_current_discarded':True})
  rollouts[method]=pixel_metrics(ra['generated_a'][1],ra['generated_b'][1],initial[1],mask)
  a.check(len(rr['metrics_per_frame'])==25,'25perframe metric rows:'+method)
  for t,row in enumerate(rr['metrics_per_frame']):
   a.check(row['slot']==t and row['frame_index']==t+8 and row['nominal_seconds']==t/5.,'perframe metric indexing:'+method+':'+str(t));a.near([row['anchor_a'],row['anchor_b'],row['pair_gap']],[rollouts[method]['per_frame_drift_a'][t],rollouts[method]['per_frame_drift_b'][t],rollouts[method]['per_frame_pair_difference'][t]],'perframe float64 metrics:'+method+':'+str(t),rtol=1e-12,atol=1e-15)
  if not args.skip_video_decode:
   import mediapy,imageio_ffmpeg
   mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
   for b in ('a','b'):
    for v in range(3):
     vid=mediapy.read_video(rp/f'{b}_view{v}.mp4');a.check(vid.shape==(25,192,320,3),'display video25frames:'+method+':'+b+':'+str(v));a.check(vid.metadata.fps==5 and vid.metadata.num_images==25,'display 5fps/25frames:'+method+':'+b+':'+str(v));video_metadata.append({'path':str((rp/f'{b}_view{v}.mp4').relative_to(folder)),'frames':vid.metadata.num_images,'fps':vid.metadata.fps,'duration_seconds':vid.metadata.num_images/vid.metadata.fps,'mean_abs_uint8_compression_difference':float(np.abs(vid.astype(np.int16)-(ra['generated_'+b][v].transpose(0,2,3,1)*255).astype(np.uint8).astype(np.int16)).mean())});video_count+=1
 report.update(recomputed_metrics_float64=rollouts,recomputed_seams_float64=seams,display_videos_decoded=video_count,display_video_metadata=video_metadata,container_duration_checked=not args.skip_video_decode,main_pairs=18,active_zero_control_pairs=1,chunks_per_method=6,frames_per_stitched_video=25,container_duration_seconds=5,nominal_first_last_span_seconds=4.8,physical_timestamps_validated=False,fixed_mask_longer_horizon_validated=False,notes=['Original requested poses retained, including roll wrap at13→14 and gripper changes from27.','First-arrival stitch keeps original chunk endpoint and drops each later regenerated current-slot image; seam discrepancies remain separate.','All masks/references remain the original observation; factual future images are evaluation only.','All methods share original cached inputs and per-chunk noise; subsequent generated conditioning naturally differs.'])
 for path,digest in a.files.items():a.check(sha(path)==digest,'artifact unchanged through audit:'+path)
 a.check(sha(ROOT/PREFLIGHT)==PREFLIGHT_SHA,'approved preflight unchanged through audit')
 a.check(sha(folder/'run.json')==report['run_sha256'],'terminal run record unchanged through audit')
 report.update(status='passed' if not a.problems else 'failed',checks=a.checks,exact_array_checks=a.exact_array_checks,problems=a.problems,artifact_hashes=a.files,script_sha256=sha(Path(__file__)))
 output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('artifact_hashes','recomputed_seams_float64','recomputed_metrics_float64')},indent=2));raise SystemExit(0 if not a.problems else 1)

if __name__=='__main__':main()
