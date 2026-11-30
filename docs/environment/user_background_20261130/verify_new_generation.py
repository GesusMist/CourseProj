#!/usr/bin/env python3
"""Independent saved-native-output audit for the revised two-camera mask study.

CPU only. Does not import the producer runner or rerun model inference.
"""
from __future__ import annotations
import argparse,hashlib,json,math,tarfile
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from verify_rescoring import ROOT,HERE,Audit,read,sha,independent_masks,MASK_MANIFEST_SHA
PROTO_SHA='2e5f680d8e7ee618ab59bef2c12717b531e85512957c88241ef737e010eb9f00'
CONFIG_SHA='4b5beb85ea69f3fe9e4d2834481c3b0ec370db234c58800999a83563ec5e2629'
CASES=['official_899_start8','official_1799_start23','official_18599_start14']
MODEL_SOURCE_FILES=['src/causal_guidance/sampling/guided.py','src/causal_guidance/sampling/paired.py','src/causal_guidance/sampling/scheduler_adapter.py','src/causal_guidance/backbone/ctrl_world_adapter.py']
COUNTS={'denoiser_forwards':2228,'solver_advances':2000,'decoder_vjps':114,'denoiser_vjps':114,'guidance_per_view_decodes':684}
ARRAY_KEYS={'generated_a','generated_b','raw_vae_a','raw_vae_b','latents_a','latents_b','initial','factual_reference','mask0','mask1'}
BRIDGE_KEYS=ARRAY_KEYS-{'mask0','mask1'}
GRAD_KEYS={f'branch{b}_{k}' for b in (0,1) for k in ('step','clean_gradient','latent_gradient')}
def finite(x):return bool(np.isfinite(x).all())
def exact(audit,x,y,label):audit.check(x.shape==y.shape and x.dtype==y.dtype and np.array_equal(x,y),label)
def current_source():
 digest=hashlib.sha256();names=[]
 for prefix in ('src','scripts'):
  for path in sorted((ROOT/prefix).rglob('*.py')):
   name=str(path.relative_to(ROOT));names.append(name);digest.update(name.encode());digest.update(path.read_bytes())
 return digest.hexdigest(),names
def scientific(d):return {k:v for k,v in d.items() if k not in ('method','denoising_seconds')}
def arrayfile(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def perframe(a,b,initial,reference,mask):
 n=int(mask.sum());rows=[]
 for slot in range(5):
  x=a[slot].astype(np.float64);y=b[slot].astype(np.float64);i=initial.astype(np.float64);r=reference[slot].astype(np.float64)
  def distance(x,y):return float(np.abs(x-y).reshape(3,-1)[:,mask.ravel()].sum(dtype=np.float64)/(3*n))
  da=distance(x,i);db=distance(y,i)
  rows.append({'slot':slot,'anchor_a':da,'anchor_b':db,'drift':(da+db)/2,'pair_gap':distance(x,y),'replay_factual_masked_l1':distance(x,r)})
 return rows

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',required=True,type=Path);ap.add_argument('--expected-source',required=True);args=ap.parse_args()
 folder=args.run.resolve();audit=Audit();masks,manifest=independent_masks(audit)
 run=read(folder/'run.json');run_sha=audit.pin(folder/'run.json')
 audit.check(run['status']=='completed','completed native run')
 audit.check(run['source_digest']==run['launch_source_digest']==args.expected_source,'independently supplied approved source digest')
 audit.check(run['launch_config_sha256']==CONFIG_SHA,'approved config SHA')
 audit.check(run['holdout_consumed'] is False and run['observation_encodings']==run['noise_draws']==0,'no encoding/noise draws/holdout')
 audit.check(run['sources_unchanged'] is True and run['frozen_state_unchanged'] is True,'producer final freeze gates')
 proto=read(ROOT/'docs/environment/user_background_20261130/protocol.json');audit.pin(ROOT/'docs/environment/user_background_20261130/protocol.json',PROTO_SHA)
 audit.pin(ROOT/'configs/milestone2/user_background_20261130.yaml',CONFIG_SHA)
 import yaml
 audit.check(run['config']==yaml.safe_load((ROOT/'configs/milestone2/user_background_20261130.yaml').read_text()),'full saved configuration matches approved YAML')
 audit.check(run['config']['protocol_sha256']==PROTO_SHA and run['config']['mask_manifest_sha256']==MASK_MANIFEST_SHA,'protocol and usermask pins')
 audit.check(run['config']['guidance_views']==[0,1] and run['config']['seeds']==[0,1] and run['config']['case_ids']==CASES,'exact study scope')
 base=read(ROOT/proto['reference_run']['path']);audit.pin(ROOT/proto['reference_run']['path'],proto['reference_run']['sha256'])
 audit.check(run['frozen_state_sha256']==run['frozen_state_after_sha256']==base['frozen_state_sha256'],'frozen model identity before/after')
 audit.check(run['numerical_backend']==base['numerical_backend'],'same strict numerical backend')
 sources=run['source_manifest']
 current_digest,current_names=current_source();audit.check(current_digest==args.expected_source,'independently recomputed src/scripts digest')
 declared_names={name for name in sources if Path(name).parts[0] in ('src','scripts') and name.endswith('.py')}
 audit.check(declared_names==set(current_names),'complete current Python source inventory')
 audit.check(read(folder/'source_manifest.json')==sources,'source manifest copy')
 for p,digest in sources.items():audit.pin(ROOT/p,digest)
 audit.pin(folder/'source_snapshot.tar.gz')
 with tarfile.open(folder/'source_snapshot.tar.gz','r:gz') as archive:
  members=archive.getmembers();names=[m.name for m in members]
  audit.check(len(names)==len(set(names)),'unique snapshot members')
  audit.check(all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members),'safe regular snapshot files')
  audit.check('configs/local.yaml' not in names,'private local config excluded')
  for name,digest in sources.items():
   audit.check(name in names,'snapshot source present '+name)
   audit.check(hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,'snapshot source bytes '+name)
 # Confirm the actual model execution code is unchanged relative to the previous long study snapshot.
 oldrun=ROOT/'results/milestone2/long_rollout_20261130_4bafd92baebb9851a5e6'
 old=read(oldrun/'run.json')
 for name in MODEL_SOURCE_FILES:audit.check(sources[name]==old['source_manifest'][name],'model/sampler file unchanged '+name)
 schedule=[]
 for c in CASES:
  for seed in (0,1):
   labels=['M0_control','B_anchor','M2_zero_control','M2_full','M2_quarter'] if c==CASES[0] and seed==0 else ['B_anchor','M2_full','M2_quarter']
   schedule += [(c,seed,label,f'{c}_seed{seed}_{label}') for label in labels]
 audit.check(run['pairs']==[r[3] for r in schedule],'all20 ordered outputs with gated controls first')
 units=run['specification']['units'];audit.check([(u['case_id'],u['seed']) for u in units]==[(c,s) for c in CASES for s in (0,1)],'six immutable units')
 cached={}
 for unit in units:
  cid,seed=unit['case_id'],unit['seed'];source=Path(unit['inputs']);dest=folder/'inputs'/f'{cid}_seed{seed}'
  audit.pin(source/'inputs.npz',unit['inputs_sha256']);audit.pin(dest/'inputs.npz',unit['inputs_sha256'])
  audit.pin(source/'provenance.json',unit['reference_provenance_sha256']);audit.pin(dest/'provenance.json')
  original=read(source/'provenance.json');cp=read(dest/'provenance.json')
  audit.check(cp['case']==original['case'] and cp['observation_reencoded'] is False and cp['noise_resampled'] is False,'cached provenance unchanged '+cid+str(seed))
  cached[(cid,seed)]=arrayfile(dest/'inputs.npz')
 allarrays={};alldiag={};allgrad={};aggregate=Counter();metrics=[];video_records=[];correction_count=0;applied=0;exact_native_arrays=0
 from decord import VideoReader,cpu
 for cid,seed,label,name in schedule:
  sub=folder/name;p=read(sub/'pair.json');audit.pin(sub/'pair.json');a=arrayfile(sub/'arrays.npz');audit.pin(sub/'arrays.npz',p['arrays_sha256'])
  audit.check(p['status']=='completed' and (p['case_id'],p['seed'],p['method'])==(cid,seed,label),'pair identity '+name)
  audit.check(p['source_digest']==args.expected_source and p['mask_manifest_sha256']==MASK_MANIFEST_SHA,'pair provenance '+name)
  method='M0' if label=='M0_control' else 'B_anchor' if label=='B_anchor' else 'M2'
  weight=0. if label=='M2_zero_control' else .25 if label=='M2_quarter' else 1.
  effective=0. if method in ('M0','B_anchor') else weight
  audit.check(p['sampling_method']==method and p['settings']=={**run['config']['guidance'],'pair_weight':weight},'full method settings '+name)
  audit.check(set(a)==ARRAY_KEYS,'all10 native arrays '+name)
  input_=cached[(cid,seed)]
  for key in ('initial','factual_reference'):exact(audit,a[key],input_[key],'exact cached '+key+name);exact_native_arrays+=1
  for view in (0,1):exact(audit,a[f'mask{view}'],masks[(cid,view)].astype(np.uint8),'exact usermask '+name+str(view));exact_native_arrays+=1
  for branch in ('a','b'):
   generated=a['generated_'+branch];raw=a['raw_vae_'+branch];latent=a['latents_'+branch]
   audit.check(generated.dtype==raw.dtype==latent.dtype==np.float32,'native FP32 storage '+name+branch)
   audit.check(generated.shape==raw.shape==(3,5,3,192,320) and latent.shape==(3,5,4,24,40),'native shapes '+name+branch)
   audit.check(finite(generated) and finite(raw) and finite(latent),'finite native arrays '+name+branch)
   exact(audit,generated,np.clip(raw/np.float32(2)+np.float32(.5),0,1),'raw-to-clamped decode '+name+branch);exact_native_arrays+=1
  declared={x['path']:x for x in p['artifacts']};audit.check(len(declared)==len(p['artifacts']),'unique pair artifact inventory '+name)
  expected_files={'arrays.npz','guidance_diagnostics.json','metrics.json'}|{f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)}
  if method!='M0':expected_files.add('gradient_evidence.npz')
  audit.check(set(declared)==expected_files,'complete saved artifacts '+name)
  for rel,row in declared.items():
   audit.check(Path(rel).name==rel and (sub/rel).stat().st_size==row['bytes'],'artifact path/size '+name+rel);audit.pin(sub/rel,row['sha256'])
  d=read(sub/'guidance_diagnostics.json');alldiag[name]=d;allarrays[name]=a
  audit.check(d['step_size']==.001 and d['trust_ratio']==.001 and d['scale_floor']==.1,'exact step/trust/scale settings '+name)
  audit.check(d['method']==method and d['anchor_weight']==(0. if method=='M0' else 1.) and d['pair_weight']==effective,'effective objective '+name)
  audit.check(d['guidance_steps']==[30,40,45] and d['future_slots']==[1,2,3,4] and d['gradient_mode']=='exact_current_step' and d['staged_vjp'] is True,'fixed sampling settings '+name)
  audit.check(d['solver_advances']==[50,50] and d['scheduler_step_trace']==[[{'before':i,'after':i+1} for i in range(50)]]*2,'exact solver trace '+name)
  forward=100 if method=='M0' else 112;decodes=0 if method=='M0' else 36;vjps=0 if method=='M0' else 6
  count={'denoiser_forwards':forward,'solver_advances':100,'decoder_vjps':vjps,'denoiser_vjps':vjps,'guidance_per_view_decodes':decodes}
  audit.check(p['counters']==count,'pair counters '+name);aggregate.update(count)
  audit.check(d['denoiser_evaluations']==[forward//2]*2 and d['guidance_decoder_evaluations']==decodes,'actual forward/decode counts '+name)
  audit.check([r['step'] for r in d['guidance_records']]==([] if method=='M0' else [30,40,45]),'guidance correction schedule '+name)
  for b,oldkey in [('a','replay_effective_poses'),('b','hold_effective_poses')]:audit.equal(np.asarray(d['effective_poses_'+b]),input_[oldkey],'unchanged effective actions '+name+b)
  for record in d['guidance_records']:
   audit.check(len(record['branches'])==2,'both branch correction records '+name)
   for horizon in ['loss_before','loss_after']:
    terms=record[horizon];audit.check(all(math.isfinite(float(x)) and x>=0 for x in terms.values()),'finite nonnegative recorded losses '+name)
    audit.near(terms['anchor'],(terms['anchor_a']+terms['anchor_b'])/2,'recorded branch-mean anchor '+name,atol=2e-7)
    audit.near(terms['total'],terms['anchor']+effective*terms['pair'],'recorded objective weighting '+name,atol=2e-7)
   for b in record['branches']:
    correction_count+=1;applied+=int(b['status']=='applied')
    audit.check(all(math.isfinite(b[k]) and b[k]>=0 for k in ['gradient_rms','clean_gradient_rms','latent_rms','realized_delta_rms','requested_delta_rms','trust_bound']),'finite correction diagnostics '+name)
    audit.near(b['trust_bound'],.001*max(b['latent_rms'],.1),'trust-bound arithmetic '+name,atol=2e-9)
    audit.check(b['realized_delta_rms']<=b['trust_bound']*(1+2e-6),'realized trust bound '+name)
    if b['status']=='applied':audit.check(b['gradient_nonzero'] and b['gradient_rms']>0 and b['realized_delta_rms']>0 and 0<b['fraction_latents_changed']<=1,'active nonzero correction '+name)
  if method!='M0':
   g=arrayfile(sub/'gradient_evidence.npz');allgrad[name]=g;audit.check(set(g)==GRAD_KEYS,'all6 first-gradient arrays '+name)
   for b in (0,1):
    audit.check(int(g[f'branch{b}_step'])==30,'first gradient step30 '+name)
    for key,rmskey in [('clean_gradient','clean_gradient_rms'),('latent_gradient','gradient_rms')]:
     v=g[f'branch{b}_{key}'];audit.check(v.shape==(1,5,4,72,40) and v.dtype==np.float32 and finite(v),'native first-gradient tensor '+name+key)
     rms=float(np.sqrt(np.mean(v.astype(np.float64)**2)));recorded=d['guidance_records'][0]['branches'][b][rmskey]
     audit.check(abs(rms-recorded)<=max(1e-11,abs(recorded)*3e-6),'saved gradient RMS matches diagnostic '+name+key)
  metric=read(sub/'metrics.json');audit.check(metric==p['metrics'],'metrics duplicate binding '+name)
  independently=[]
  for view in (0,1):
   rows=perframe(a['generated_a'][view],a['generated_b'][view],a['initial'][view],a['factual_reference'][view],masks[(cid,view)])
   actual=metric['per_view'][view];audit.check(actual['view_index']==view and actual['mask_pixels']==int(masks[(cid,view)].sum()),'metric view identity/support '+name)
   values={h:{k:float(np.mean([r[k] for r in rows[1:]])) if h=='future_mean' else rows[-1][k] for k in rows[0] if k!='slot'} for h in ('future_mean','final_future')}
   for t,row in enumerate(rows):
    audit.check(actual['frames'][t]['slot']==t,'metric slot '+name)
    for k,v in row.items():
     if k!='slot':audit.near(actual['frames'][t][k],v,'per-frame native metric '+name+k)
   for h,vs in values.items():
    for k,v in vs.items():audit.near(actual[h][k],v,'future native metric '+name+h+k)
   independently.append(values)
  for h in ('future_mean','final_future'):
   for k in independently[0][h]:audit.near(metric['equal_view_mean'][h][k],(independently[0][h][k]+independently[1][h][k])/2,'equal-camera native metric '+name+h+k)
  metrics.append({'pair_id':name,'case_id':cid,'seed':seed,'method':label,'technical_control':p['technical_control'],'metrics':metric['equal_view_mean'],'per_view':metric['per_view']})
  for b in ('a','b'):
   for view in range(3):
    path=sub/f'{b}_view{view}.mp4';reader=VideoReader(str(path),ctx=cpu(0),num_threads=1);video=reader.get_batch(range(len(reader))).asnumpy()
    audit.check(video.shape==(5,192,320,3) and reader.get_avg_fps()==5,'complete native video5frames5FPS '+name+b+str(view))
    expected=(a['generated_'+b][view].transpose(0,2,3,1)*255).astype(np.uint8);mae=float(np.abs(video.astype(np.int16)-expected.astype(np.int16)).mean())
    audit.check(mae<12,'display video remains close to native frames '+name+b+str(view))
    video_records.append({'path':str(path.relative_to(folder)),'frames':len(reader),'fps':reader.get_avg_fps(),'mean_absolute_uint8_compression_difference':mae})
 audit.check(dict(aggregate)==COUNTS and run['counts']==COUNTS,'all expected study operation counts')
 first=f'{CASES[0]}_seed0';m0=first+'_M0_control';anchor=first+'_B_anchor';zero=first+'_M2_zero_control'
 oldfolder=ROOT/proto['m0_reference']['directory']
 for name,digest in proto['m0_reference']['files'].items():audit.pin(oldfolder/name,digest)
 oldarrays=arrayfile(oldfolder/'arrays.npz')
 for key in BRIDGE_KEYS:exact(audit,allarrays[m0][key],oldarrays[key],'independent native M0 exact bridge '+key);exact_native_arrays+=1
 audit.check(scientific(alldiag[m0])==scientific(read(oldfolder/'guidance_diagnostics.json')),'independent native M0 scientific diagnostics')
 for key in ARRAY_KEYS:exact(audit,allarrays[anchor][key],allarrays[zero][key],'active zero exact array '+key);exact_native_arrays+=1
 for key in GRAD_KEYS:exact(audit,allgrad[anchor][key],allgrad[zero][key],'active zero exact first gradient '+key);exact_native_arrays+=1
 audit.check(scientific(alldiag[anchor])==scientific(alldiag[zero]),'active zero scientific diagnostics')
 audit.check(all(b['status']=='applied' and b['realized_delta_rms']>0 for r in alldiag[zero]['guidance_records'] for b in r['branches']),'activezero6nonzero corrections')
 audit.check(run['checks']['m0_bridge']['passed'] and run['checks']['active_zero_pair']['passed'],'producer controls passed')
 audit.check(len(video_records)==120 and len(metrics)==20 and correction_count==114,'complete media/pair/correction inventory')
 audit.unchanged()
 final_digest,final_names=current_source();audit.check(final_digest==args.expected_source and final_names==current_names,'source digest/inventory unchanged after audit')
 report={'kind':'independent_revised_mask_native_generation_audit','status':'passed' if not audit.problems else 'failed','created_utc':datetime.now(timezone.utc).isoformat(),'checks':audit.checks,'problems':audit.problems,'max_numeric_error':audit.max_numeric_error,'run_path':str(folder),'run_sha256':run_sha,'approved_source_digest':args.expected_source,'protocol_sha256':PROTO_SHA,'mask_manifest_sha256':MASK_MANIFEST_SHA,'pairs':20,'main_pairs':18,'technical_controls':2,'native_exact_array_checks':exact_native_arrays,'correction_records':correction_count,'applied_correction_records':applied,'operation_counts':dict(aggregate),'metrics':metrics,'videos':video_records,'inputs_rehashed_after':True,'input_hashes':audit.inputs,'script_sha256':sha(__file__),'scope':'Saved native arrays, masks, first gradients, controls, frozen-state/source records, independent metric arithmetic and all120video decodes. No new inference or physical-validity claim.'}
 dest=HERE/'independent_new_generation_verification.json'
 if dest.exists():raise RuntimeError('Preserve existing audit output')
 dest.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('metrics','videos','input_hashes')},indent=2))
 if audit.problems:raise SystemExit(1)
if __name__=='__main__':main()
