"""Independent CPU verification of completed diagnostic artifacts; no project imports."""
import hashlib,json,math,pathlib,tarfile
import numpy as np
import torch
ROOT=pathlib.Path('/home/shig/CS689Zhengzhong')
RUN=next((ROOT/'results/milestone2').glob('guidance_diagnostic_20261127_*'))
record=json.loads((RUN/'run.json').read_text())
if record['status']!='completed': raise SystemExit('Refusing incomplete diagnostic: '+record['status'])
checks=[]; problems=[]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def check(condition,label):
 if not condition: problems.append(label)
 checks.append(label)
def close(actual,expected,label,rtol=1e-11,atol=1e-15):
 if expected is None:check(actual is None,label)
 else:check(math.isclose(float(actual),float(expected),rel_tol=rtol,abs_tol=atol),label)
def arr(t):return t.detach().cpu().double().numpy()
def compare(a,b):
 x,y=arr(a),arr(b); d=y-x; n=np.linalg.norm(x.ravel())
 return {'exact_equal':a.dtype==b.dtype and np.array_equal(x,y),'max_abs':np.max(np.abs(d)),
 'rms_difference':np.sqrt(np.mean(d*d)),'relative_l2':np.linalg.norm(d.ravel())/n if n else None,
 'fraction_different':np.mean(x!=y)}
def check_comparison(a,b,expected,label):
 found=compare(a,b)
 for k,v in found.items():close(v,expected[k],label+'/'+k)
 return {k:float(v) if isinstance(v,np.generic) else v for k,v in found.items()}
def geometry(a,p):
 a,p=arr(a).ravel(),arr(p).ravel(); na,np_=np.linalg.norm(a),np.linalg.norm(p); both=(a!=0)&(p!=0)
 return {'anchor_l2':na,'pair_l2':np_,'cosine':np.dot(a,p)/(na*np_) if na and np_ else None,
 'opposite_sign_fraction_all':np.mean(a*p<0),
 'opposite_sign_fraction_joint_nonzero':np.mean(a[both]*p[both]<0) if both.any() else None,
 'joint_nonzero_fraction':np.mean(both)}
manifest=json.loads((RUN/'source_manifest.json').read_text());check(manifest==record['source_manifest'],'source manifest consistency')
with tarfile.open(RUN/'source_snapshot.tar.gz') as archive:
 for name,digest in manifest.items():
  check(hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,'archived source '+name)
  check(sha(ROOT/name)==digest,'current source '+name)
input_manifest=json.loads((RUN/'input_manifest.json').read_text());check(input_manifest==record['specification'],'input manifest consistency')
check(record['sources_unchanged'],'reported source stability');check(record['frozen_state_unchanged'],'reported frozen weights')
check(record['frozen_state_before_sha256']==record['frozen_state_after_sha256'],'frozen weight hash equality')
check(record['inference_updates_applied']==0 and not record['holdout_consumed'],'diagnostic no updates/holdout')
check(sha(RUN/'observed_inputs.npz')==record['observed_inputs_sha256'],'observed input NPZ checksum')
with np.load(RUN/'observed_inputs.npz',allow_pickle=False) as a,np.load(pathlib.Path(record['specification']['inputs'])/'inputs.npz',allow_pickle=False) as b:
 observed={k:a[k].copy() for k in a.files}
 check(set(a.files)=={'initial','condition_latents','history_latents','raw_noise','mask','replay_requested_poses','hold_requested_poses','replay_effective_poses','hold_effective_poses'},'only allowed initial inputs')
 for k in a.files:check(np.array_equal(a[k],b[k]),'exact original input '+k)
check(sha(pathlib.Path(record['specification']['inputs'])/'inputs.npz')==record['specification']['inputs_sha256'],'original NPZ checksum')
source_run=pathlib.Path(record['specification']['reference'])/'run.json';check(sha(source_run)==record['specification']['reference_run_sha256'],'reference campaign checksum')
identifier=hashlib.sha256(json.dumps({'config':record['config'],'sources':manifest,'inputs':record['specification']['inputs_sha256']},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:20]
check(RUN.name==record['config']['output_prefix']+'_'+identifier,'derived run identity')
summary=json.loads((RUN/'summary.json').read_text());check(all(summary[k]==record[k] for k in summary),'summary reflects final run')
artifacts={}
def collect(obj):
 if isinstance(obj,dict):
  if set(('path','sha256','tensors'))<=set(obj):artifacts[obj['path']]=obj
  for v in obj.values():collect(v)
 elif isinstance(obj,list):
  for v in obj:collect(v)
collect(record)
check(set(artifacts)=={p.name for p in RUN.glob('*.pt')},'all PT files represented in manifest')
loaded={}; tensor_count=0
for name,metadata in artifacts.items():
 path=RUN/name;check(sha(path)==metadata['sha256'],'artifact checksum '+name)
 saved=torch.load(path,map_location='cpu',weights_only=True);loaded[name]=saved
 check(set(saved)==set(metadata['tensors']),'tensor inventory '+name)
 for key,t in saved.items():
  fp=metadata['tensors'][key];tensor_count+=1
  check(list(t.shape)==fp['shape'] and str(t.dtype)==fp['dtype'] and t.numel()==fp['elements'],'tensor contract '+name+'/'+key)
  x=arr(t);check(np.isfinite(x).all(),'finite '+name+'/'+key)
  native=t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
  check(hashlib.sha256(str(t.shape).encode()+str(t.dtype).encode()+native).hexdigest()==fp['sha256'],'native tensor hash '+name+'/'+key)
  close(np.sqrt(np.mean(x*x)),fp['rms'],'tensor RMS '+name+'/'+key)
fixed=loaded['fixed_state.pt'];view=record['specification']['selected_view'];v=[arr(fixed[f'branch{b}_decoded_view{view}']) for b in (0,1)]
mask=observed['mask']; initial=observed['initial'][view];denom=4*3*mask.sum()
la=.5*sum(np.sum(np.abs(x[1:]-initial)*mask)/denom for x in v);lp=np.sum(np.abs(v[0][1:]-v[1][1:])*mask)/denom
output={'run_id':RUN.name,'artifact_files':len(artifacts),'tensor_count':tensor_count,'losses_independent_float64':{'anchor':la,'pair':lp},'branches':{}}
for bs,result in record['branches'].items():
 b=int(bs); data={'decoder':[],'denoiser':[]};output['branches'][bs]=data
 check(result['status']=='completed' and result['current_latent_unchanged'] and result['scheduler_step_index']==30,'completed fixed state branch'+bs)
 for objective,target in [('anchor',la),('pair',lp),('combined',la+lp),('zero_pair',la)]:
  close(target,result['losses'][objective],'objective loss '+bs+objective,rtol=1e-6,atol=1e-8)
  cot=loaded[f'b{b}_{objective}_cotangent.pt']['view'+str(view)]
  expected=np.zeros(v[b].shape,dtype=np.float64)
  ga=np.sign(v[b][1:]-initial)*mask/(2*denom);gp=np.sign(v[b][1:]-v[1-b][1:])*mask/denom
  expected[1:]=ga if objective in ('anchor','zero_pair') else gp if objective=='pair' else ga+gp
  check(np.allclose(arr(cot),expected,atol=1e-10,rtol=1e-7),'analytical image cotangent '+bs+objective)
 for component in ('decoder','denoiser'):
  items=result[component+'_repeats'];check(len(items)==3,component+' repeat count '+bs)
  first=loaded[items[0]['path']]
  for item in items:
   current=loaded[item['path']]
   if component=='decoder':
    comparison=check_comparison(first['clean_gradient'],current['clean_gradient'],item['gradient_vs_first'],item['path']+'/gradient')
    for key,expected in item['forward_vs_snapshot'].items():check_comparison(fixed[f'branch{b}_decoded_view{key}'],current['decoded_view'+key],expected,item['path']+'/forward')
   else:
    for key,expected in item['vs_first'].items():check_comparison(first[key],current[key],expected,item['path']+'/'+key)
    comparison=compare(first['latent_gradient'],current['latent_gradient'])
    check_comparison(fixed[f'branch{b}_model_output'],current['model_output'],item['forward_vs_snapshot'],item['path']+'/forward')
   data[component].append(comparison)
 gradients={'combined':loaded[f'b{b}_denoiser_repeat0.pt']['latent_gradient']}
 clean={'combined':loaded[f'b{b}_decoder_repeat0.pt']['clean_gradient']}
 for objective in ('anchor','pair','zero_pair'):
  saved=loaded[result['objective_gradients'][objective]['path']];gradients[objective]=saved['latent_gradient'];clean[objective]=saved['clean_gradient']
  check(torch.equal((saved['direct_gradient']+saved['model_gradient']).float(),saved['latent_gradient']),'recorded gradient accumulation '+bs+objective)
 for level,g in [('clean',clean),('latent',gradients)]:
  check_comparison(g['anchor'],g['zero_pair'],result['zero_pair_vs_anchor'][level],'zero_pair '+bs+level)
  check_comparison(g['anchor']+g['pair'],g['combined'],result['linearity_residual'][level],'linearity '+bs+level)
 geo=geometry(gradients['anchor'],gradients['pair'])
 for key,value in geo.items():close(value,result['anchor_pair_geometry'][key],'gradient geometry '+bs+key)
 data['anchor_pair_geometry']={k:float(v) if isinstance(v,np.generic) else v for k,v in geo.items()}
 data['zero_pair_vs_anchor']=result['zero_pair_vs_anchor'];data['linearity_residual']=result['linearity_residual']
 for method,objective in [('B_anchor','anchor'),('M2','combined')]:
  expected=result['historical_first_gradient_comparison'][method]
  path=pathlib.Path(record['specification']['reference'])/(record['config']['case_id']+'_seed0_'+method)/'gradient_evidence.npz'
  check(sha(path)==expected['source_sha256'],'historical gradient source '+bs+method)
  with np.load(path,allow_pickle=False) as old:
   for level,g in [('clean',clean),('latent',gradients)]:check_comparison(torch.from_numpy(old[f'branch{b}_{level}_gradient']),g[objective],expected[level],'historical comparison '+bs+method+level)
 data['projected_update_diagnostics']=result['projected_update_diagnostics']
 # Projected updates are directional diagnostics, not applied sampling steps. Reconstruct BF16 round/backoff on CPU.
 sample=fixed[f'branch{b}_current_latent']
 for objective,g in gradients.items():
  expected=result['projected_update_diagnostics'][objective]
  norm=float(g.float().square().mean().sqrt());latent_rms=float(sample.float().square().mean().sqrt());bound=.001*max(latent_rms,.1)
  delta=-g.float()*(bound/norm)
  for backoffs in range(16):
   updated=(sample.float()+delta).to(sample.dtype);real=updated.float()-sample.float();rms=float(real.square().mean().sqrt())
   if rms<=bound*(1+1e-6):break
   delta*=.5
  check(backoffs==expected['backoffs'],'projected update backoffs '+bs+objective)
  close(rms,expected['realized_delta_rms'],'projected update RMS '+bs+objective,rtol=1e-5,atol=1e-10)
  for name in ('anchor','pair'):
   dot=float(np.sum(arr(gradients[name])*arr(real)));close(dot,expected['first_order_'+name+'_loss_change'],'projected change '+bs+objective+name,rtol=1e-5,atol=1e-10)
  check(expected['applied_to_sampler'] is False,'projection not applied '+bs+objective)
probe=record['optional_probe'];output['deterministic_probe']={'status':probe['status'],'errors':probe.get('errors',[])}
for component in ('decoder','denoiser'):
 entries=probe.get(component+'_repeats',[]);output['deterministic_probe'][component]=[]
 if entries:
  first=loaded[entries[0]['path']]
  for item in entries:
   current=loaded[item['path']]
   for key,expected in item['vs_first'].items():check_comparison(first[key],current[key],expected,'deterministic '+component+key)
   output['deterministic_probe'][component].append(item['vs_first'])
output.update(status='passed' if not problems else 'failed',checks=len(checks),problems=problems,
 note='Independent saved-artifact arithmetic/integrity audit. No model rerun, kernel-level causal attribution, final video efficacy or action validation.')
out=pathlib.Path('/tmp/cs689_guidance_independent_verification.json');out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
print(json.dumps(output,indent=2,allow_nan=False))
if problems:raise SystemExit(1)
