"""Independent CPU verification of completed diagnostic artifacts; no project imports."""
import argparse,datetime,hashlib,json,math,pathlib,tarfile
import numpy as np
import torch
torch.set_num_threads(1)
ROOT=pathlib.Path('/home/shig/CS689Zhengzhong')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run',required=True,type=pathlib.Path)
parser.add_argument('--output',required=True,type=pathlib.Path)
parser.add_argument('--compare-run',type=pathlib.Path,help='A separate completed strict process; comparison is measured, never presumed exact')
args=parser.parse_args()
RUN=args.run.resolve()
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
 if a.shape!=b.shape:raise ValueError('Comparison tensor shapes differ')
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
 check({m.name for m in archive.getmembers() if m.isfile()}==set(manifest),'archived source inventory')
 for name,digest in manifest.items():
  check(hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,'archived source '+name)
config_members=[name for name in manifest if name.startswith('configs/') and name.endswith('.yaml')]
check(len(config_members)==1 and manifest[config_members[0]]==record['launch_config_sha256'],'launch config hash matches archive')
check(set(record['branches'])=={'0','1'},'both branches measured')
input_manifest=json.loads((RUN/'input_manifest.json').read_text());check(input_manifest==record['specification'],'input manifest consistency')
check(record['sources_unchanged'],'reported source stability');check(record['frozen_state_unchanged'],'reported frozen weights')
check(record['frozen_state_before_sha256']==record['frozen_state_after_sha256'],'frozen weight hash equality')
check(record['inference_updates_applied']==0 and not record['holdout_consumed'],'diagnostic no updates/holdout')
check(sha(RUN/'observed_inputs.npz')==record['observed_inputs_sha256'],'observed input NPZ checksum')
with np.load(RUN/'observed_inputs.npz',allow_pickle=False) as a,np.load(pathlib.Path(record['specification']['inputs'])/'inputs.npz',allow_pickle=False) as b:
 observed={k:a[k].copy() for k in a.files}
 check(set(a.files)=={'initial','condition_latents','history_latents','raw_noise','mask','replay_requested_poses','hold_requested_poses','replay_effective_poses','hold_effective_poses'},'only allowed initial inputs')
 for k in a.files:check(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and np.array_equal(a[k],b[k]),'exact original input '+k)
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
fixed=loaded['fixed_state.pt']
source=record['specification']['fixed_state_source']; original_path=pathlib.Path(source['run'])
check(sha(original_path/'run.json')==source['run_sha256']==record['config']['fixed_state_run_sha256'],'pinned original diagnostic run hash')
check(sha(source['path'])==source['sha256']==record['config']['fixed_state_sha256'],'pinned original state file hash')
old_record=json.loads((original_path/'run.json').read_text()); original_fixed=torch.load(source['path'],map_location='cpu',weights_only=True)
check(old_record['status']=='completed' and old_record['frozen_state_unchanged'] and old_record['sources_unchanged'],'original diagnostic completion')
check(old_record['specification']['inputs_sha256']==record['specification']['inputs_sha256'],'same original observed inputs across modes')
check(record['frozen_state_before_sha256']==old_record['frozen_state_after_sha256'],'same model weights across modes')
check(record['config']['numerical_mode']=='strict_deterministic','strict mode configured')
check(record['config']['repeats']==3 and record['config']['step']==30,'three repetitions at prespecified step30')
backend=record['numerical_backend'];check(backend['deterministic_algorithms'] is True and backend['cudnn_deterministic'] is True and backend['cublas_workspace_config']==':4096:8','strict backend flags recorded')
check(backend['cudnn_benchmark'] is False,'cuDNN benchmark disabled')
check(record['sigma']==old_record['sigma']==source['sigma'],'same Euler sigma across modes')
check(record['euler_clean_coefficients']==old_record['euler_clean_coefficients'],'same Euler prediction coefficients')
a=1.0/(record['sigma']**2+1.0);b=-record['sigma']/math.sqrt(record['sigma']**2+1.0)
for x,y in zip(record['euler_clean_coefficients'],(a,b)):close(x,y,'independent Euler coefficient')
check(len(record['fixed_scheduler_restore'])==2,'two fixed scheduler restores')
for i,item in enumerate(record['fixed_scheduler_restore']):
 check(item['begin_index']==item['step_index']==30 and item['solver_advances']==0 and item['sigma']==record['sigma'],'restore preserved scheduler state branch'+str(i))
cross_run={}
for key,tensor in fixed.items():
 cross_run[key]=check_comparison(original_fixed[key],tensor,record['strict_forward_vs_original_fixed_state'][key],'cross-run '+key)
 if key.endswith('current_latent'):
  check(torch.equal(tensor,original_fixed[key]) and tensor.dtype==original_fixed[key].dtype and tensor.contiguous().view(torch.uint8).numpy().tobytes()==original_fixed[key].contiguous().view(torch.uint8).numpy().tobytes(),'restored native latent exact '+key)
# Predictions/decodes may change under strict kernels; equality is measured, never assumed.
view=record['specification']['selected_view'];v=[arr(fixed[f'branch{b}_decoded_view{view}']) for b in (0,1)]
mask=observed['mask']; initial=observed['initial'][view];denom=4*3*mask.sum()
la=.5*sum(np.sum(np.abs(x[1:]-initial)*mask)/denom for x in v);lp=np.sum(np.abs(v[0][1:]-v[1][1:])*mask)/denom
output={'run_id':RUN.name,'artifact_files':len(artifacts),'tensor_count':tensor_count,'losses_independent_float64':{'anchor':la,'pair':lp},'branches':{},'strict_forward_vs_original_independent':cross_run,'strict_backend':backend}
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
 check(torch.equal(loaded[f'b{b}_anchor_cotangent.pt']['view'+str(view)],loaded[f'b{b}_zero_pair_cotangent.pt']['view'+str(view)]),'zero-pair cotangent equals anchor '+bs)
 for component in ('decoder','denoiser'):
  items=result[component+'_repeats'];check(len(items)==3,component+' repeat count '+bs)
  first=loaded[items[0]['path']]
  for item in items:
   current=loaded[item['path']]
   if component=='decoder':
    comparison=check_comparison(first['clean_gradient'],current['clean_gradient'],item['gradient_vs_first'],item['path']+'/gradient')
    for key,expected in item['forward_vs_snapshot'].items():check_comparison(fixed[f'branch{b}_decoded_view{key}'],current['decoded_view'+key],expected,item['path']+'/forward')
   else:
    check(torch.equal((current['direct_gradient']+current['model_gradient']).float(),current['latent_gradient']),'repeat gradient accumulation '+item['path'])
    expected_direct=(record['euler_clean_coefficients'][0]*loaded[f'b{b}_decoder_repeat0.pt']['clean_gradient']).to(fixed[f'branch{b}_current_latent'].dtype)
    check(torch.equal(current['direct_gradient'],expected_direct),'repeat direct Euler gradient '+item['path'])
    for key,expected in item['vs_first'].items():check_comparison(first[key],current[key],expected,item['path']+'/'+key)
    comparison=compare(first['latent_gradient'],current['latent_gradient'])
    check_comparison(fixed[f'branch{b}_model_output'],current['model_output'],item['forward_vs_snapshot'],item['path']+'/forward')
   data[component].append(comparison)
 gradients={'combined':loaded[f'b{b}_denoiser_repeat0.pt']['latent_gradient']}
 clean={'combined':loaded[f'b{b}_decoder_repeat0.pt']['clean_gradient']}
 for objective in ('anchor','pair','zero_pair'):
  saved=loaded[result['objective_gradients'][objective]['path']];gradients[objective]=saved['latent_gradient'];clean[objective]=saved['clean_gradient']
  check(torch.equal((saved['direct_gradient']+saved['model_gradient']).float(),saved['latent_gradient']),'recorded gradient accumulation '+bs+objective)
  expected_direct=(record['euler_clean_coefficients'][0]*saved['clean_gradient']).to(fixed[f'branch{b}_current_latent'].dtype)
  check(torch.equal(saved['direct_gradient'],expected_direct),'objective direct Euler gradient '+bs+objective)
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
 for method,objective in [('B_anchor','anchor'),('M2','combined')]:
  report=result['historical_first_gradient_comparison'][method]['forward_check']
  historical_path=pathlib.Path(record['specification']['reference'])/(record['config']['case_id']+'_seed0_'+method)/'guidance_diagnostics.json'
  check(sha(historical_path)==report['diagnostics_sha256'],'historical forward metadata checksum '+bs+method)
  historical=json.loads(historical_path.read_text())['guidance_records'][0]
  check(historical['step']==report['historical_step']==30 and historical['sigma']==report['historical_sigma']==record['sigma'],'historical step/sigma '+bs+method)
  for term,now in [('anchor','anchor'),('pair','pair'),('total',objective)]:close(result['losses'][now]-historical['loss_before'][term],report['loss_difference'][term],'historical loss difference '+bs+method+term)
 # Validate GPU reduction scalars independently, then use them to reconstruct elementwise BF16 rounding.
 # CPU/GPU reduction order can differ slightly; do not choose a different backoff solely for that reason.
 sample=fixed[f'branch{b}_current_latent'];data['projection_reconstruction']={}
 for objective,g in gradients.items():
  expected=result['projected_update_diagnostics'][objective]
  norm64=float(np.sqrt(np.mean(arr(g)**2)));latent64=float(np.sqrt(np.mean(arr(sample)**2)))
  close(norm64,expected['gradient_rms'],'projection independent gradient RMS '+bs+objective,rtol=1e-5)
  close(latent64,expected['latent_rms'],'projection independent latent RMS '+bs+objective,rtol=1e-5)
  bound=.001*max(expected['latent_rms'],.1)
  close(bound,expected['trust_bound'],'projection trust bound '+bs+objective)
  norm=expected['gradient_rms'];requested=bound if norm>1e-12 else 0.0
  close(requested,expected['requested_delta_rms'],'projection requested displacement '+bs+objective)
  check(expected['gradient_nonzero']==(norm>1e-12),'projection gradient threshold '+bs+objective)
  backoffs=expected['backoffs'];check(isinstance(backoffs,int) and 0<=backoffs<=16,'valid backoff count '+bs+objective)
  updated=sample;candidate_rms=[];threshold=bound*(1+1e-6)
  if norm>1e-12:
   delta=-g.float()*(requested/norm)
   for index in range(min(backoffs+1,16)):
    candidate=(sample.float()+delta).to(sample.dtype)
    trial=candidate.float()-sample.float();rms64=float(np.sqrt(np.mean(arr(trial)**2)))
    candidate_rms.append(rms64)
    if index<backoffs:
     check(rms64>=threshold*(1-2e-6),'earlier backoff rejected within reduction tolerance '+bs+objective+str(index))
    else:
     check(rms64<=threshold*(1+2e-6),'accepted backoff obeys trust tolerance '+bs+objective)
     updated=candidate
    delta*=.5
  else:
   check(backoffs==0 and expected.get('reason')=='zero_gradient_or_strength','zero-gradient skip '+bs+objective)
  if backoffs==16:check(expected.get('reason')=='quantized_trust_region_failed','exhausted trust backoff reported '+bs+objective)
  real=updated.float()-sample.float();rms=float(np.sqrt(np.mean(arr(real)**2)))
  close(rms,expected['realized_delta_rms'],'projected update RMS '+bs+objective,rtol=1e-5,atol=1e-10)
  for name in ('anchor','pair'):
   dot=float(np.sum(arr(gradients[name])*arr(real)))
   close(dot,expected['first_order_'+name+'_loss_change'],'projected change '+bs+objective+name,rtol=1e-5,atol=1e-10)
  close(float(np.mean(arr(updated)!=arr(sample))),expected['fraction_latents_changed'],'projection changed fraction '+bs+objective,rtol=1e-5)
  check(expected['status']==('applied' if rms>0 else 'skipped'),'projection status '+bs+objective)
  denominator=np.linalg.norm(arr(gradients['anchor']).ravel())*np.linalg.norm(arr(real).ravel())
  cosine=float(-np.sum(arr(gradients['anchor'])*arr(real))/denominator) if denominator else None
  close(cosine,expected['cosine_update_with_negative_anchor'],'projection cosine '+bs+objective,rtol=1e-5,atol=1e-10)
  check(expected['applied_to_sampler'] is False,'projection not applied '+bs+objective)
  data['projection_reconstruction'][objective]={'candidate_rms_float64':candidate_rms,'recorded_gpu_backoffs':backoffs,'accepted_rms_float64':rms,'reduction_relative_tolerance':2e-6,'uses_independently_validated_gpu_reduction_scalars':True}
probe=record['optional_probe'];output['deterministic_probe']={'status':probe['status'],'errors':probe.get('errors',[])}
for component in ('decoder','denoiser'):
 entries=probe.get(component+'_repeats',[]);output['deterministic_probe'][component]=[]
 if entries:
  first=loaded[entries[0]['path']]
  for item in entries:
   current=loaded[item['path']]
   for key,expected in item['vs_first'].items():check_comparison(first[key],current[key],expected,'deterministic '+component+key)
   output['deterministic_probe'][component].append(item['vs_first'])
# Independent November28 retry lineage, startup chronology, and scientific interpretation.
counts={'decoder_vjp_repeats':sum(len(x.get('decoder_repeats',[])) for x in record['branches'].values()),
        'denoiser_vjp_repeats':sum(len(x.get('denoiser_repeats',[])) for x in record['branches'].values()),
        'objective_gradient_decompositions':sum(len(x.get('objective_gradients',{})) for x in record['branches'].values())}
check(counts==record['measurement_counts']=={'decoder_vjp_repeats':6,'denoiser_vjp_repeats':6,'objective_gradient_decompositions':6},'measurement counts match saved records')
check(len(artifacts)==27 and tensor_count==82,'complete expected tensor artifact inventory')
check(record['optional_probe']['status']=='skipped' and not record['config']['deterministic_probe'],'strict mode runs core only')
science_keys=('active_phase','split','case_id','seed','reference_campaign','reference_inputs_sha256','step','repeats','numerical_mode','cublas_workspace_config','fixed_state_run','fixed_state_sha256','fixed_state_run_sha256','deterministic_probe')
if 'retry_source' in record['specification']:
 retry=record['specification']['retry_source'];failed_path=pathlib.Path(retry['run'])/'run.json'
 check(sha(failed_path)==retry['run_sha256']==record['config']['retry_of_run_sha256'],'interrupted attempt pinned checksum')
 failed=json.loads(failed_path.read_text())
 check(failed['status']=='failed' and failed['completed_stages']==[] and failed['branches']=={} and 'Signal 15' in failed['reason'],'retry original remains failed without measurements')
 check(all(record['config'][key]==failed['config'][key] for key in science_keys),'all prespecified scientific settings unchanged from failed attempt')
 check(not list(failed_path.parent.glob('*.pt')),'failed original still has no tensors')
 output['retry_source']={'run':str(failed_path.parent),'sha256':sha(failed_path),'scientific_settings_equal':True,'failed_original_tensor_files':0}
sequence=('runtime_import_started','import_ready','model_load_started','model_constructed','prehash_started','prehash_finished')
timing=record['startup_timing'];check(set(timing)==set(sequence),'startup stage inventory')
times=[timing[k]['elapsed_seconds'] for k in sequence]
check(times==sorted(times) and times[0]>=0 and times[-1]<=record['elapsed_seconds'],'monotonic startup timing')
utcs=[datetime.datetime.fromisoformat(timing[k]['utc']) for k in sequence]
check(utcs==sorted(utcs),'startup UTC order')
close(timing['model_constructed']['elapsed_seconds']-timing['model_load_started']['elapsed_seconds'],record['model_loading_seconds'],'model loading interval')
close(timing['prehash_finished']['elapsed_seconds']-timing['prehash_started']['elapsed_seconds'],record['initial_frozen_hash_seconds'],'initial frozen hash interval')
output['startup_timing']={'events':timing,'model_loading_seconds':record['model_loading_seconds'],'initial_frozen_hash_seconds':record['initial_frozen_hash_seconds'],'total_elapsed_seconds':record['elapsed_seconds']}
observations={'original_latents_restored_exactly':all(v['exact_equal'] for k,v in cross_run.items() if k.endswith('_current_latent')),
 'strict_forward_equals_default':{k:v['exact_equal'] for k,v in cross_run.items() if not k.endswith('_current_latent')},'within_process':{}}
for bs,result in record['branches'].items():
 per={}
 for component in ('decoder','denoiser'):
  items=result[component+'_repeats'];keys=set(items[0]['tensors'])
  per[component+'_native_hashes_identical']=all(len({item['tensors'][key]['sha256'] for item in items})==1 for key in keys)
  per[component+'_max_relative_l2']=max((x['relative_l2'] for x in output['branches'][bs][component] if x['relative_l2'] is not None),default=None)
 per['zero_pair_equals_anchor']={k:v['exact_equal'] for k,v in result['zero_pair_vs_anchor'].items()}
 per['linearity_residual_relative_l2']={k:v['relative_l2'] for k,v in result['linearity_residual'].items() if isinstance(v,dict)}
 observations['within_process'][bs]=per
output['scientific_observations']=observations
output['measurement_counts']=counts
output['cross_mode_execution_context']={'strict_run_host':record['host'],'strict_slurm_job_id':record['slurm_job_id'],'default_run_host':old_record['host'],'default_slurm_job_id':old_record['slurm_job_id'],'same_host':record['host']==old_record['host'],'default_backend':old_record['numerical_backend'],'strict_backend':backend,'interpretation':'Cross-mode comparison changes numerical settings and may change physical GPU/node. It measures the saved outputs; it does not isolate a strict-mode causal effect or establish final-video efficacy.'}
launch_path=pathlib.Path('/tmp/cs689_process_repeat_20261128_independent_launch_source_check.json')
if launch_path.exists():
 launch=json.loads(launch_path.read_text())
 if launch['job']==record['slurm_job_id']:
  check(launch['source_digest']==record['launch_source_digest'] and launch['config_sha256']==record['launch_config_sha256'],'independently captured pre-execution launch digests')
  output['independent_launch_source_check']={'path':str(launch_path),'sha256':sha(launch_path),'source_digest':launch['source_digest'],'config_sha256':launch['config_sha256']}

output['evidence_files']=[{'path':str(p.relative_to(RUN)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(RUN.iterdir()) if p.is_file()]
output['audit_script_sha256']=sha(__file__)
if args.compare_run:
 other_path=args.compare_run.resolve();other=json.loads((other_path/'run.json').read_text())
 check(other['status']=='completed' and other['config']['numerical_mode']=='strict_deterministic','second process completed strict mode')
 check(other['slurm_job_id']!=record['slurm_job_id'],'distinct Slurm process allocations')
 check(all(record['config'][key]==other['config'][key] for key in science_keys),'cross-process same scientific settings')
 check(other['numerical_backend']==record['numerical_backend'],'cross-process same recorded numerical backend')
 check(other['specification']['inputs_sha256']==record['specification']['inputs_sha256'],'cross-process same observed input checksum')
 check(sha(other_path/'observed_inputs.npz')==other['observed_inputs_sha256'],'cross-process saved input checksum')
 check(other['frozen_state_unchanged'] and other['sources_unchanged'] and other['frozen_state_before_sha256']==other['frozen_state_after_sha256']==record['frozen_state_before_sha256'],'cross-process frozen model and stable sources')
 other_manifest=json.loads((other_path/'source_manifest.json').read_text());check(other_manifest==other['source_manifest'],'other process source manifest consistency')
 with tarfile.open(other_path/'source_snapshot.tar.gz') as archive:
  check({m.name for m in archive.getmembers() if m.isfile()}==set(other_manifest),'other source archive inventory')
  for name,digest in other_manifest.items():check(hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,'other archived source '+name)
 src_first={k:v for k,v in manifest.items() if k.startswith('src/')};src_other={k:v for k,v in other_manifest.items() if k.startswith('src/')}
 check(src_first==src_other,'cross-process same core numerical source bytes')
 runner_equal=manifest['scripts/diagnose_guidance.py']==other_manifest['scripts/diagnose_guidance.py']
 check(runner_equal,'same diagnostic executable bytes across strict processes')
 check(record['launch_source_digest']==other['launch_source_digest'],'same aggregate source digest across strict processes')
 extra={'process_repetition','study_role','reference_completed_run','reference_completed_run_sha256'}
 check(set(record['config'])-set(other['config'])==extra and all(record['config'][key]==value for key,value in other['config'].items()),'only four descriptive replication metadata fields added')
 check(record['config']['process_repetition']==2 and record['config']['study_role']=='independent_process_repeat','second-process role recorded')
 check(record['config']['reference_completed_run']==other['run_id'] and record['config']['reference_completed_run_sha256']==sha(other_path/'run.json'),'second process pins completed first-run record')

 check(set(artifacts)=={p.name for p in other_path.glob('*.pt')},'cross-process same tensor artifact inventory')
 other_artifacts={}
 def collect_other(obj):
  if isinstance(obj,dict):
   if {'path','sha256','tensors'}<=set(obj):other_artifacts[obj['path']]=obj
   for value in obj.values():collect_other(value)
  elif isinstance(obj,list):
   for value in obj:collect_other(value)
 collect_other(other)
 check(set(other_artifacts)==set(artifacts),'other artifact metadata complete')
 comparisons={};native_equal={}
 for name,current in loaded.items():
  metadata=other_artifacts[name]
  check(sha(other_path/name)==metadata['sha256'],'other artifact file checksum '+name)
  previous=torch.load(other_path/name,map_location='cpu',weights_only=True)
  check(set(current)==set(previous)==set(metadata['tensors']),'cross-process tensor names '+name)
  comparisons[name]={};native_equal[name]={}
  for key,value in current.items():
   prior=previous[key];fp=metadata['tensors'][key]
   check(list(prior.shape)==fp['shape'] and str(prior.dtype)==fp['dtype'] and prior.numel()==fp['elements'],'other tensor contract '+name+'/'+key)
   check(prior.shape==value.shape,'cross-process tensor shape '+name+'/'+key)
   check(np.isfinite(arr(prior)).all(),'other finite tensor '+name+'/'+key)
   native=prior.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
   check(hashlib.sha256(str(prior.shape).encode()+str(prior.dtype).encode()+native).hexdigest()==fp['sha256'],'other native tensor checksum '+name+'/'+key)
   close(float(np.sqrt(np.mean(arr(prior)**2))),fp['rms'],'other tensor RMS '+name+'/'+key)
   comparisons[name][key]=compare(prior,value)
   native_equal[name][key]=prior.dtype==value.dtype and native==value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
 correction_equality={key:record['branches'][key]['projected_update_diagnostics']==other['branches'][key]['projected_update_diagnostics'] for key in record['branches']}
 loss_equality={key:record['branches'][key]['losses']==other['branches'][key]['losses'] for key in record['branches']}
 output['cross_process_derived_records']={'projected_update_records_exact':correction_equality,'loss_records_exact':loss_equality}
 output['independent_process_comparison']={'other_run':str(other_path),'other_run_sha256':sha(other_path/'run.json'),'other_host':other['host'],'this_host':record['host'],'core_source_equal':src_first==src_other,'diagnostic_runner_source_equal':runner_equal,'tensor_comparisons':comparisons,'native_bytes_equal':native_equal,'all_values_and_dtypes_exact':all(v['exact_equal'] for values in comparisons.values() for v in values.values()),'all_native_bytes_exact':all(value for values in native_equal.values() for value in values.values())}
output.update(status='passed' if not problems else 'failed',checks=len(checks),problems=problems,
 note='Independent saved-artifact arithmetic/integrity audit. No model rerun, kernel-level causal attribution, final video efficacy or action validation.')
out=args.output;out.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
print(json.dumps({'run_id':output['run_id'],'status':output['status'],'checks':output['checks'],'problems':output['problems'],'artifact_files':output['artifact_files'],'tensor_count':output['tensor_count'],'cross_run':output['strict_forward_vs_original_independent'],'observations':output['scientific_observations'],'startup':output['startup_timing'],'retry_source':output.get('retry_source'),'branches':{b:{'decoder_max_relative_l2':max((x['relative_l2'] for x in v['decoder'] if x['relative_l2'] is not None),default=None),'denoiser_max_relative_l2':max((x['relative_l2'] for x in v['denoiser'] if x['relative_l2'] is not None),default=None),'geometry':v['anchor_pair_geometry'],'zero_pair':v['zero_pair_vs_anchor'],'linearity':v['linearity_residual']} for b,v in output['branches'].items()}},indent=2,allow_nan=False))
if problems:raise SystemExit(1)
