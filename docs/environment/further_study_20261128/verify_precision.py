"""Independent CPU/native-byte and mathematical audit; no project imports or model rerun."""
import argparse,datetime,hashlib,json,math,pathlib,tarfile
import numpy as np
import torch
torch.set_num_threads(1)
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);args=p.parse_args()
RUN=args.run.resolve();record=json.loads((RUN/'run.json').read_text())
if record['status']!='completed':raise SystemExit('Full arithmetic audit requires completed run: '+record['status'])
checks=[];problems=[]
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(1048576),b''):h.update(block)
 return h.hexdigest()
def check(ok,label):
 checks.append(label)
 if not ok:problems.append(label)
def close(actual,expected,label,rtol=1e-10,atol=1e-15):
 if expected is None:check(actual is None,label)
 else:check(actual is not None and math.isclose(float(actual),float(expected),rel_tol=rtol,abs_tol=atol),label)
def arr(t):return t.detach().cpu().double().numpy()
def native(t):return t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
def exact(a,b,label):check(a.shape==b.shape and a.dtype==b.dtype and native(a)==native(b),label)
def norm(x):return float(np.linalg.norm(x.ravel()))
def comparison(a,b):
 if a.shape!=b.shape:raise ValueError('Comparison shapes differ')
 x,y=arr(a),arr(b);d=y-x;n=norm(x)
 return {'exact_equal':a.dtype==b.dtype and bool(np.array_equal(x,y)),'max_abs':float(np.max(np.abs(d))),'rms_difference':float(np.sqrt(np.mean(d*d))),'relative_l2':norm(d)/n if n else None,'fraction_different':float(np.mean(x!=y))}
def cmp(a,b,expected,label):
 found=comparison(a,b)
 for key,value in found.items():close(value,expected[key],label+'/'+key)
 return found
def scalar_tree(found,expected,label):
 for key,value in found.items():
  if isinstance(value,dict):scalar_tree(value,expected[key],label+'/'+key)
  elif isinstance(value,str):check(value==expected[key],label+'/'+key)
  else:close(value,expected[key],label+'/'+key)
manifest=json.loads((RUN/'source_manifest.json').read_text());check(manifest==record['source_manifest'],'source manifest consistency')
with tarfile.open(RUN/'source_snapshot.tar.gz') as archive:
 names={m.name for m in archive.getmembers() if m.isfile()};check(names==set(manifest),'source archive inventory')
 for name,digest in manifest.items():check(hashlib.sha256(archive.extractfile(name).read()).hexdigest()==digest,'archived source '+name)
 launch=hashlib.sha256()
 for prefix in ('src/','scripts/'):
  for name in sorted(k for k in manifest if k.startswith(prefix) and k.endswith('.py')):
   launch.update(name.encode());launch.update(archive.extractfile(name).read())
 check(launch.hexdigest()==record['launch_source_digest'],'full launch source digest reconstructed from archive')
configs=[name for name in manifest if name.startswith('configs/') and name.endswith('.yaml')]
check(len(configs)==1 and manifest[configs[0]]==record['launch_config_sha256'],'launch config checksum')
spec=json.loads((RUN/'input_manifest.json').read_text());check(spec==record['specification'],'input manifest consistency')
summary=json.loads((RUN/'summary.json').read_text());check(all(record[k]==v for k,v in summary.items()),'summary matches final record')
identifier=hashlib.sha256(json.dumps({'config':record['config'],'sources':manifest,'inputs':spec['inputs_sha256']},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:20]
check(RUN.name==record['run_id']==record['config']['output_prefix']+'_'+identifier,'derived run identity')
check(record['sources_unchanged'] and record['frozen_state_unchanged'],'reported unchanged source/model')
check(record['frozen_state_before_sha256']==record['frozen_state_after_sha256'],'same before/after frozen model hash')
check(record['holdout_consumed'] is False and record['inference_updates_applied']==0 and spec['solver_advances']==0,'no holdout or solver/sampler updates')
check(sha(RUN/'observed_inputs.npz')==record['observed_inputs_sha256'],'saved observed input hash')
original_npz=pathlib.Path(spec['inputs'])/'inputs.npz';check(sha(original_npz)==spec['inputs_sha256'],'original observed input hash')
with np.load(RUN/'observed_inputs.npz',allow_pickle=False) as current,np.load(original_npz,allow_pickle=False) as original:
 observed={k:current[k].copy() for k in current.files}
 check(set(observed)=={'initial','condition_latents','history_latents','raw_noise','mask','replay_requested_poses','hold_requested_poses','replay_effective_poses','hold_effective_poses'},'allowed initial-only arrays')
 for key,value in observed.items():check(value.dtype==original[key].dtype and value.shape==original[key].shape and np.array_equal(value,original[key]),'exact observed array '+key)
refpath=pathlib.Path(spec['reference_strict']);ref=json.loads((refpath/'run.json').read_text())
check(sha(refpath/'run.json')==spec['reference_strict_run_sha256']==record['config']['reference_strict_run_sha256'],'pinned strict reference run')
check(ref['status']=='completed' and ref['frozen_state_unchanged'] and ref['sources_unchanged'],'strict reference valid')
check(record['frozen_state_before_sha256']==ref['frozen_state_after_sha256'],'same reference weights')
for name,digest in ref['source_manifest'].items():
 if name.endswith('.py') and (name.startswith('src/') or name.startswith('scripts/')):check(manifest.get(name)==digest,'unchanged reference executable source '+name)
check(record['numerical_backend']==ref['numerical_backend'],'same recorded strict numerical backend')
check(spec['inputs_sha256']==ref['specification']['inputs_sha256'] and spec['selected_view']==ref['specification']['selected_view'],'same strict reference observations and camera')
check(sha(pathlib.Path(spec['reference'])/'run.json')==spec['reference_run_sha256']==ref['specification']['reference_run_sha256'],'original baseline run checksum')
check(record['config']['case_id']=='official_899_start8' and record['config']['seed']==0 and record['config']['step']==30 and record['config']['split']=='dev' and record['config']['active_phase']==2,'fixed original development scope')
backend=record['numerical_backend'];check(backend['deterministic_algorithms'] and backend['cudnn_deterministic'] and not backend['cudnn_benchmark'] and backend['cublas_workspace_config']==':4096:8','strict runtime settings')
check(record['config']['network_precision']=='native_bfloat16' and record['config']['sum_repeats']==2,'prespecified native-precision controls')
check(record['sigma']==ref['sigma']==spec['fixed_state_source']['sigma'],'same fixed Euler sigma')
a=1/(1+record['sigma']**2);coefficient=-record['sigma']/math.sqrt(1+record['sigma']**2)
for x,y in zip(record['euler_clean_coefficients'],(a,coefficient)):close(x,y,'Euler coefficient')
for state in record['fixed_scheduler_restore']:check(state['begin_index']==state['step_index']==30 and state['solver_advances']==0 and state['sigma']==record['sigma'],'fixed scheduler restore')
check(len(record['fixed_scheduler_restore'])==2,'two fixed scheduler states')
source=spec['fixed_state_source'];check(sha(source['path'])==source['sha256'],'original fixed state file hash');check(sha(pathlib.Path(source['run'])/'run.json')==source['run_sha256'],'original fixed state run hash')
original_fixed=torch.load(source['path'],map_location='cpu',weights_only=True)
artifacts={}
def collect(obj,target):
 if isinstance(obj,dict):
  if {'path','sha256','tensors'}<=set(obj):target[obj['path']]=obj
  for value in obj.values():collect(value,target)
 elif isinstance(obj,list):
  for value in obj:collect(value,target)
collect(record,artifacts);check(set(artifacts)=={x.name for x in RUN.glob('*.pt')},'all tensor files registered')
loaded={};tensor_count=0
reference_artifacts={};collect(ref,reference_artifacts);reference_loaded={}
def load_validated(directory,meta,label):
 path=directory/meta['path'];check(path.parent==directory and path.suffix=='.pt','direct tensor path '+label)
 check(sha(path)==meta['sha256'],'artifact file checksum '+label)
 tensors=torch.load(path,map_location='cpu',weights_only=True);check(set(tensors)==set(meta['tensors']),'tensor inventory '+label)
 for key,t in tensors.items():
  fp=meta['tensors'][key];check(list(t.shape)==fp['shape'] and str(t.dtype)==fp['dtype'] and t.numel()==fp['elements'],'tensor contract '+label+'/'+key)
  x=arr(t);check(np.isfinite(x).all(),'finite tensor '+label+'/'+key)
  check(hashlib.sha256(str(t.shape).encode()+str(t.dtype).encode()+native(t)).hexdigest()==fp['sha256'],'native tensor checksum '+label+'/'+key)
  close(float(np.sqrt(np.mean(x*x))),fp['rms'],'tensor RMS '+label+'/'+key)
 return tensors
for name,meta in artifacts.items():loaded[name]=load_validated(RUN,meta,name);tensor_count+=len(loaded[name])
for name,digest in spec['reference_artifact_sha256'].items():
 check(reference_artifacts[name]['sha256']==digest,'pinned reference artifact manifest '+name)
 reference_loaded[name]=load_validated(refpath,reference_artifacts[name],'reference/'+name)
fixed=loaded[record['state_snapshot']['path']];reffixed=reference_loaded[ref['state_snapshot']['path']]
for key,value in fixed.items():
 exact(original_fixed[key],value,'original fixed tensor bytes '+key);exact(reffixed[key],value,'strict fixed tensor bytes '+key)
 cmp(original_fixed[key],value,record['strict_forward_vs_original_fixed_state'][key],'original fixed comparison '+key)
 cmp(reffixed[key],value,record['forward_vs_strict_reference'][key],'strict fixed comparison '+key)
counts={'decoder_vjps':sum(len(x['decoder']) for x in record['branches'].values()),'denoiser_vjps':sum(len(x['denoiser']) for x in record['branches'].values()),'clone_responses':sum(len(x['responses']) for x in record['branches'].values())}
check(counts==record['measurement_counts']=={'decoder_vjps':10,'denoiser_vjps':10,'clone_responses':4},'actual derivative and response counts')
check(record['diagnostic_clone_responses']==4 and set(record['branches'])=={'0','1'},'both branches and four local responses completed')
stages=record['completed_stages'];core_index=stages.index('both_branches_additivity_core_complete')
check(all(stages.index('branch'+str(b)+'_clone_response_'+name)>core_index for b in (0,1) for name in ('anchor','combined')),'both cores completed before all response probes')
check(len(artifacts)==31 and tensor_count==192,'complete planned31files192tensors')
view=spec['selected_view'];mask=observed['mask'];initial=observed['initial'][view];denom=4*3*float(mask.sum())
def energies(videos):
 x,y=[arr(t) for t in videos];anchor_a=float(np.sum(np.abs(x[1:5]-initial)*mask)/denom);anchor_b=float(np.sum(np.abs(y[1:5]-initial)*mask)/denom)
 anchor=.5*(anchor_a+anchor_b);pair=float(np.sum(np.abs(x[1:5]-y[1:5])*mask)/denom)
 return {'anchor_a':anchor_a,'anchor_b':anchor_b,'anchor':anchor,'pair':pair,'total':anchor+pair}
baseline_videos=[fixed[f'branch{b}_decoded_view{view}'] for b in (0,1)];baseline_energy=energies(baseline_videos)
def decompose(c,s,an,pa,expected,saved,label):
 c64,s64,a64,p64=[arr(x) for x in (c,s,an,pa)];reference=a64+p64;total=c64-reference;upstream=c64-s64;response=s64-reference;closure=total-(upstream+response)
 nr,nt,nu,ns=norm(reference),norm(total),norm(upstream),norm(response)
 def metrics(x):
  nx=norm(x)
  return {'l2':nx,'rms':float(np.sqrt(np.mean(x*x))),'relative_to_separate_fp64_sum':nx/nr if nr else None,'projection_on_total_over_total_squared':float(np.sum(x*total))/(nt*nt) if nt else None}
 actual={'reference_l2':nr,'components':{'total':metrics(total),'upstream_input':metrics(upstream),'response_additivity':metrics(response)},'closure_max_abs':float(np.max(np.abs(closure))),'closure_l2':norm(closure),'upstream_response_dot':float(np.sum(upstream*response)),'upstream_response_cosine':float(np.sum(upstream*response))/(nu*ns) if nu and ns else None,'total_over_sum_component_norms':nt/(nu+ns) if nu+ns else None}
 scalar_tree(actual,expected,label)
 values={'separate_sum_fp64':reference,'total_residual_fp64':total,'upstream_input_residual_fp64':upstream,'response_additivity_residual_fp64':response,'closure_residual_fp64':closure}
 for key,value in values.items():check(saved[key].dtype==torch.float64 and np.array_equal(arr(saved[key]),value),'saved FP64 decomposition '+label+'/'+key)
 cmp(torch.from_numpy(reference),an+pa,expected['native_output_sum_vs_fp64_sum'],label+'/native sum')
 check(expected['native_output_sum_dtype']==str((an+pa).dtype),'native sum dtype '+label)
 return actual
output={'run_id':RUN.name,'branches':{},'baseline_energy_independent_float64':baseline_energy,'measurement_counts':counts,'execution_context':{'host':record['host'],'job_id':record['slurm_job_id'],'reference_host':ref['host'],'numerical_backend':backend}}
for bs,result in record['branches'].items():
 b=int(bs);refbranch=ref['branches'][bs];data={};output['branches'][bs]=data
 check(result['status']=='completed' and result['core_complete'] and result['current_latent_unchanged'] and result['scheduler_step_index']==30,'completed unchanged branch'+bs)
 inputs=loaded[result['input_artifact']['path']]
 check(set(result['responses'])=={'anchor','combined'} and set(result['decoder'])==set(result['denoiser'])=={'combined','sum','anchor','pair','sum_repeat'},'prespecified control names branch'+bs)
 check(all(value.dtype==torch.float32 for value in inputs.values()),'all controlled inputs native FP32 '+bs)
 refclean={'combined':reference_loaded[refbranch['decoder_repeats'][0]['path']]['clean_gradient'],**{name:reference_loaded[refbranch['objective_gradients'][name]['path']]['clean_gradient'] for name in ('anchor','pair')}}
 for name,g in refclean.items():exact(g,inputs['clean_'+name],'saved clean input '+bs+name)
 exact(inputs['clean_anchor']+inputs['clean_pair'],inputs['clean_sum'],'native FP32 clean sum '+bs)
 for name in ('combined','anchor','pair'):
  exact(reference_loaded[refbranch['cotangents'][name]['path']]['view'+str(view)],inputs[f'cotangent_{name}_view{view}'],'source image cotangent '+bs+name)
 exact(inputs[f'cotangent_anchor_view{view}']+inputs[f'cotangent_pair_view{view}'],inputs[f'cotangent_sum_view{view}'],'native FP32 image sum '+bs)
 cmp(inputs['clean_sum'],inputs['clean_combined'],result['clean_input_sum']['native_fp32_sum_vs_combined'],'clean input sum '+bs)
 cmp(inputs['clean_anchor'].double()+inputs['clean_pair'].double(),inputs['clean_sum'],result['clean_input_sum']['fp64_sum_vs_native_fp32_sum'],'clean input rounding '+bs)
 cs=result['cotangent_sum'][str(view)]
 cmp(inputs[f'cotangent_sum_view{view}'],inputs[f'cotangent_combined_view{view}'],cs['native_fp32_sum_vs_combined'],'native image cotangent sum '+bs)
 cmp(inputs[f'cotangent_anchor_view{view}'].double()+inputs[f'cotangent_pair_view{view}'].double(),inputs[f'cotangent_combined_view{view}'],cs['fp64_sum_vs_combined'],'FP64 image cotangent sum '+bs)
 decoder={};denoiser={}
 names=('combined','sum','anchor','pair','sum_repeat')
 for name in names:
  item=result['decoder'][name];values=loaded[item['artifact']['path']];decoder[name]=values['clean_gradient']
  exact(values['decoded_view'+str(view)],baseline_videos[b],'decoder forward bytes '+bs+name)
  cmp(baseline_videos[b],values['decoded_view'+str(view)],item['forward_vs_snapshot'][str(view)],'decoder forward comparison '+bs+name)
  if name in refclean:
   exact(refclean[name],decoder[name],'decoder reference bytes '+bs+name);cmp(refclean[name],decoder[name],item['vs_strict_reference']['clean_gradient'],'decoder reference comparison '+bs+name)
  if name=='sum_repeat':exact(decoder['sum'],decoder[name],'decoder sum repeat bytes '+bs);cmp(decoder['sum'],decoder[name],item['vs_first_sum']['clean_gradient'],'decoder sum repeat comparison '+bs)
 dec=result['decoder_residual_decomposition'];data['decoder_decomposition']=decompose(*(decoder[name] for name in names[:4]),dec,loaded[dec['artifact']['path']],'decoder'+bs)
 for name in names:
  item=result['denoiser'][name];terms=loaded[item['artifact']['path']];denoiser[name]=terms;g=inputs['clean_'+('sum' if name=='sum_repeat' else name)]
  exact(terms['clean_gradient'],g,'denoiser exact saved input '+bs+name)
  exact(a*g,terms['direct_before_cast_fp32'],'direct pre-cast multiplication '+bs+name)
  exact(coefficient*g,terms['scaled_model_cotangent_fp32'],'model cotangent scaling '+bs+name)
  exact((coefficient*g).to(torch.bfloat16),terms['effective_model_cotangent_bf16'],'effective model cotangent cast '+bs+name)
  exact((a*g).to(torch.bfloat16),terms['direct_gradient'],'direct gradient cast '+bs+name)
  exact((terms['direct_gradient']+terms['model_gradient']).float(),terms['latent_gradient'],'native latent gradient accumulation '+bs+name)
  exact(fixed[f'branch{b}_model_output'],terms['model_output'],'denoiser forward bytes '+bs+name)
  cmp(fixed[f'branch{b}_model_output'],terms['model_output'],item['forward_vs_snapshot']['model_output'],'denoiser forward comparison '+bs+name)
  if name in refclean:
   refterms=reference_loaded[refbranch['denoiser_repeats'][0]['path'] if name=='combined' else refbranch['objective_gradients'][name]['path']]
   for key,expected in item['vs_strict_reference'].items():exact(refterms[key],terms[key],'denoiser reference bytes '+bs+name+key);cmp(refterms[key],terms[key],expected,'denoiser reference comparison '+bs+name+key)
  if name=='sum_repeat':
   for key,expected in item['vs_first_sum'].items():exact(denoiser['sum'][key],terms[key],'denoiser repeat bytes '+bs+key);cmp(denoiser['sum'][key],terms[key],expected,'denoiser repeat comparison '+bs+key)
   for key in terms:exact(denoiser['sum'][key],terms[key],'full denoiser repeat bytes '+bs+key)
  acc=item['same_component_accumulation'];direct,model=terms['direct_gradient'],terms['model_gradient'];reference=direct.double()+model.double()
  check(acc['native_sum_reconstructs_total'],'reported native accumulation '+bs+name)
  cmp(reference,terms['latent_gradient'],acc['fp64_sum_vs_native'],'FP64 vs native accumulation '+bs+name)
  cmp(reference,direct.float()+model.float(),acc['fp64_sum_vs_fp32_addition'],'FP64 vs FP32 accumulation '+bs+name)
  close(norm(arr(reference))/(norm(arr(direct))+norm(arr(model))),acc['cancellation_ratio'],'accumulation cancellation '+bs+name)
 data['denoiser_decomposition']={};saved_res=loaded[result['denoiser_residual_artifact']['path']]
 for component,entry in result['denoiser_residual_decomposition'].items():
  tensors={key[len(component)+1:]:value for key,value in saved_res.items() if key.startswith(component+'_')}
  data['denoiser_decomposition'][component]=decompose(*(denoiser[name][component] for name in names[:4]),entry,tensors,'denoiser'+bs+component)
 data['responses']={}
 # Reconstruct the actual quantized clone and all joint pixel energies independently.
 for objective,response in result['responses'].items():
  values=loaded[response['artifact']['path']];sample=fixed[f'branch{b}_current_latent'];gradient=denoiser[objective]['latent_gradient'];correction=response['correction']
  exact(values['original_latent'],sample,'response original clone source bytes '+bs+objective)
  exact(values['other_branch_decoded_view'+str(view)],baseline_videos[1-b],'response other branch snapshot bytes '+bs+objective)
  check(set(response['state_checks'])=={'0','1'},'both response state checks '+bs+objective)
  for state in response['state_checks'].values():check(state['current_latent_unchanged'] and state['scheduler_step_index']==30 and state['sigma']==record['sigma'],'response unchanged state/sigma '+bs+objective)
  exact(values['realized_delta_fp32'],values['updated_latent'].float()-sample.float(),'saved realized response delta '+bs+objective)
  exact(a*values['updated_latent'].float()+coefficient*values['model_output'].float(),values['clean'],'fresh response Euler clean estimate '+bs+objective)
  norm64=float(np.sqrt(np.mean(arr(gradient)**2)));latent64=float(np.sqrt(np.mean(arr(sample)**2)))
  close(norm64,correction['gradient_rms'],'response gradient RMS '+bs+objective,rtol=1e-5)
  close(latent64,correction['latent_rms'],'response latent RMS '+bs+objective,rtol=1e-5)
  bound=.001*max(correction['latent_rms'],.1);close(bound,correction['trust_bound'],'response trust bound '+bs+objective)
  gradnorm=correction['gradient_rms'];requested=bound if gradnorm>1e-12 else 0.;close(requested,correction['requested_delta_rms'],'response requested RMS '+bs+objective)
  updated=sample;threshold=bound*(1+1e-6);backoffs=correction['backoffs'];check(isinstance(backoffs,int) and 0<=backoffs<=16,'response backoff range '+bs+objective)
  if gradnorm>1e-12:
   delta=-gradient.float()*(requested/gradnorm)
   for j in range(min(backoffs+1,16)):
    candidate=(sample.float()+delta).to(sample.dtype);rms64=float(np.sqrt(np.mean(arr(candidate.float()-sample.float())**2)))
    if j<backoffs:check(rms64>=threshold*(1-2e-6),'response prior rejected candidate '+bs+objective+str(j))
    else:updated=candidate;check(rms64<=threshold*(1+2e-6),'response accepted bound '+bs+objective)
    delta*=.5
  exact(updated,values['updated_latent'],'actual bounded clone bytes '+bs+objective)
  real=values['realized_delta_fp32'];close(float(np.sqrt(np.mean(arr(real)**2))),correction['realized_delta_rms'],'response realized RMS '+bs+objective,rtol=1e-5)
  close(float(np.mean(arr(updated)!=arr(sample))),correction['fraction_latents_changed'],'response changed fraction '+bs+objective,rtol=1e-5)
  ga,gp,gc=[denoiser[name]['latent_gradient'] for name in ('anchor','pair','combined')]
  dots={'anchor':float(np.sum(arr(ga)*arr(real))),'pair':float(np.sum(arr(gp)*arr(real))),'combined':float(np.sum(arr(gc)*arr(real))),'used':float(np.sum(arr(gradient)*arr(real)))};dots['separate_sum']=dots['anchor']+dots['pair']
  predictions=response['first_order_predicted_changes']
  aliases={'anchor':'anchor','pair':'pair','total':'separate_sum','used_gradient_objective':'used','total_from_combined_gradient':'combined','total_from_separate_sum':'separate_sum','total_from_separate_gradients':'separate_sum','combined_gradient_total':'combined','separate_gradient_sum_total':'separate_sum'}
  for key,value in predictions.items():
   if key not in aliases:raise ValueError('New prediction field requires explicit audit mapping: '+key)
   close(dots[aliases[key]],value,'response first-order '+bs+objective+key)
  after_videos=list(baseline_videos);after_videos[b]=values['decoded_view'+str(view)];after=energies(after_videos)
  independent={}
  for key,before in baseline_energy.items():
   item=response['losses'][key];close(before,item['before'],'response before energy '+bs+objective+key,rtol=1e-6,atol=1e-8);close(after[key],item['after'],'response after energy '+bs+objective+key,rtol=1e-6,atol=1e-8)
   close(item['after']-item['before'],item['actual_change'],'recorded response change '+bs+objective+key)
   independent[key]={'before':before,'after':after[key],'actual_change_float64':after[key]-before,'recorded_change_float32':item['actual_change']}
  other='anchor_b' if b==0 else 'anchor_a';check(after[other]==baseline_energy[other],'other branch anchor unchanged '+bs+objective)
  check(response['original_latent_unchanged'] and not response['sampler_update_applied'],'clone-only response flags '+bs+objective)
  data['responses'][objective]={'energies':independent,'first_order_dots_float64':dots,'correction':correction,'updated_latent_bytes_reconstructed':True}
# Startup/measurement chronology remains separate from numerical evidence.
sequence=('runtime_import_started','import_ready','model_load_started','model_constructed','prehash_started','prehash_finished');timing=record['startup_timing'];check(set(timing)==set(sequence),'startup timing inventory');times=[timing[k]['elapsed_seconds'] for k in sequence]
check(times==sorted(times) and times[0]>=0 and times[-1]<=record['elapsed_seconds'],'startup monotonic chronology')
close(timing['model_constructed']['elapsed_seconds']-timing['model_load_started']['elapsed_seconds'],record['model_loading_seconds'],'model load interval')
close(timing['prehash_finished']['elapsed_seconds']-timing['prehash_started']['elapsed_seconds'],record['initial_frozen_hash_seconds'],'initial frozen hash interval')
output.update(status='passed' if not problems else 'failed',checks=len(checks),problems=problems,artifact_files=len(artifacts),tensor_count=tensor_count,source_files_verified=len(manifest),script_sha256=sha(__file__),run_sha256=sha(RUN/'run.json'),startup_timing=timing,total_elapsed_seconds=record['elapsed_seconds'],note='Independent saved-artifact audit, native BF16 derivative controls and FP64 bookkeeping. One frozen development state; clone energy response is not rollout, video-quality or action-accuracy evidence.')
args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
print(json.dumps({'status':output['status'],'checks':output['checks'],'problems':problems,'artifact_files':len(artifacts),'tensor_count':tensor_count,'run_id':RUN.name,'output':str(args.output),'branches':output['branches']},indent=2,allow_nan=False))
if problems:raise SystemExit(1)
