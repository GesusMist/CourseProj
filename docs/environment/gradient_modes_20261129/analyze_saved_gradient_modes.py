#!/usr/bin/env python3
"""Retrospective CPU analysis of saved native derivatives and clone updates.

No model is constructed or called. The only production algorithm imported is the
hash-pinned bounded_correction, to retain the already-executed BF16 semantics.
"""
from pathlib import Path
import datetime,hashlib,json,math,sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'results/milestone2/precision_diagnostic_20261128_761e6b2ea535fa0ea477'
RUN_SHA='6d897f32b2a5df9c17ea6289bd608f054c417fae69975de84df60a21345dd2c5'
GUIDED_SHA='3b8d77ff6df8077f0a95b449820f86d50a611513d5aa637335333d03f9c01255'
STEPS=(.001,.00025)
TRUST=.001

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())

def main():
 outputs=[HERE/'saved_gradient_geometry.json',HERE/'saved_gradient_mode_steps.pt',HERE/'saved_gradient_geometry.md']
 assert not any(p.exists() for p in outputs),'Refuse overwrite'
 inputs={};count={'native_files':0,'native_tensors':0,'geometry_numpy_crosschecks':0,'clone_updates':0}
 def pin(p,expected=None):
  digest=sha(p);assert expected is None or digest==expected,str(p);inputs[p.relative_to(ROOT).as_posix()]=digest
 pin(RUN/'run.json',RUN_SHA);run=read(RUN/'run.json')
 audit_path=ROOT/'docs/environment/further_study_20261128/precision_independent_verification.json'
 pin(audit_path,'d5741fa6980d911257a09dba740a3472195cea223e68ddc4b6dbb3d5ead40eb7')
 audit=read(audit_path);assert audit['status']=='passed'
 sampler=ROOT/'src/causal_guidance/sampling/guided.py';pin(sampler,GUIDED_SHA)
 assert run['status']=='completed' and run['frozen_state_unchanged'] and not run['holdout_consumed']
 print('Pinned completed native precision evidence; importing CPU tensor runtime.',flush=True)
 import torch
 torch.set_num_threads(2)
 sys.path.insert(0,str(ROOT/'src'))
 from causal_guidance.sampling.guided import bounded_correction
 assert Path(bounded_correction.__code__.co_filename).resolve()==sampler.resolve()
 def fingerprint(value):
  v=value.detach().cpu().contiguous();assert bool(torch.isfinite(v).all())
  raw=v.reshape(-1).view(torch.uint8).numpy().tobytes()
  return {'shape':list(v.shape),'dtype':str(v.dtype),'elements':v.numel(),'sha256':hashlib.sha256(str(v.shape).encode()+str(v.dtype).encode()+raw).hexdigest()}
 def load(entry):
  p=RUN/entry['path'];assert p.parent==RUN
  pin(p,entry['sha256']);values=torch.load(p,map_location='cpu',weights_only=True)
  assert set(values)==set(entry['tensors'])
  for k,v in values.items():
   f=fingerprint(v);assert all(f[q]==entry['tensors'][k][q] for q in f),(p,k);count['native_tensors']+=1
  count['native_files']+=1
  return values
 def norm(v):return float(v.double().norm())
 def dot(a,b):return float((a.double()*b.double()).sum())
 def cosine(a,b):
  x=norm(a)*norm(b)
  return dot(a,b)/x if x else None
 def geometry(d,m,g):
  nd,nm,ng=norm(d),norm(m),norm(g);summed=d.double()+m.double()
  result={'direct_l2':nd,'model_l2':nm,'full_computed_l2':ng,
   'direct_over_full_l2':nd/ng if ng else None,'model_over_direct_l2':nm/nd if nd else None,
   'direct_full_cosine':cosine(d,g),'direct_model_cosine':cosine(d,m),
   'direct_minus_full_relative_l2':norm(d.double()-g.double())/ng if ng else None,
   'fp64_component_sum_cancellation_ratio':norm(summed)/(nd+nm) if nd+nm else None,
   'fp64_component_sum_vs_native_full_relative_l2':norm(summed-g.double())/ng if ng else None}
  aa,bb,cc=[v.double().numpy().reshape(-1) for v in (d,m,g)]
  independent={'direct_l2':float(np.linalg.norm(aa)),'model_l2':float(np.linalg.norm(bb)),
   'full_computed_l2':float(np.linalg.norm(cc)),
   'direct_full_cosine':float(np.dot(aa,cc)/(np.linalg.norm(aa)*np.linalg.norm(cc))),
   'direct_model_cosine':float(np.dot(aa,bb)/(np.linalg.norm(aa)*np.linalg.norm(bb))),
   'fp64_component_sum_cancellation_ratio':float(np.linalg.norm(aa+bb)/(np.linalg.norm(aa)+np.linalg.norm(bb)))}
  for k,value in independent.items():assert math.isclose(result[k],value,rel_tol=1e-12,abs_tol=1e-14),(k,result[k],value);count['geometry_numpy_crosschecks']+=1
  return result
 state=load(run['state_snapshot']);rows=[];steps=[];stored={};controls=[];comparisons=[]
 a,b=run['euler_clean_coefficients'];assert math.isclose(a,1/(1+run['sigma']**2),rel_tol=1e-15)
 for branch in (0,1):
  entry=run['branches'][str(branch)];sample=state[f'branch{branch}_current_latent'];original=sample.clone()
  gradients={objective:load(entry['denoiser'][objective]['artifact']) for objective in ('anchor','pair','combined')}
  for objective in ('anchor','combined'):
   terms=gradients[objective];d,m,g=[terms[k] for k in ('direct_gradient','model_gradient','latent_gradient')]
   assert d.dtype==m.dtype==sample.dtype==torch.bfloat16 and g.dtype==torch.float32
   assert torch.equal((a*terms['clean_gradient']).to(sample.dtype),d)
   assert torch.equal((d+m).float(),g)
   row={'branch':branch,'branch_name':'replay' if branch==0 else 'hold','objective':objective,
        'direct_semantics':'((a * clean_gradient).to(torch.bfloat16)).float()',**geometry(d,m,g)};rows.append(row)
   prior=load(entry['responses'][objective]['artifact'])
   assert torch.equal(sample,prior['original_latent'])
   for strength in STEPS:
    pair_updates={}
    for mode,gradient in [('full_computed',g),('direct_nativecast',d.float())]:
     updated,correction=bounded_correction(sample.clone(),gradient,step_size=strength,trust_ratio=TRUST)
     delta=updated.float()-sample.float();rms=math.sqrt(dot(delta,delta)/delta.numel())
     assert updated.dtype==sample.dtype and bool(torch.isfinite(updated).all())
     assert rms<=correction['trust_bound']*(1+2e-6)
     assert correction['status']=='applied' and torch.count_nonzero(delta)>0
     used_dot=dot(gradient,delta);assert used_dot<=0
     predicted={name:dot(gradients[name]['latent_gradient'],delta) for name in ('anchor','pair','combined')}
     predicted['anchor_plus_pair_separately_computed']=predicted['anchor']+predicted['pair']
     pred_used=dot(gradient,delta)
     key=f'b{branch}_{objective}_{mode}_step{str(strength).replace(".","p")}'
     stored[key+'_updated_bf16']=updated.clone();stored[key+'_delta_fp32']=delta.clone()
     steps.append({'branch':branch,'branch_name':row['branch_name'],'objective':objective,'mode':mode,
      'step_size':strength,'trust_ratio':TRUST,'correction':correction,'independently_computed_realized_rms_fp64':rms,
      'changed_entries':int(torch.count_nonzero(delta)),'total_entries':delta.numel(),
      'realized_delta_vs_negative_used_gradient_cosine':cosine(delta,-gradient),
      'first_order_predictions_using_saved_full_gradients':predicted,
      'first_order_used_computed_direction_dot_delta':pred_used,
      'updated_tensor':key+'_updated_bf16','delta_tensor':key+'_delta_fp32',
      'actual_new_losses':None,'loss_unavailable_reason':'No model or decoder forward was run for these CPU clone updates.'})
     pair_updates[mode]=delta
     count['clone_updates']+=1
     if mode=='full_computed' and strength==.001:
      eq_u=torch.equal(updated,prior['updated_latent']);eq_d=torch.equal(delta,prior['realized_delta_fp32'])
      controls.append({'branch':branch,'objective':objective,'cpu_updated_latent_equals_prior_gpu_clone':eq_u,
       'cpu_realized_delta_equals_prior_gpu_clone':eq_d,
       'changed_entries_vs_prior':int(torch.count_nonzero(updated!=prior['updated_latent'])),
       'prior_actual_loss_changes':{k:v['actual_change'] for k,v in entry['responses'][objective]['losses'].items()},
       'prior_loss_scope':'Copied from the pinned prior GPU experiment, not measured by this CPU reanalysis.'})
    f,q=pair_updates['full_computed'],pair_updates['direct_nativecast'];nf=norm(f)
    comparisons.append({'branch':branch,'objective':objective,'step_size':strength,
     'full_direct_realized_delta_cosine':cosine(f,q),'direct_over_full_realized_delta_l2':norm(q)/nf if nf else None,
     'direct_minus_full_realized_delta_relative_l2':norm(q-f)/nf if nf else None,
     'changed_updated_entries_between_modes':int(torch.count_nonzero(f!=q))})
   assert torch.equal(sample,original),'CPU probe changed fixed sample'
 assert len(rows)==4 and len(steps)==16 and len(controls)==4 and len(comparisons)==8
 for name,digest in inputs.items():assert sha(ROOT/name)==digest,'Input changed'
 torch.save(stored,outputs[1]);saved_manifest={k:fingerprint(v) for k,v in stored.items()}
 report={'status':'passed','date_local':'2026-11-29','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
  'scope':'Retrospective CPU geometry and clone-update study on one existing development case/seed/step; not new model responses.',
  'case_id':'official_899_start8','seed':0,'step':30,'sigma':run['sigma'],'euler_coefficients':{'a':a,'b':b},
  'selection':'Both branches, anchor and combined objectives, steps 0.001 and 0.00025 with trust ratio 0.001; prior outcomes were already known.',
  'native_run':RUN.name,'native_run_sha256':RUN_SHA,'script_sha256':sha(Path(__file__)),
  'bounded_correction_source_sha256':GUIDED_SHA,'inputs_unchanged':True,'original_samples_unchanged':True,'counts':count,
  'geometry':rows,'clone_steps':steps,'mode_comparisons':comparisons,'prior_full_step_gpu_controls':controls,
  'all_four_prior_gpu_updates_recovered_exactly':all(x['cpu_updated_latent_equals_prior_gpu_clone'] and x['cpu_realized_delta_equals_prior_gpu_clone'] for x in controls),
  'stored_tensors':{'path':outputs[1].name,'sha256':sha(outputs[1]),'tensors':saved_manifest},'input_hashes':inputs,
  'model_calls':0,'decoder_calls':0,'gpu_allocations':0,'solver_advances':0,'holdout_consumed':False,
  'limitations':['The computed full gradient is not higher-precision ground truth.','The direct path omits the denoiser Jacobian; it still uses the saved decoder derivative.','FP64 is used only for reporting geometry and dot products, not for rerunning the model derivative.','Direct/model cancellation ratio is geometric, not an additive causal attribution or condition-number proof.','CPU clone updates may exhibit device-sensitive FP32 reductions; prior full-step GPU recovery is checked explicitly, while new direct/smaller steps still need GPU comparison.','First-order dot products are predictions with computed gradients; they are not observed losses or action-quality measurements.','Requested strengths do not guarantee identical realized movement across modes after BF16 rounding/backoff.','No final-video or action ranking is established.']}
 outputs[0].write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 lines=['# Saved-gradient mode study — November 29, 2026','',
 'This is a retrospective CPU analysis of pinned native tensors from one development case (`official_899_start8`, seed 0, step 30). No model/decoder forward or solver step was run. The full derivative is a computed native-precision quantity, not known ground truth.','',
 'The direct path is exactly the existing `stop_gradient_denoiser` path: multiply the saved clean-space gradient by the Euler direct coefficient, cast to BF16, then return FP32. It omits the denoiser Jacobian but retains decoder differentiation.','',
 '| Branch | Objective | Direct/full gradient cosine | Direct/full L2 | Direct/model cosine | Component-sum cancellation ratio |','|---|---|---:|---:|---:|---:|']
 for row in rows:lines.append(f"| {row['branch_name']} | {row['objective']} | {row['direct_full_cosine']:.6f} | {row['direct_over_full_l2']:.4f} | {row['direct_model_cosine']:.6f} | {row['fp64_component_sum_cancellation_ratio']:.6f} |")
 lines+=['','The cancellation ratio is `||d + m|| / (||d|| + ||m||)` with the saved components added in FP64 for reporting. It does not locate a numerical fault. Native BF16 addition exactly reconstructs every saved full gradient.','',
 'Sixteen clone updates use the unchanged bounded-correction algorithm at steps 0.001 and 0.00025, trust ratio 0.001. All are finite, nonzero and within the realized bound. The updated samples and deltas are saved losslessly with hashes.','',
 'All four CPU full-gradient updates at 0.001 exactly reproduce the previously saved GPU clone latents and deltas: **'+str(report['all_four_prior_gpu_updates_recovered_exactly'])+'**. This supports the CPU arithmetic bridge at those four points, not general device independence.','',
 '| Branch | Objective | Step | Full/direct realized-update cosine | Direct/full realized-update L2 |','|---|---|---:|---:|---:|']
 for row in comparisons:lines.append(f"| {'replay' if row['branch']==0 else 'hold'} | {row['objective']} | {row['step_size']:.5f} | {row['full_direct_realized_delta_cosine']:.6f} | {row['direct_over_full_realized_delta_l2']:.4f} |")
 lines+=['','Dot products against each saved full anchor/pair/combined derivative are retained separately in the [JSON](saved_gradient_geometry.json). Combined and separately summed predictions need not agree numerically. Actual new losses are explicitly unavailable; they require unchanged-model forward probes at these updated latents. Do not infer an action-quality or final-video ranking from these directions.','',
 'Before interpreting the planned GPU response study: verify the original forward/loss state, reproduce the prior full-gradient 0.001 controls, compare realized CPU/GPU updates, keep the other branch fixed for one-branch probes, record quantization/backoff, and preserve every increase as well as decrease. A simultaneous two-branch measurement is a separate test; separate probe loss changes must not simply be added.']
 outputs[2].write_text('\n'.join(lines)+'\n')
 print(json.dumps({'status':report['status'],'counts':count,'prior_gpu_controls_exact':report['all_four_prior_gpu_updates_recovered_exactly'],'geometry':rows,'mode_comparisons':comparisons},indent=2),flush=True)
if __name__=='__main__':main()
