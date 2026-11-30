#!/usr/bin/env python3
"""Interpret all audited local responses; no new inference or arithmetic audit."""
from pathlib import Path
import datetime,hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUN=ROOT/'results/milestone2/gradient_modes_20261129_c4ce4a6de443a721fcea/run.json'
AUDIT=HERE/'independent_verification.json'
RUN_SHA='1640b13b11c481e7becb21b77ef865462b3d4dfac83519b26216b00a5a1f560d'
AUDIT_SHA='86c2fe1fca98515c64e04faa11c021a6466c5d9895794645f1beb2707351e10f'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 out=HERE/'response_interpretation.json';note=HERE/'response_interpretation.md'
 assert not out.exists() and not note.exists(),'Refuse overwrite'
 assert sha(RUN)==RUN_SHA and sha(AUDIT)==AUDIT_SHA
 run=json.loads(RUN.read_text());audit=json.loads(AUDIT.read_text())
 assert run['status']=='completed' and audit['status']=='passed' and audit['run_sha256']==RUN_SHA and not audit['problems']
 probes=audit['probes'];joint=audit['paired_responses'];assert len(probes)==16 and len(joint)==8
 modes=('exact_current_step','stop_gradient_denoiser');objectives=('anchor','combined')
 def counts(rows):
  return {'conditions':len(rows),'decrease':sum(x['active_objective_change_float64']<0 for x in rows),'increase':sum(x['active_objective_change_float64']>0 for x in rows),'zero':sum(x['active_objective_change_float64']==0 for x in rows)}
 single_counts={mode:{'all_objectives':counts([x for x in probes if x['gradient_mode']==mode]),**{obj:counts([x for x in probes if x['gradient_mode']==mode and x['objective']==obj]) for obj in objectives}} for mode in modes}
 joint_counts={mode:counts([x for x in joint if x['gradient_mode']==mode]) for mode in modes}
 def lookup(rows,branch,obj,mode,step):
  found=[x for x in rows if (branch is None or x['branch']==branch) and x['objective']==obj and x['gradient_mode']==mode and x['step_size']==step];assert len(found)==1;return found[0]
 matched=[]
 for branch in (0,1):
  for obj in objectives:
   for strength in (.001,.00025):
    full,direct=[lookup(probes,branch,obj,mode,strength) for mode in modes]
    matched.append({'branch':branch,'objective':obj,'step_size':strength,'direct_minus_full_active_loss':direct['active_objective_change_float64']-full['active_objective_change_float64'],'direct_has_lower_active_loss':direct['active_objective_change_float64']<full['active_objective_change_float64']})
 matched_joint=[]
 for obj in objectives:
  for strength in (.001,.00025):
   full,direct=[lookup(joint,None,obj,mode,strength) for mode in modes]
   matched_joint.append({'objective':obj,'step_size':strength,'direct_minus_full_active_loss':direct['active_objective_change_float64']-full['active_objective_change_float64'],'direct_has_lower_active_loss':direct['active_objective_change_float64']<full['active_objective_change_float64']})
 smaller=[]
 for branch in (0,1):
  for obj in objectives:
   for mode in modes:
    large,small=[lookup(probes,branch,obj,mode,s) for s in (.001,.00025)]
    smaller.append({'branch':branch,'objective':obj,'gradient_mode':mode,'smaller_minus_larger_active_loss':small['active_objective_change_float64']-large['active_objective_change_float64']})
 all_both=[{'objective':x['objective'],'gradient_mode':x['gradient_mode'],'step_size':x['step_size']} for x in joint if x['losses']['anchor']['change_float64']<0 and x['losses']['pair']['change_float64']<0]
 assert all_both==[{'objective':'anchor','gradient_mode':'exact_current_step','step_size':.00025}]
 one=lookup(joint,None,'anchor','exact_current_step',.00025)
 assert one['losses']['anchor_a']['change_float64']>0 and one['losses']['anchor_b']['change_float64']<0
 predictions=[]
 for x in probes:
  key='anchor' if x['objective']=='anchor' else 'total_from_combined_gradient'
  full=x['full_reference_projection'][key];used=x['mode_projection']['used_gradient_objective'];actual=x['active_objective_change_float64']
  predictions.append({'probe_id':x['probe_id'],'full_computed_active_projection':full,'used_mode_gradient_projection':used,'actual_active_loss_change_float64':actual,'actual_decrease':actual<0})
 assert all(x['full_computed_active_projection']<0 and x['used_mode_gradient_projection']<0 for x in predictions)
 cpu=audit['cpu_prediction_reference']['comparisons'];exact=all(x['updated_latent']['exact_native_equal'] and x['realized_delta_fp32']['exact_native_equal'] for x in cpu)
 report={'status':'completed_interpretation_of_passed_audit','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run_sha256':RUN_SHA,'independent_audit_sha256':AUDIT_SHA,'script_sha256':sha(__file__),
  'basis':'All loss values below use the independently reconstructed FP64 losses, not percentages calculated from recorded FP32 reductions.',
  'scope':'One development case/seed/denoising step,16single-branch clones and8derived joint loss rows; not16independent scenes or a final rollout.',
  'single_active_objective_counts':single_counts,'joint_active_objective_counts':joint_counts,'matched_single_mode_comparisons':matched,'matched_joint_mode_comparisons':matched_joint,
  'step_size_comparisons':smaller,'single_first_order_and_observed_changes':predictions,'joint_rows_improving_both_anchor_and_pair':all_both,
  'all16_cpu_gpu_clone_tensors_exact':exact,'all_single_probe_rows':probes,'all_joint_rows':joint,
  'limits':['Condition counts are descriptive and dependent; they are not estimated method success probabilities.',
   'Exact names the saved computational graph, not a higher-precision ground-truth gradient.',
   'The direct mode omits the denoiser Jacobian but retains decoder differentiation.',
   'Nominal strengths are not equal realized doses after native quantization/backoff; preserve the per-probe realized RMS and changed fractions.',
   'Both strength levels were specified before fresh outcomes, but their selection used a previously known state; this remains development diagnosis.',
   'Direct latent support restricted to one camera does not establish unchanged later outputs in other cameras.',
   'No camera-mask objective establishes requested robot motion, action accuracy or physical validity.',
   'No fresh random scenes, final videos, holdout evaluations or new higher-precision model gradients are supplied by this study.'],
  'recommended_next_study':'Prespecify and test a bounded response-checked correction rule, then compare complete development rollouts and an independently checked action-sensitive measurement. Treat this as proposed future work, not a validated fix.',
  'new_model_calls_by_this_script':0,'new_gpu_jobs':0,'holdout_consumed':False}
 assert sha(RUN)==RUN_SHA and sha(AUDIT)==AUDIT_SHA
 out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 lines=['# Independent interpretation of the gradient-mode responses','',
 'The simplified direct path is **not a demonstrated fix** at this state. Its actual losses vary by branch, objective and strength, and reducing the nominal strength does not reliably improve the response. These conclusions use the passed independent native audit (3,350 checks), with all four previous full-strength probes reproduced exactly. All 16 saved CPU clone latents and deltas also match the new GPU clones exactly.','',
 'This is one development case, one seed and one denoising step. The sixteen single-branch conditions and eight joint calculations are dependent measurements, not independent trials. Neither direction is higher-precision ground truth. The other original branch remains fixed in each single-branch probe; joint losses are recomputed from both corresponding updated videos.','',
 'For single-branch probes, the active objective falls in 5/8 full-computed conditions (anchor 2/4, combined 3/4) and 3/8 direct conditions (anchor 2/4, combined 1/4). The direct mode has lower active loss than its matched full-computed condition in 2/8 comparisons. These counts describe this grid only. Every computed first-order active projection is negative, yet eight actual responses increase the active objective. This does not isolate BF16, nonlinearity, quantization, or another component as the cause.','',
 'The table shows **percent change from the common original state**, using independent FP64 pixel-energy reconstruction. Negative means lower loss. The active objective is anchor for anchor-guided updates and anchor+pair for combined-guided updates.','',
 '| Objective | Direction | Step | Anchor % | Pair % | Active objective % |','|---|---|---:|---:|---:|---:|']
 for x in joint:
  active='anchor' if x['objective']=='anchor' else 'total';loss=x['losses'];mode='full computed' if x['gradient_mode']=='exact_current_step' else 'direct'
  lines.append(f"| {x['objective']} | {mode} | {x['step_size']:.5f} | {100*loss['anchor']['relative_change_float64']:+.4f} | {100*loss['pair']['relative_change_float64']:+.4f} | {100*loss[active]['relative_change_float64']:+.4f} |")
 lines+=['',
 'Only the full-computed anchor update at 0.00025 lowers both joint anchor and pair energies in this grid. Its joint anchor reduction is small, and it combines a worse replay-branch anchor with a better hold-branch anchor. It should not be promoted as uniform stabilization or selected as a new default from this single retrospective state.','',
 'The full combined update at 0.001 lowers joint total energy by reducing pair disagreement while increasing anchor error. The direct combined update at 0.00025 shows the same kind of tradeoff. Conversely, the direct combined update at 0.001 reduces anchor error while increasing pair disagreement and total energy. A favorable combined loss alone therefore remains insufficient for the original background-stability claim.','',
 'The mode comparison also changes realized movement: at 0.001, hold-branch direct updates back off and realize about half the full-update RMS. Both modes remain bounded, but a bound controls displacement rather than guaranteeing improvement. Exact CPU/GPU clone agreement validates the arithmetic comparison here; it does not make nominal strengths equivalent or establish derivative accuracy.','',
 'The next scientific question is whether a prespecified correction can check actual local response and reject an unwanted increase, then retain a benefit over complete development rollouts. That would require new evidence. An independently checked action-sensitive measure is still needed before claiming preserved robot motion. The saved camera-band analysis is spatial accounting only.','',
 'All single and joint rows, exact input identities, descriptive counts and limitations are retained in [response_interpretation.json](response_interpretation.json). The raw evidence is [independently audited](independent_verification.json). The first audit attempt and its supplemental FP32-versus-FP64 percentage-basis correction are preserved; no model rerun or relaxed tolerance was used to resolve that bookkeeping error.']
 note.write_text('\n'.join(lines)+'\n')
 print(json.dumps({'status':report['status'],'single_counts':single_counts,'joint_counts':joint_counts,'all16_cpu_gpu_exact':exact,'direct_lower_active_loss_single':sum(x['direct_has_lower_active_loss'] for x in matched),'direct_lower_active_loss_joint':sum(x['direct_has_lower_active_loss'] for x in matched_joint)},indent=2))
if __name__=='__main__':main()
