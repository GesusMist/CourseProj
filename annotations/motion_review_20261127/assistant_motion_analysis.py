import csv,hashlib,json,math
from pathlib import Path
p=Path('/home/shig/CS689Zhengzhong/annotations/motion_review_20261127')
review=json.loads((p/'assistant_review.json').read_text()); key=json.loads((p/'identity_key.json').read_text())
labels={t['task_id']:t for t in review['tasks']}; sources=key['sources']; cases=sorted({s['case_id'] for s in sources})
by_source={(s['case_id'],s['method'],s['array_key'],s['slot']):(s,labels[s['task_id']]) for s in sources}
rows=[]; case_results={}
def disp(a,b):return [b['gripper_xy'][j]-a['gripper_xy'][j] for j in (0,1)]
def mag(d):return math.hypot(*d)
for case in cases:
 _,initial=by_source[case,'M0','initial',0];_,factual=by_source[case,'M0','factual_reference',4]
 valid_ref=initial['visibility']=='visible' and factual['visibility']=='visible'
 target=disp(initial,factual) if valid_ref else None
 tnorm=mag(target) if target else None
 tthresh=2*(initial['uncertainty_radius_pixels']+factual['uncertainty_radius_pixels']) if valid_ref else None
 tdetect=bool(valid_ref and tnorm>tthresh)
 case_results[case]={'initial_task_id':initial['task_id'],'factual_endpoint_task_id':factual['task_id'],'factual_displacement_xy_pixels':target,'factual_displacement_pixels':tnorm,'factual_detectability_threshold_pixels':tthresh,'factual_motion_detectable':tdetect}
 for method in ('M0','B_anchor','M2'):
  for branch in ('a','b'):
   source,end=by_source[case,method,'generated_'+branch,4]
   visible=initial['visibility']=='visible' and end['visibility']=='visible'
   displacement=disp(initial,end) if visible else None
   norm=mag(displacement) if visible else None
   threshold=2*(initial['uncertainty_radius_pixels']+end['uncertainty_radius_pixels']) if visible else None
   detectable=bool(visible and norm>threshold)
   eligible=bool(branch=='a' and tdetect and detectable)
   cosine=sum(x*y for x,y in zip(target,displacement))/(tnorm*norm) if eligible else None
   reason='hold_has_no_factual_reference_direction_not_scored' if branch=='b' else 'ambiguous_initial_or_endpoint' if not (visible and valid_ref) else 'factual_motion_below_uncertainty_threshold' if not tdetect else 'generated_motion_below_uncertainty_threshold' if not detectable else None
   rows.append({'case_id':case,'seed':0,'method':method,'branch':'replay' if branch=='a' else 'hold','task_id':end['task_id'],
       'reviewer_type':'assistant','human_validated':False,'initial_visible':initial['visibility']=='visible','endpoint_visible':end['visibility']=='visible',
       'initial_x':initial['gripper_xy'][0] if initial['gripper_xy'] else None,'initial_y':initial['gripper_xy'][1] if initial['gripper_xy'] else None,
       'endpoint_x':end['gripper_xy'][0] if end['gripper_xy'] else None,'endpoint_y':end['gripper_xy'][1] if end['gripper_xy'] else None,
       'displacement_pixels':norm,'sum_uncertainty_radii_pixels':threshold/2 if threshold is not None else None,'detectability_threshold_pixels':threshold,
       'motion_detectable':detectable,'factual_displacement_pixels':tnorm if branch=='a' else None,
       'replay_direction_eligible':eligible,'replay_direction_cosine':cosine,'unavailable_reason':reason})
summary={'schema_version':'assistant_motion_summary_v1','reviewer_type':'assistant','status':'exploratory_measurements_insufficient_for_action_claims','human_validation':False,'prior_exposure_disclosed':True,
 'review_sha256':hashlib.sha256((p/'assistant_review.json').read_bytes()).hexdigest(),'identity_key_sha256':hashlib.sha256((p/'identity_key.json').read_bytes()).hexdigest(),
 'counts':{'frames_reviewed':30,'visible_landmark_frames':10,'ambiguous_landmark_frames':20,'case_method_branch_rows':18,'replay_rows':9,'direction_eligible_replay_rows':sum(r['replay_direction_eligible'] for r in rows),'hold_rows':9,'hold_rows_with_visible_endpoints':sum(r['branch']=='hold' and r['endpoint_visible'] and r['initial_visible'] for r in rows)},
 'case_results':case_results,'rows':rows,'conclusion':'No replay row meets the conservative direction-scoring rule. Case1799 has recognizable motion, but generated endpoint displacement is too close to the assistant uncertainty threshold for a validated direction score. Three visually estimated hold endpoints coincide with the initial point; this does not establish exact zero drift. No M0/anchor/M2 ranking is resolved.',
 'limitations':['These are approximate assistant judgments, not human ground truth.','Uncertainty radii are visual estimates, not calibrated confidence bounds.','The three methods receive indistinguishable approximate coordinates at this resolution; subpixel differences cannot be inferred.','All ambiguous/low-displacement cases remain in denominators.','No final-video efficacy, physical causality, improved action response, or guidance target validity follows.']}
with (p/'assistant_motion_summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False);f.write('\n')
with (p/'assistant_motion_rows.csv').open('x') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({'counts':summary['counts'],'case_results':case_results,'conclusion':summary['conclusion']},indent=2))
