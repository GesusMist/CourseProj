"""Readable descriptive tables from the completed independent native-array audit."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,default=HERE/'independent_verification.json');a=p.parse_args()
audit=json.loads(a.audit.read_text());assert audit['status']=='passed' and not audit['problems']
out=HERE/'analysis';out.mkdir(exist_ok=False)
rows=[]
for method,values in audit['recomputed_metrics_float64'].items():
 drift=np.asarray(values['per_frame_drift_mean']);gap=np.asarray(values['per_frame_pair_difference'])
 for label,start,end in [('original_future_slots',1,5),('all_future_slots',1,25),('new_later_future_slots',5,25)]:
  rows.append({'method':method,'interval':label,'frames':end-start,'nominal_start_seconds':start/5,'nominal_end_seconds':(end-1)/5,'background_drift_mean':float(drift[start:end].mean()),'pair_gap_mean':float(gap[start:end].mean())})
 rows.append({'method':method,'interval':'final_frame','frames':1,'nominal_start_seconds':4.8,'nominal_end_seconds':4.8,'background_drift_mean':float(drift[-1]),'pair_gap_mean':float(gap[-1])})
with (out/'time_interval_metrics.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
full={r['method']:r for r in rows if r['interval']=='all_future_slots'}
contrasts={}
for method in ['M0','M2']:
 contrasts[method+'_minus_B_anchor']={k:full[method][k]-full['B_anchor'][k] for k in ['background_drift_mean','pair_gap_mean']}
report={'status':'derived_from_passed_independent_audit','run_id':audit['run_id'],'run_sha256':audit['run_sha256'],'audit_sha256':hashlib.sha256(a.audit.read_bytes()).hexdigest(),'single_case_seed':True,'independent_physical_scenes_established':False,'rows':rows,'all_future_contrasts':contrasts,'notes':['Descriptive one-case/seed data; no statistical significance or generalization claim.','Original view1 mask is fixed and has not been independently validated as unaffected over longer replay.','Longer recorded replay includes orientation and gripper changes; duration-only effects are not isolated.','First current slot excluded from future means; all future means weight each retained nominal frame equally.']}
(out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
