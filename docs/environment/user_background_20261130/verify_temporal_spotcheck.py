#!/usr/bin/env python3
"""Small independent spot check of short+long frame-zero temporal diagnostics."""
import csv,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from verify_rescoring import ROOT,HERE,Audit,read,sha,independent_masks
OUT=ROOT/'results/analysis/user_background_20261130/temporal_diagnostic'
EXPECTED='8e1fff9dcb8438713342aa4ec2af53e7c789f03950c49df8df1c0b69e3f3978d'
audit=Audit();masks,_=independent_masks(audit);audit.pin(OUT/'summary.json',EXPECTED)
records=read(ROOT/'results/analysis/user_background_20261130/records.json')
chosen=[r for r in records if r['case_id']=='official_899_start8' and r['seed']==0 and r['method']=='B_anchor' and (r['campaign']=='strict_matrix' or r['record_type']=='long_rollout')]
audit.check(len(chosen)==2,'one matched short and one long anchor example')
rows=list(csv.DictReader((OUT/'per_record.csv').open()));audit.pin(OUT/'per_record.csv')
checked=[]
for r in chosen:
 path=ROOT/r['arrays_path'];audit.pin(path,r['arrays_sha256'])
 with np.load(path,allow_pickle=False) as z:
  actual={}
  for branch in ['a','b']:
   for v in [0,1]:
    x=z['generated_'+branch][v].astype(np.float64).reshape(-1,3,61440);i=z['initial'][v].astype(np.float64).reshape(1,3,61440);mask=masks[(r['case_id'],v)].ravel();n=3*int(mask.sum());t=len(x)-1
    d={'R0':float(np.abs(x[:1]-i)[:,:,mask].sum()/n),'Dobs':float(np.abs(x[1:]-i)[:,:,mask].sum()/(n*t)),'Dself':float(np.abs(x[1:]-x[:1])[:,:,mask].sum()/(n*t))}
    actual[(branch,'external_'+str(v))]=d
   actual[(branch,'both_external_equal')]={k:(actual[(branch,'external_0')][k]+actual[(branch,'external_1')][k])/2 for k in d}
  for scope in ['external_0','external_1','both_external_equal']:
   actual[('branch_mean',scope)]={k:(actual[('a',scope)][k]+actual[('b',scope)][k])/2 for k in d}
 for (branch,scope),d in actual.items():
  matches=[row for row in rows if row['record_id']==r['record_id'] and row['branch']==branch and row['view_scope']==scope];audit.check(len(matches)==1,'unique temporal spot row')
  row=matches[0]
  for k,value in d.items():audit.near(row[k],value,'independent temporal '+k)
  audit.near(row['static_generated_frame0_Dobs'],d['R0'],'static generated frame0 appearance discrepancy')
  audit.near(row['static_generated_frame0_Dself'],0,'static generated frame0 within-video change zero')
  audit.check(abs(d['R0']-d['Dself'])<=d['Dobs']+1e-14 and d['Dobs']<=d['R0']+d['Dself']+1e-14,'triangle bound, not additivity')
  checked.append({'record_id':r['record_id'],'branch':branch,'view_scope':scope,**d})
audit.unchanged()
report={'kind':'independent_temporal_diagnostic_spotcheck','status':'passed' if not audit.problems else 'failed','checks':audit.checks,'problems':audit.problems,'created_utc':datetime.now(timezone.utc).isoformat(),'producer_summary_sha256':EXPECTED,'records_checked':2,'branch_camera_scope_rows_checked':len(checked),'max_numeric_error':audit.max_numeric_error,'checked_rows':checked,'inputs':audit.inputs,'script_sha256':sha(__file__),'interpretation':'R0 is appearance discrepancy at generated slot0; Dobs compares future to observed initial; Dself compares future to generated slot0. They are not additive components and no corrected score is obtained by subtraction.','limits':'Independent numerical spot check of one strict short anchor and one long anchor, not a new all-row audit or action-validity claim.'}
path=HERE/'independent_temporal_spotcheck.json';assert not path.exists();path.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('checked_rows','inputs')},indent=2))
if audit.problems:raise SystemExit(1)
