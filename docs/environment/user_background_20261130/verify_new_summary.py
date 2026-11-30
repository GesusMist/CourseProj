#!/usr/bin/env python3
"""Independently verify all new/old/reused-baseline summaries from native arrays."""
import collections,csv,json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from verify_rescoring import ROOT,HERE,Audit,read,sha,independent_masks
OUT=ROOT/'results/analysis/user_background_new_generation_20261130'
KEYS=('Dobs_a','Dobs_b','Dobs','pair_gap','R0_a','R0_b','R0','Dself_a','Dself_b','Dself')
SCOPES=('external_0','external_1','both_external_equal')
def rows(name):
 with (OUT/name).open(newline='') as f:return list(csv.DictReader(f))
def pct(a,b):return None if b==0 else 100*(a-b)/b
def value(x):return None if x=='' or x is None else float(x)
def change_series(a,b,i,m):
 a=a.astype(np.float64).reshape(5,3,-1);b=b.astype(np.float64).reshape(5,3,-1);i=i.astype(np.float64).reshape(1,3,-1);keep=m.ravel();den=3*int(m.sum())
 def dist(x,y):return np.abs(x-y)[:,:,keep].sum(axis=(1,2))/den
 da=dist(a,i);db=dist(b,i);sa=dist(a,a[:1]);sb=dist(b,b[:1])
 return {'Dobs_a':da,'Dobs_b':db,'Dobs':(da+db)/2,'pair_gap':dist(a,b),'R0_a':np.repeat(da[0],5),'R0_b':np.repeat(db[0],5),'R0':np.repeat((da[0]+db[0])/2,5),'Dself_a':sa,'Dself_b':sb,'Dself':(sa+sb)/2}
def balanced(rr,key):
 cases=collections.defaultdict(list)
 for r in rr:cases[r['case_id']].append(r[key])
 return float(np.mean([np.mean(v) for v in cases.values()]))
def main():
 a=Audit();masks,_=independent_masks(a);s=read(OUT/'summary.json');records=read(OUT/'records.json');hashes=read(OUT/'output_hashes.json')
 for name,digest in hashes.items():a.pin(OUT/name,digest)
 a.pin(OUT/'output_hashes.json')
 native=read(HERE/'independent_new_generation_verification.json');a.pin(HERE/'independent_new_generation_verification.json',s['independent_native_audit_sha256'])
 a.check(s['status']==native['status']=='passed' and s['run_sha256']==native['run_sha256'],'completed independently audited generation')
 a.check(len(records)==42 and collections.Counter(r['generation'] for r in records)=={'new':18,'old':18,'reused_M0':6},'18main+18oldguided+6reusedM0; controls excluded')
 computed={};byid={r['record_id']:r for r in records};a.check(len(byid)==42,'unique native record IDs')
 for r in records:
  path=Path(r['arrays_path']);a.pin(path,r['arrays_sha256'])
  with np.load(path,allow_pickle=False) as z:
   per=[change_series(z['generated_a'][v],z['generated_b'][v],z['initial'][v],masks[(r['case_id'],v)]) for v in (0,1)]
  series={SCOPES[0]:per[0],SCOPES[1]:per[1],SCOPES[2]:{k:(per[0][k]+per[1][k])/2 for k in KEYS}}
  for scope,ss in series.items():computed[(r['record_id'],scope)]={'series':ss,'mean':{k:float(ss[k][1:].sum()/4) for k in KEYS}}
 units=rows('per_unit.csv');a.check(len(units)==126,'all126per-unit rows');independent=[];seen=set()
 for row in units:
  key=(row['record_id'],row['view_scope']);a.check(key not in seen,'unique per-unit row');seen.add(key);c=computed[key];r=byid[key[0]]
  for f in ['case_id','method','generation','guidance_views']:a.check(row[f]==r[f],'unit identity '+f)
  a.check(int(row['seed'])==r['seed'],'unit seed identity')
  for k in KEYS:a.near(row[k],c['mean'][k],'unit '+k)
  a.near(row['static_generated_frame0_Dobs'],c['mean']['R0'],'static appearance baseline');a.near(row['static_generated_frame0_Dself'],0,'static within-video baseline')
  independent.append({**r,'view_scope':key[1],**c['mean']})
 frames=rows('per_frame.csv');a.check(len(frames)==630,'all630frame rows');seen=set()
 for row in frames:
  key=(row['record_id'],row['view_scope']);slot=int(row['slot']);identity=(*key,slot);a.check(identity not in seen,'unique frame');seen.add(identity)
  a.check(row['included_in_future_summary']==str(slot>0),'slot0 excluded from future summary')
  for k in KEYS:a.near(row[k],computed[key]['series'][k][slot],'frame '+k)
 groups=collections.defaultdict(list)
 for r in independent:groups[(r['generation'],r['method'],r['view_scope'])].append(r)
 agg=rows('aggregates.csv');a.check(len(agg)==21,'21aggregate groups')
 for row in agg:
  key=(row['generation'],row['method'],row['view_scope']);rr=groups[key]
  a.check(len(rr)==6 and len({r['case_id'] for r in rr})==3 and int(row['cases'])==3 and int(row['case_seed_units'])==6,'balanced3case×2seed group')
  for k in KEYS:a.near(row[k],balanced(rr,k),'aggregate '+k)
 contrasts=rows('contrasts.csv');a.check(len(contrasts)==1260,'all1260contrast rows')
 for row in contrasts:
  key=(row['generation'],row['method'],row['view_scope']);rr=groups[key];ref=groups[(row['reference_generation'],row['reference_method'],row['view_scope'])];refidx={(r['case_id'],r['seed']):r for r in ref};pairs=[(r,refidx[(r['case_id'],r['seed'])]) for r in rr];k=row['metric']
  if row['level']=='case_seed':
   left,right=next((x,y) for x,y in pairs if x['case_id']==row['case_id'] and x['seed']==int(row['seed']));v,b=left[k],right[k]
  else:
   a.check(row['level']=='six_unit_mean','six-unit contrast level');v,b=balanced([x for x,y in pairs],k),balanced([y for x,y in pairs],k)
   for kind,test in [('better',lambda x,y:x<y),('equal',lambda x,y:x==y),('worse',lambda x,y:x>y)]:a.check(int(row['units_'+kind])==sum(test(x[k],y[k]) for x,y in pairs),'contrast '+kind)
  for label,want in [('value',v),('reference',b),('delta',v-b),('percent_change',pct(v,b))]:a.near(value(row[label]),want,'contrast '+label,atol=1e-9 if label=='percent_change' else 1e-12)
 joint=rows('both_metrics_counts.csv');a.check(len(joint)==126,'all126jointcomparison rows')
 for row in joint:
  current=groups[(row['generation'],row['method'],row['view_scope'])];ref=groups[(row['reference_generation'],row['reference_method'],row['view_scope'])];idx={(r['case_id'],r['seed']):r for r in ref};pairs=[(r,idx[(r['case_id'],r['seed'])]) for r in current]
  if row['level']=='case_seed':
   pairs=[(x,y) for x,y in pairs if x['case_id']==row['case_id'] and x['seed']==int(row['seed'])];a.check(len(pairs)==1,'joint matched identity')
  checks={'both_primary_metrics_better':lambda x,y:x['Dobs']<y['Dobs'] and x['pair_gap']<y['pair_gap'],'drift_better':lambda x,y:x['Dobs']<y['Dobs'],'pair_gap_better':lambda x,y:x['pair_gap']<y['pair_gap']}
  if row['level']=='six_unit_count':checks['both_primary_metrics_worse']=lambda x,y:x['Dobs']>y['Dobs'] and x['pair_gap']>y['pair_gap']
  for k,test in checks.items():
   wanted=sum(test(x,y) for x,y in pairs)
   a.check((row[k]=='True')==bool(wanted) if row['level']=='case_seed' else int(row[k])==wanted,'joint metrics '+k)
 # Bind summary copies to independently verified CSV rows and report no freshM0 replication overclaim.
 for key,file,selector in [('aggregates','aggregates.csv',None),('aggregate_contrasts','contrasts.csv','six_unit_mean'),('both_metrics_counts','both_metrics_counts.csv','six_unit_count')]:
  source=rows(file);source=[r for r in source if selector is None or r['level']==selector]
  a.check(len(s[key])==len(source),'summary duplicate row count '+key)
  for actual,copy in zip(s[key],source):
   for k,v in actual.items():
    if isinstance(v,(float,int)) and not isinstance(v,bool):a.near(copy[k],v,'summary duplicate '+k,atol=1e-12)
    else:a.check(str(v)==copy[k] if v is not None else copy[k]=='','summary duplicate field '+k)
 a.check((s['new_main_pairs'],s['excluded_technical_pairs'],s['reused_old_M0_pairs'],s['unique_case_seed_units'])==(18,2,6,6),'scientific sample counts')
 for p,digest in s['input_hashes'].items():a.pin(Path(p),digest)
 a.unchanged()
 report={'kind':'independent_new_generation_summary_audit','status':'passed' if not a.problems else 'failed','created_utc':datetime.now(timezone.utc).isoformat(),'checks':a.checks,'problems':a.problems,'max_numeric_error':a.max_numeric_error,'summary_sha256':sha(OUT/'summary.json'),'run_sha256':s['run_sha256'],'native_records':42,'per_unit_rows':126,'per_frame_rows':630,'aggregate_rows':21,'contrast_rows':1260,'joint_comparison_rows':126,'inputs_rehashed_after':True,'input_hashes':a.inputs,'script_sha256':sha(__file__),'scope':'All new/old/reusedM0 per-frame metrics and balanced aggregates/contrasts/joint counts independently recomputed from native arrays with exact user masks; technical controls excluded from scientific means.'}
 path=HERE/'independent_new_summary_verification.json'
 if path.exists():raise RuntimeError('Preserve prior verification')
 path.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='input_hashes'},indent=2))
 if a.problems:raise SystemExit(1)
if __name__=='__main__':main()
