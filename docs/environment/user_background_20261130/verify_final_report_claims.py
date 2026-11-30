"""Check displayed study tables against already independently audited evidence."""
from pathlib import Path
from datetime import datetime, timezone
from html.parser import HTMLParser
import csv, hashlib, json
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
checks=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads((ROOT/p).read_text())
def check(label, condition):
 checks.append({'label':label,'passed':bool(condition)})
 if not condition:raise AssertionError(label)
def one(rows, **filters):
 a=[r for r in rows if all(r.get(k)==v for k,v in filters.items())]
 check('unique '+str(filters),len(a)==1)
 return a[0]
paths=['docs/user_background_study_20261130.md','docs/environment/user_background_20261130/report/index.html','docs/environment/user_background_20261130/report/report_manifest.json','docs/environment/user_background_20261130/report_final_checks.json','results/analysis/user_background_20261130/summary.json','results/analysis/user_background_20261130/temporal_diagnostic/summary.json','results/analysis/user_background_new_generation_20261130/summary.json','docs/environment/user_background_20261130/historical_case_summary.csv','docs/environment/user_background_20261130/independent_cpu_rescoring_verification.json','docs/environment/user_background_20261130/independent_new_generation_verification.json','docs/environment/user_background_20261130/independent_new_summary_verification.json','docs/environment/user_background_20261130/job_accounting.json']
pins={p:sha(ROOT/p) for p in paths}
md=(ROOT/paths[0]).read_text();html=(ROOT/paths[1]).read_text()
old=read(paths[4]);temporal=read(paths[5]);new=read(paths[6])
for p in paths[8:11]:check(p+' passed',read(p)['status']=='passed')
reportchecks=read(paths[3]);check('peer report validation passed',reportchecks['status']=='passed');check('peer validation binds current HTML',reportchecks['html_sha256']==pins[paths[1]]);check('peer validation binds current manifest',reportchecks['report_manifest_sha256']==pins[paths[2]])
tables=[];active=[]
for line in md.splitlines()+['']:
 if line.startswith('|'):active.append([v.strip() for v in line.strip('|').split('|')])
 elif active:tables.append(active);active=[]
check('eight Markdown tables',len(tables)==8)
labels={'Unguided (M0)':'M0','Independent anchoring':'B_anchor','Full pairing + anchoring':'M2_full','Quarter pairing + anchoring':'M2_pair_quarter'}
def oldrow(group,method,scope='both_external_equal',mask='user'):
 return one(old['aggregates'],group=group,method=method,view_scope=scope,mask_version=mask)
def newrow(generation,method):return one(new['aggregates'],generation=generation,method=method,view_scope='both_external_equal')
for table_id,group in [(1,'strict_matrix'),(2,'historical_all_15_case_weighted'),(4,'long_rollout')]:
 for row in tables[table_id][2:]:
  r=oldrow(group,labels[row[0]])
  for j,key in enumerate(['drift_mean','pair_gap'],1):check(f'{group} {row[0]} {key}',row[j]==f'{r[key]:.9f}')
with (ROOT/paths[7]).open() as f:cases=list(csv.DictReader(f))
for row in tables[3][2:]:
 case=row[0].strip('`');rr={m:one(cases,case_id=case,method=('M2' if m=='M2_full' else m)) for m in ['M0','B_anchor','M2_full']}
 check(case+' seeds',all(str(x['seed_count'])==row[1] for x in rr.values()))
 for j,(method,key) in enumerate([('M0','both_views_drift'),('B_anchor','both_views_drift'),('M2_full','both_views_drift'),('B_anchor','both_views_pair_gap'),('M2_full','both_views_pair_gap')],2):check(case+' '+method+' '+key,row[j]==f'{float(rr[method][key]):.7f}')
for row in tables[5][2:]:
 r=one(temporal['aggregates'],campaign='strict_matrix',method_label=row[0],branch='branch_mean',view_scope='both_external_equal')
 for j,key in enumerate(['R0','Dobs','Dself'],1):check('historical temporal '+row[0]+' '+key,row[j]==f'{r[key]:.8f}')
newlabels={'Unguided M0 (six historical outputs reused)':('reused_M0','M0'),'New independent anchoring':('new','B_anchor'),'New full pairing + anchoring':('new','M2_full'),'New quarter pairing + anchoring':('new','M2_quarter')}
for table_id,keys in [(6,['Dobs','pair_gap']),(7,['R0','Dself'])]:
 for row in tables[table_id][2:]:
  r=newrow(*newlabels[row[0]])
  for j,key in enumerate(keys,1):check('new table '+row[0]+' '+key,row[j]==f'{r[key]:.9f}')
def pct(a,b,key):return 100*(a[key]/b[key]-1)
percentages=[]
def percentage(label,value,places,positive=True):
 token=f'{abs(value):.{places}f}%';check(label+' displayed '+token,token in md);percentages.append({'claim':label,'computed_percent':value,'display_token':token})
a=newrow('new','B_anchor');m0=newrow('reused_M0','M0')
for method in ['M2_full','M2_quarter']:
 r=newrow('new',method)
 for key in ['Dobs','pair_gap']:percentage(method+' vs new anchor '+key,pct(r,a,key),4)
 percentage(method+' vs new anchor Dself',pct(r,a,'Dself'),4)
for method in ['B_anchor','M2_full','M2_quarter']:
 for key in ['Dobs','pair_gap']:percentage('new vs old '+method+' '+key,pct(newrow('new',method),newrow('old',method),key),4)
for key in ['Dobs','pair_gap']:percentage('new anchor vs reused M0 '+key,pct(a,m0,key),4)
for group in ['strict_matrix','historical_all_15_case_weighted','long_rollout']:
 for key in ['drift_mean','pair_gap']:percentage(group+' full vs anchor '+key,pct(oldrow(group,'M2_full'),oldrow(group,'B_anchor'),key),4)
for key,places in [('drift_mean',5),('pair_gap',4)]:percentage('strict quarter vs anchor '+key,pct(oldrow('strict_matrix','M2_pair_quarter'),oldrow('strict_matrix','B_anchor'),key),places)
for mask in ['historical','user']:
 for key in ['drift_mean','pair_gap']:percentage('preferred camera '+mask+' full vs anchor '+key,pct(oldrow('strict_matrix','M2_full','historical_preferred',mask),oldrow('strict_matrix','B_anchor','historical_preferred',mask),key),4)
accounting=read(paths[11]);check('allocation seconds',accounting['further_study_gpu_seconds']==993 and accounting['total_gpu_seconds']==15618);check('estimated charge',accounting['estimated_further_study_su']==37.2375);check('no active project jobs at accounting timestamp',accounting['active_project_jobs']==[])
for p,d in pins.items():check('input unchanged '+p,sha(ROOT/p)==d)
manual=[
 'Read the full Markdown report and all non-repeated HTML narrative. Main effect directions and exact six-unit/joint-win statements match the separate independently audited per-unit and aggregate outputs.',
 '18 scientific pairs and 2 excluded controls; 6 reused historical M0 units and only 1 fresh M0 bridge are disclosed. All 15 historical cases are distinct from the strict 3-window/2-seed study.',
 'Native versus historical generation, historical rescoring, and the existing single five-second example are separated. New clips are 5 frames at 5 FPS: 1 second display, 0.8 seconds first-to-last frame.',
 'Equal-camera normalization, unchanged saved outputs during rescoring, and simultaneous mask geometry/guided-camera-count changes are stated. No isolated mask-quality causal claim.',
 'R0, Dobs, and Dself are nonadditive absolute distances; no subtraction correction or action-accuracy inference from static/agreeing branches.',
 'Draft mask authorization and exact same-camera propagation remain explicit; masks are not certified action-invariant over the horizon. Five examples have unvalidated factual future provenance.',
 'No physical action-accuracy, held-action ground truth, heldout/generalization, or significance claim; proposed single-camera isolation and future long reruns are not presented as completed.',
 'Report browser/render/link validation is attributed to the separate 803-check report_final_checks.json; this review does not independently repeat visual browser validation.'
]
receipt={'status':'passed','created_utc':datetime.now(timezone.utc).isoformat(),'scope':'Final displayed-value and scientific-claim review against already independently audited frozen evidence; no production, report, model, or mask mutation.','automated_checks':len(checks),'problems':[],'inputs':pins,'script_sha256':sha(Path(__file__)),'checks':checks,'percent_claims':percentages,'manual_review':manual}
out=HERE/'final_report_claim_review.json';out.write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps({'status':'passed','checks':len(checks),'output':str(out.relative_to(ROOT)),'sha256':sha(out)}))
