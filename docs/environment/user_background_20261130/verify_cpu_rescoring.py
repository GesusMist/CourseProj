#!/usr/bin/env python3
"""Recompute every saved-output score independently using native arrays and raw RLE."""
import collections,csv,json,sys
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from verify_rescoring import ROOT,HERE,Audit,read,sha,independent_masks,MASK_MANIFEST_SHA
OUT=ROOT/'results/analysis/user_background_20261130'
KEYS=('drift_a','drift_b','drift_mean','pair_gap')
HIST={'pilot_a7a01624017344a5e44d','pilot_d113f4377475af3cc0c2','pilot_df65187a49d6b9719443'}
STRICT={'strict_pilot_e345fbd3e50a20b3d9c4','strict_pilot_d50b0002ee26201b1656'}
def csvrows(name):
 with (OUT/name).open(newline='') as f:return list(csv.DictReader(f))
def nullable(x):return None if x is None or x=='' else float(x)
def frame_distance(video,other,mask):
 # Explicit sum / RGB / selected native pixels, independent of producer's indexing mean.
 t=len(video);flat=np.asarray(video,dtype=np.float64).reshape(t,3,-1)
 ref=np.asarray(other,dtype=np.float64)
 if ref.ndim==3:ref=ref[None]
 ref=ref.reshape(len(ref),3,-1)
 return np.abs(flat-ref)[:,:,mask.ravel()].sum(axis=(1,2),dtype=np.float64)/(3*int(mask.sum()))
def series(a,b,initial,mask):
 da=frame_distance(a[1:],initial,mask)
 if b is None:return dict(drift_a=da,drift_b=None,drift_mean=da,pair_gap=None)
 db=frame_distance(b[1:],initial,mask);gap=frame_distance(a[1:],b[1:],mask)
 return dict(drift_a=da,drift_b=db,drift_mean=(da+db)/2,pair_gap=gap)
def smean(s):return {k:None if s[k] is None else float(np.average(s[k])) for k in KEYS}
def weighted(rows,k):
 bycase=collections.defaultdict(list)
 for r in rows:bycase[r['case_id']].append(r[k])
 return float(np.average([np.average(v) for v in bycase.values()]))
def ratio(v,r):return None if r==0 else 100*(v-r)/r

def main():
 audit=Audit();masks,m=independent_masks(audit)
 summary=read(OUT/'summary.json');records=read(OUT/'records.json');output_hashes=read(OUT/'output_hashes.json')
 for name,digest in output_hashes.items():audit.pin(OUT/name,digest)
 audit.pin(OUT/'output_hashes.json')
 audit.check(summary['status']=='passed' and summary['mask_manifest_sha256']==MASK_MANIFEST_SHA,'producer completed on exact masks')
 audit.check(len(records)==211 and len({r['record_id'] for r in records})==211,'all211 distinct saved prediction records')
 audit.check(collections.Counter(r['record_type'] for r in records)=={'short_pair':177,'long_rollout':3,'long_chunk':18,'long_chunk_control':1,'early_single_video_technical':12},'record type coverage')
 audit.check(len({r['case_id'] for r in records})==15,'all15case IDs')
 for rel,digest in summary['input_hashes'].items():audit.pin(ROOT/rel,digest)
 inventory=read(ROOT/'annotations/background_review_20261130/source_inventory.json')
 oldmasks={};oldviews={};startframes={};initials={};cachepaths={}
 for s in inventory['sources']:
  cid=s['case_id'];startframes[cid]=s['frame_index'];cachepaths[cid]=s['cache_path']
  if cid not in initials:
   with np.load(ROOT/s['cache_path'],allow_pickle=False) as z:initials[cid]=z['initial'].copy()
  if s['existing_mask']:
   oldmasks[cid]=np.load(ROOT/s['existing_mask']['path'],allow_pickle=False).astype(bool);oldviews[cid]=s['view_index']
 preferred={r['case_id']:r['view_index'] for r in m['preferred_views']}
 computed={};meta={r['record_id']:r for r in records}
 for r in records:
  cid=r['case_id'];rid=r['record_id'];arpath=ROOT/r['arrays_path'];audit.pin(arpath,r['arrays_sha256'])
  with np.load(arpath,allow_pickle=False) as z:
   if r['record_type']!='early_single_video_technical':
    a=z['generated_a'];b=z['generated_b']
   elif r['canonicalization']=='uint8/255':a=z['generated_uint8'].transpose(0,1,4,2,3).astype(np.float64)/255.;b=None
   elif r['canonicalization']=='stored float01':a=z['generated_float01'];b=None
   else:a=np.clip(z[rid.split('/')[-1]]/np.float32(2)+np.float32(.5),0,1);b=None
   if 'initial' in z:audit.equal(z['initial'],initials[cid],'saved own initial '+rid)
   if 'mask' in z:audit.equal(z['mask'].astype(bool),oldmasks[cid],'saved old mask '+rid)
   count=a.shape[1];audit.check(a.shape==(3,count,3,192,320) and count in (5,25),'generated layout '+rid)
   audit.check(np.isfinite(a).all() and a.min()>=0 and a.max()<=1,'float01 generated A '+rid)
   audit.check(b is None or (b.shape==a.shape and np.isfinite(b).all() and b.min()>=0 and b.max()<=1),'float01 generated B '+rid)
   audit.check(r['future_slots']==list(range(1,count)) and r['future_frame_count']==count-1,'future slots '+rid)
   offset=4*int(r['chunk_index']) if r['chunk_index'] is not None else 0
   audit.check(r['frame_indices']==list(range(startframes[cid]+offset,startframes[cid]+offset+count)),'native source indices '+rid)
   p0=series(a[0],None if b is None else b[0],initials[cid][0],masks[(cid,0)])
   p1=series(a[1],None if b is None else b[1],initials[cid][1],masks[(cid,1)])
   pv=[p0,p1];both={k:None if p0[k] is None else (p0[k]+p1[k])/2 for k in KEYS}
   old=series(a[oldviews[cid]],None if b is None else b[oldviews[cid]],initials[cid][oldviews[cid]],oldmasks[cid])
   for version,scope,data,support in [('user','external_0',p0,int(masks[(cid,0)].sum())),('user','external_1',p1,int(masks[(cid,1)].sum())),('user','both_external_equal',both,None),('user','historical_preferred',pv[oldviews[cid]],int(masks[(cid,oldviews[cid])].sum())),('user','user_preferred',pv[preferred[cid]],int(masks[(cid,preferred[cid])].sum())),('historical','historical_preferred',old,int(oldmasks[cid].sum()))]:
    computed[(rid,version,scope)]={'series':data,'means':smean(data),'support':support}
 rows=csvrows('pair_metrics.csv');audit.check(len(rows)==len(computed),'exact complete metric-row count')
 seen=set();independent_rows=[]
 for row in rows:
  key=(row['record_id'],row['mask_version'],row['view_scope']);audit.check(key not in seen,'unique metric row '+str(key));seen.add(key)
  c=computed[key];r=meta[key[0]]
  audit.near(nullable(row['selected_pixels']),c['support'],'native support '+str(key))
  audit.near(nullable(row['image_fraction']),None if c['support'] is None else c['support']/61440,'native coverage '+str(key))
  for k in KEYS:audit.near(nullable(row[k]),c['means'][k],'pair '+k+str(key))
  if key[1:] == ('user','historical_preferred'):
   old=computed[(key[0],'historical','historical_preferred')]['means']
   for k in KEYS:
    if c['means'][k] is not None:
     audit.near(nullable(row[k+'_minus_old_mask']),c['means'][k]-old[k],'mask difference '+k+str(key))
     audit.near(nullable(row[k+'_ratio_to_old_mask']),None if old[k]==0 else c['means'][k]/old[k],'mask ratio '+k+str(key),atol=1e-10)
  independent_rows.append(dict(r,mask_version=key[1],view_scope=key[2],**c['means']))
 audit.check(seen==set(computed),'all metric identities included')
 frames=csvrows('frame_metrics.csv');expected_frames=sum(len(v['series']['drift_a']) for v in computed.values());audit.check(len(frames)==expected_frames,'all future-frame metrics included')
 seen_frames=set()
 for row in frames:
  key=(row['record_id'],row['mask_version'],row['view_scope']);slot=int(row['slot']);identity=(*key,slot)
  audit.check(identity not in seen_frames,'unique per-frame record');seen_frames.add(identity)
  r=meta[key[0]];c=computed[key]['series'];audit.check(1<=slot<=len(c['drift_a']),'future-only per-frame slot')
  audit.check(int(row['nominal_model_frame_index'])==r['frame_indices'][slot],'per-frame nominal model index')
  if r['case_id'].startswith('exploratory_'):audit.check(row['source_frame_index']=='','unvalidated example source index unavailable')
  else:audit.check(int(row['source_frame_index'])==r['frame_indices'][slot],'per-frame recorded source index')
  audit.near(row['nominal_relative_seconds'],(r['frame_indices'][slot]-startframes[r['case_id']])/5,'native nominal model timing')
  for k in KEYS:audit.near(nullable(row[k]),None if c[k] is None else c[k][slot-1],'frame '+k+str(identity))
 # Source variation uses recorded RGB only and never supplies counterfactual hold truth.
 sourcecache={};source_rows=csvrows('source_variation.csv');unavailable=[]
 for row in source_rows:
  cid=row['case_id']
  if row['available']=='False':unavailable.append(cid);audit.check(cid.startswith('exploratory_'),'only unvalidated examples have unavailable source diagnostics');continue
  audit.check(row['available']=='True' and not cid.startswith('exploratory_'),'recorded factual-source availability')
  key=(cid,row['horizon'])
  if key not in sourcecache:
   path=ROOT/row['source_path'];audit.pin(path,row['source_sha256'])
   with np.load(path,allow_pickle=False) as z:ref=z['factual_reference']
   audit.equal(ref[:,0],initials[cid],'reference starts at own initial '+str(key))
   per=[frame_distance(ref[v,1:],initials[cid][v],masks[(cid,v)]) for v in (0,1)]
   sourcecache[key]={('user','external_0'):per[0],('user','external_1'):per[1],('user','both_external_equal'):(per[0]+per[1])/2,('user','historical_preferred'):per[oldviews[cid]],('historical','historical_preferred'):frame_distance(ref[oldviews[cid],1:],initials[cid][oldviews[cid]],oldmasks[cid])}
  values=sourcecache[key][(row['mask_version'],row['view_scope'])]
  audit.near(row['recorded_change_from_initial'],values[int(row['future_slot'])-1],'recorded source variation '+str(key))
 audit.check(len(unavailable)==5 and len(set(unavailable))==5,'five example source futures remain unavailable')
 audit.check(len(sourcecache)==11 and len(source_rows)==325,'ten short recorded references plus one long reference')
 # Rebuild seed-then-case groups from independent metrics.
 groups=collections.defaultdict(list)
 for r in independent_rows:
  if r['record_type'] not in ('short_pair','long_rollout'):continue
  if r['run_id'] in STRICT:audit.check(r['campaign']=='strict_matrix','strict campaign identity')
  names=[r['campaign']]+(['historical_all_15_case_weighted'] if r['run_id'] in HIST else [])
  for group in names:groups[(group,r['method_label'],r['mask_version'],r['view_scope'])].append(r)
 aggregates=csvrows('aggregates.csv');audit.check(len(aggregates)==len(groups),'all aggregate groups')
 for row in aggregates:
  key=tuple(row[k] for k in ['group','method','mask_version','view_scope']);rr=groups[key]
  audit.check(int(row['cases'])==len({r['case_id'] for r in rr}) and int(row['case_seed_units'])==len(rr),'hierarchical group counts '+str(key))
  for k in KEYS:audit.near(row[k],weighted(rr,k),'equal-case aggregate '+k+str(key))
 contrast_rows=csvrows('contrasts.csv')
 for row in contrast_rows:
  key=(row['group'],row['method'],row['mask_version'],row['view_scope']);rr=groups[key]
  refkey=(row['group'],row['reference_method'],row['mask_version'],row['view_scope'])
  if row['group']=='strict_zero_control':refkey=('strict_matrix',*refkey[1:])
  ref=groups[refkey];index={(r['case_id'],r['seed']):r for r in ref};pairs=[(r,index[(r['case_id'],r['seed'])]) for r in rr];metric=row['metric']
  if row['level']=='case_seed':
   pair=next((x,y) for x,y in pairs if x['case_id']==row['case_id'] and x['seed']==int(row['seed']));v,base=pair[0][metric],pair[1][metric]
  else:
   audit.check(row['level']=='case_weighted_mean','known contrast aggregation');v=weighted([x for x,y in pairs],metric);base=weighted([y for x,y in pairs],metric)
   for label,test in [('better',lambda x,y:x<y),('equal',lambda x,y:x==y),('worse',lambda x,y:x>y)]:audit.check(int(row['units_'+label])==sum(test(x[metric],y[metric]) for x,y in pairs),'contrast outcome count '+label)
  for key,expected in [('value',v),('reference',base),('delta',v-base),('percent_change',ratio(v,base))]:audit.near(nullable(row[key]),expected,'contrast '+key,atol=1e-9 if key=='percent_change' else 1e-12)
 for row in csvrows('old_mask_bridge.csv'):
  v=computed[(row['record_id'],'historical','historical_preferred')]['means'][row['metric']]
  audit.near(row['recomputed'],v,'old-score bridge recomputation');audit.near(row['previous'],v,'old-score published recovery',atol=2e-12)
  audit.near(row['absolute_difference'],abs(v-float(row['previous'])),'old-score discrepancy',atol=2e-12)
 for r in summary['repeated_initial_controls']:audit.check(r['drift_mean']==r['pair_gap']==0,'repeated-initial metric floor')
 audit.check(summary['model_calls']==summary['new_generated_outputs']==summary['gpu_jobs']==0 and summary['guidance_masks_changed'] is False,'rescoring-only scientific scope')
 audit.unchanged()
 result={'kind':'independent_saved_output_rescoring_audit','created_utc':datetime.now(timezone.utc).isoformat(),'status':'passed' if not audit.problems else 'failed','checks':audit.checks,'problems':audit.problems,'max_numeric_error':audit.max_numeric_error,'mask_manifest_sha256':MASK_MANIFEST_SHA,'producer_summary_sha256':sha(OUT/'summary.json'),'records':len(records),'metric_rows':len(rows),'frame_rows':len(frames),'source_variation_rows':len(source_rows),'aggregate_rows':len(aggregates),'contrast_rows':len(contrast_rows),'inputs_rehashed_after':True,'input_hashes':audit.inputs,'script_sha256':sha(__file__),'independent_raster_helper_sha256':sha(HERE/'verify_rescoring.py'),'scope':'Raw returned RLE and authorized lineage, all native saved arrays and every numeric row recomputed independently; no producer metric function imported.'}
 path=HERE/'independent_cpu_rescoring_verification.json'
 if path.exists():raise RuntimeError('Preserve previous audit result')
 path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='input_hashes'},indent=2))
 if audit.problems:raise SystemExit(1)
if __name__=='__main__':main()
