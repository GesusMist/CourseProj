#!/usr/bin/env python3
"""Independent offline verification. Does not import the producer/evaluator.

Uses square-neighborhood intersections instead of scipy erosion and reduces
per-pixel error maps before region averaging. Reads the original native arrays,
checks their hashes against the immutable Nov28 archive manifest, and verifies
references against the pinned cached original observations. No model calls.
"""
from pathlib import Path
import argparse,csv,datetime,hashlib,json,math
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
EXPECTED_SOURCE='9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59'
EXPECTED_AUDIT='3dec8b43619ce16837f1f7202661d84515282d94c505b86446cbe1dd724e2ea5'
CASES=('official_899_start8','official_1799_start23','official_18599_start14')
SETTINGS={'M0':('weight_baseline','M0'),'B_anchor':('weight_baseline','B_anchor'),
          'M2_full':('weight_baseline','M2'),'M2_zero':('weight_zero_pair','M2'),
          'M2_quarter':('weight_quarter','M2')}
D=('clamped_float01','unclamped_raw_vae_div2_plus_half')
M=('background_drift_mean','pair_background_difference')
NAMES=('original','core_1px','core_3px','boundary_3px')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())

def neighborhoods(mask,radius):
 """An original pixel survives iff every point in its square neighborhood exists."""
 h,w=mask.shape;padded=np.pad(mask,radius,constant_values=False)
 support=np.ones((h,w),dtype=bool)
 for dy in range(2*radius+1):
  for dx in range(2*radius+1):support &= padded[dy:dy+h,dx:dx+w]
 return support

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=HERE/'robustness_independent_verification.json');args=ap.parse_args()
 assert not args.output.exists(),'Refuse to replace independent verification'
 proto_path=HERE/'robustness_protocol.json'; result_path=HERE/'robustness/results.json'
 proto=read(proto_path);result=read(result_path);audit_path=ROOT/proto['audit'];audit=read(audit_path)
 assert sha(audit_path)==EXPECTED_AUDIT==proto['audit_sha256']
 assert result['status']==audit['status']=='passed'
 assert result['protocol_sha256']==sha(proto_path)
 assert result['script_sha256']==sha(HERE/'analyze_robustness.py')
 assert proto['cases']==list(CASES) and proto['seeds']==[0,1]
 assert set(proto['settings'])==set(SETTINGS) and tuple(proto['domains'])==D
 assert tuple(proto['regions'])==NAMES and proto['minimum_region_pixels']==64
 assert result['case_seed_units']==6 and result['model_pairs_reanalyzed']==30
 archive_meta=read(ROOT/'artifacts/CS689Zhengzhong_further_study_20261128.json')
 assert archive_meta['archive_sha256']=='e5b13129fb5d086731343f77a72f6e2b0341a6a7b16219d3ac92298e02bedaf0'
 archived={x['path']:x['sha256'] for x in archive_meta['files']}
 pinned={};counts={'numeric_comparisons':0,'exact_array_checks':0,'mask_checks':0,'native_pairs':0,'source_files':0};errors={}
 def pin(p,expected=None,from_archive=False):
  p=Path(p);name=p.relative_to(ROOT).as_posix();s=sha(p)
  if expected is not None:assert s==expected,name
  if from_archive:assert s==archived[name],name
  pinned[name]=s
  return s
 def near(label,left,right,tol=2e-14):
  assert math.isfinite(float(left)) and math.isfinite(float(right)),label
  e=abs(float(left)-float(right));errors[label.split('/')[0]]=max(errors.get(label.split('/')[0],0),e)
  assert e<=tol,(label,left,right,e);counts['numeric_comparisons']+=1
 def equal(label,left,right):
  assert np.array_equal(left,right),label;counts['exact_array_checks']+=1
 def source_digest():
  h=hashlib.sha256()
  for prefix in ('src','scripts'):
   for p in sorted((ROOT/prefix).rglob('*.py')):h.update(p.relative_to(ROOT).as_posix().encode());h.update(p.read_bytes());counts['source_files']+=1
  return h.hexdigest()
 assert source_digest()==EXPECTED_SOURCE==result['source_digest'];counts['source_files']//1
 pin(proto_path);pin(result_path);pin(audit_path);pin(HERE/'analyze_robustness.py')
 rows={(x['case_id'],x['seed'],x['setting'],x['domain'],x['region']):x for x in result['rows']}
 edits={(x['case_id'],x['seed'],x['setting'],x['domain'],x['view']):x for x in result['edit_rows_data']}
 sats={(x['case_id'],x['seed'],x['setting'],x['branch'],x['view']):x for x in result['saturation_rows_data']}
 supports={(x['case_id'],x['seed'],x['region']):x for x in result['region_support']}
 assert len(rows)==len(result['rows'])==240 and len(edits)==len(result['edit_rows_data'])==144
 assert len(sats)==len(result['saturation_rows_data'])==180 and len(supports)==24
 recomputed={};mask_counts=[];masked_out_of_range=0;all_out_of_range=0;zero_arrays=0
 for case in CASES:
  for seed in (0,1):
   source_run=ROOT/'results/milestone2'/Path(audit['runs']['weight_baseline']['run']).name
   cache=source_run/'inputs'/f'{case}_seed{seed}'/'inputs.npz'
   cache_row=next(x for x in audit['runs']['weight_baseline']['inputs'] if (x['case_id'],x['seed'])==(case,seed))
   pin(cache,cache_row['inputs_sha256'],True)
   with np.load(cache,allow_pickle=False) as f:reference={k:f[k] for k in ('initial','factual_reference','mask','reference_original_uint8')}
   mask=reference['mask'];assert mask.dtype==np.bool_ and mask.shape==(192,320)
   raw_reference=np.transpose(reference['reference_original_uint8'],(0,1,4,2,3)).astype(np.float32)/np.float32(255)
   equal('cached raw factual reference',raw_reference,reference['factual_reference'])
   equal('cached initial vs original recorded first frame',raw_reference[:,0],reference['initial'])
   region={'original':mask.copy(),'core_1px':neighborhoods(mask,1),'core_3px':neighborhoods(mask,3)}
   region['boundary_3px']=np.logical_xor(region['original'],region['core_3px'])
   assert not np.any(region['core_1px'] & ~mask) and not np.any(region['core_3px'] & ~region['core_1px'])
   assert np.array_equal(region['core_3px']|region['boundary_3px'],mask) and not np.any(region['core_3px']&region['boundary_3px']);counts['mask_checks']+=4
   for name,region_mask in region.items():
    s=supports[case,seed,name];assert s['pixels']==int(region_mask.sum()) and s['eligible']==bool(region_mask.sum()>=64)
    near('mask coverage/'+name,s['image_fraction'],float(region_mask.sum())/(192*320))
    mask_counts.append({'case_id':case,'seed':seed,'region':name,'pixels':int(region_mask.sum())})
   loaded={}
   for setting,(role,method) in SETTINGS.items():
    info=audit['runs'][role];run=ROOT/'results/milestone2'/Path(info['run']).name
    pin(run/'run.json',info['run_sha256'],True)
    pair=run/f'{case}_seed{seed}_{method}';pin(pair/'pair.json',from_archive=True);meta=read(pair/'pair.json')
    assert (meta['case_id'],meta['seed'],meta['method'],meta['split'])==(case,seed,method,'dev')
    assert meta['future_slots']==[1,2,3,4] and meta['selected_view']==cache_row['selected_view']
    pin(pair/'arrays.npz',meta['arrays_sha256'],True)
    with np.load(pair/'arrays.npz',allow_pickle=False) as f:values={k:f[k] for k in ('initial','factual_reference','mask','generated_a','generated_b','raw_vae_a','raw_vae_b')}
    for k in ('initial','factual_reference','mask'):equal('matched original '+k,values[k],reference[k])
    for branch in ('a','b'):
     raw=values['raw_vae_'+branch];assert raw.dtype==np.float32 and raw.shape==(3,5,3,192,320) and np.isfinite(raw).all()
     mapped=np.add(np.multiply(raw,np.float32(.5),dtype=np.float32),np.float32(.5),dtype=np.float32)
     equal('FP32 raw-to-pixels mapping',np.maximum(np.minimum(mapped,np.float32(1)),np.float32(0)),values['generated_'+branch])
     values['mapped_'+branch]=mapped
     masked_out_of_range+=int(np.count_nonzero((mapped[meta['selected_view'],1:5,...,mask]<0)|(mapped[meta['selected_view'],1:5,...,mask]>1)))
     for camera in range(3):
      r=mapped[camera,1:5];s=sats[case,seed,setting,branch,camera];assert s['value_count']==r.size
      below=int(np.count_nonzero(r<0));above=int(np.count_nonzero(r>1));all_out_of_range+=below+above
      near('saturation/below',s['below_zero_fraction'],below/r.size)
      near('saturation/above',s['above_one_fraction'],above/r.size)
    loaded[setting]=values;counts['native_pairs']+=1
    view=meta['selected_view'];initial=values['initial'][view].astype(np.float64)
    for domain in D:
     pre='generated_' if domain==D[0] else 'mapped_'
     aa=values[pre+'a'][view,1:5].astype(np.float64);bb=values[pre+'b'][view,1:5].astype(np.float64)
     drift_map=(np.abs(aa-initial).sum(axis=(0,1))+np.abs(bb-initial).sum(axis=(0,1)))/24
     disagreement_map=np.abs(aa-bb).sum(axis=(0,1))/12
     for name,rr in region.items():
      row=rows[case,seed,setting,domain,name];n=int(rr.sum());assert row['pixels']==n and row['view']==view
      if n<64:
       assert row['reason']=='fewer_than_64_pixels' and all(row[k] is None for k in M)
       recomputed[case,seed,setting,domain,name]={k:None for k in M};continue
      assert row['reason'] is None
      expected={M[0]:float(drift_map[rr].sum()/n),M[1]:float(disagreement_map[rr].sum()/n)}
      for metric in M:near('region arithmetic/'+metric,row[metric],expected[metric])
      recomputed[case,seed,setting,domain,name]=expected
      if name=='original' and domain==D[0]:
       old=next(x for x in audit['metric_rows'] if (x['campaign_role'],x['case_id'],x['seed'],x['method'])==(role,case,seed,method))
       for metric in M:near('original audited score/'+metric,expected[metric],old['metrics'][metric])
   for k in ('generated_a','generated_b','raw_vae_a','raw_vae_b'):
    equal('zero equals anchor '+k,loaded['M2_zero'][k],loaded['B_anchor'][k]);zero_arrays+=1
   for setting,values in loaded.items():
    if setting=='M0':continue
    for domain in D:
     pre='generated_' if domain==D[0] else 'mapped_'
     a=values[pre+'a'][:,1:5].astype(np.float64);b=values[pre+'b'][:,1:5].astype(np.float64)
     a0=loaded['M0'][pre+'a'][:,1:5].astype(np.float64);b0=loaded['M0'][pre+'b'][:,1:5].astype(np.float64)
     pixel_edit=(np.abs(a-a0).sum(axis=(1,2))+np.abs(b-b0).sum(axis=(1,2)))/24
     for camera in range(3):
      row=edits[case,seed,setting,domain,camera];e=pixel_edit[camera]
      near('whole frame edit',row['whole_frame_abs_edit'],e.sum()/(192*320))
      assert row['selected_guidance_view']==(camera==view)
      if camera!=view:
       assert all(row[k] is None for k in ('inside_mask_abs_edit_per_pixel','outside_mask_abs_edit_per_pixel','inside_share_total_abs_edit','inside_to_outside_per_pixel_ratio'));continue
      inside=float(e[mask].sum()/np.count_nonzero(mask));outside=float(e[~mask].sum()/np.count_nonzero(~mask))
      near('inside edit',row['inside_mask_abs_edit_per_pixel'],inside)
      near('outside edit',row['outside_mask_abs_edit_per_pixel'],outside)
      if e.sum()==0:assert row['inside_share_total_abs_edit'] is None
      else:near('inside total edit share',row['inside_share_total_abs_edit'],float(e[mask].sum()/e.sum()))
      if outside==0:assert row['inside_to_outside_per_pixel_ratio'] is None
      else:near('inside outside edit ratio',row['inside_to_outside_per_pixel_ratio'],inside/outside)
 assert counts['native_pairs']==30 and zero_arrays==24
 independently_aggregated=[]
 for domain in D:
  for region_name in NAMES:
   for setting in ('M2_zero','M2_quarter','M2_full'):
    original=next(r for r in result['aggregate_contrasts'] if (r['domain'],r['region'],r['setting'])==(domain,region_name,setting))
    row={'domain':domain,'region':region_name,'setting':setting}
    for metric in M:
     differences=[]
     for case in CASES:
      for seed in (0,1):
       mine=recomputed[case,seed,setting,domain,region_name][metric]
       anchor=recomputed[case,seed,'B_anchor',domain,region_name][metric]
       if mine is not None:differences.append(mine-anchor)
     assert original['total_units']==6 and original['available_units']==len(differences)
     worse=sum(v>0 for v in differences);better=sum(v<0 for v in differences)
     assert original[metric+'_worse_units']==worse and original[metric+'_better_units']==better
     row[metric+'_worse_units']=worse;row[metric+'_better_units']=better
     mean=math.fsum(differences)/len(differences) if differences else None;row[metric+'_delta_mean']=mean
     if mean is None:assert original[metric+'_delta_mean'] is None
     else:near('aggregate contrast',original[metric+'_delta_mean'],mean)
    independently_aggregated.append(row)
 domains_exact=all(rows[c,s,t,D[0],r][m]==rows[c,s,t,D[1],r][m] for c in CASES for s in (0,1) for t in SETTINGS for r in NAMES for m in M)
 assert domains_exact and masked_out_of_range==0
 # Independently ensure each exported CSV mirrors its JSON evidence.
 for filename,json_rows in [('region_metrics.csv',result['rows']),('edit_locality.csv',result['edit_rows_data']),('saturation.csv',result['saturation_rows_data']),('region_support.csv',result['region_support']),('aggregate_contrasts.csv',result['aggregate_contrasts'])]:
  path=HERE/'robustness'/filename;pin(path)
  with path.open(newline='') as f:csv_rows=list(csv.DictReader(f))
  assert len(csv_rows)==len(json_rows),filename
  for csv_row,json_row in zip(csv_rows,json_rows):
   assert set(csv_row)==set(json_row),filename
   for key,v in json_row.items():assert csv_row[key]==('' if v is None else str(v)),(filename,key)
 before_source_count=counts['source_files'];assert source_digest()==EXPECTED_SOURCE;counts['source_files']=before_source_count
 for name,s in pinned.items():assert sha(ROOT/name)==s,'Input changed during verification: '+name
 report={'status':'passed','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'date_local':'2026-11-29','script_sha256':sha(Path(__file__)),'producer_result_sha256':sha(result_path),'protocol_sha256':sha(proto_path),'source_digest':EXPECTED_SOURCE,'production_source_unchanged':True,'all_read_inputs_unchanged':True,'independent_method':'No producer/evaluation imports; square-neighborhood mask intersections; per-pixel error-map sums; cached original RGB reference validation; native hashes checked against immutable Nov28 archive manifest.','counts':counts,'max_abs_differences':errors,'zero_pair_native_arrays_exact':zero_arrays,'all_240_region_metric_domain_comparisons_exact':domains_exact,'original_mask_out_of_range_values':masked_out_of_range,'all_camera_future_out_of_range_values':all_out_of_range,'region_support':mask_counts,'aggregate_contrasts':independently_aggregated,'pinned_inputs':pinned,'model_calls':0,'gpu_allocations':0,'holdout_consumed':False,'interpretation_limits':['All 30 pairs reuse six development case/seed units; no new independent physical scenes.','Erosion changes evaluation support only, not generation or physical mask validation.','Core-quarter signs vary across units; report per-unit counts and means together.','Raw/clamped identity on these masks follows from no clipping there; not a universal precision guarantee.','Outside-mask edits include background and possibly robot/object regions, not a validated foreground.','Absolute edit mass is area-dependent and is not physical harm, causality, motion suppression, or action accuracy.']}
 args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
 print(json.dumps({k:report[k] for k in ('status','counts','max_abs_differences','zero_pair_native_arrays_exact','original_mask_out_of_range_values','all_camera_future_out_of_range_values')},indent=2))
if __name__=='__main__':main()
