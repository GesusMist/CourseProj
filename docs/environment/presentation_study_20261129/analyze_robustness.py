#!/usr/bin/env python3
"""Offline region/range/locality audit; native artifacts are read-only."""
from pathlib import Path
import argparse,csv,datetime,hashlib,json
import numpy as np
from scipy.ndimage import binary_erosion
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
METHODS={'M0':('weight_baseline','M0'),'B_anchor':('weight_baseline','B_anchor'),
 'M2_zero':('weight_zero_pair','M2'),'M2_quarter':('weight_quarter','M2'),'M2_full':('weight_baseline','M2')}
DOMAINS=('clamped_float01','unclamped_raw_vae_div2_plus_half')

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def source_digest():
 h=hashlib.sha256()
 for prefix in ('src','scripts'):
  for p in sorted((ROOT/prefix).rglob('*.py')):h.update(p.relative_to(ROOT).as_posix().encode());h.update(p.read_bytes())
 return h.hexdigest()

def regions(mask):
 mask=np.asarray(mask,bool); core1=binary_erosion(mask,structure=np.ones((3,3),bool),iterations=1,border_value=0)
 core3=binary_erosion(mask,structure=np.ones((3,3),bool),iterations=3,border_value=0)
 return {'original':mask,'core_1px':core1,'core_3px':core3,'boundary_3px':mask & ~core3}

def scores(a,b,initial,mask):
 a,b,initial=[np.asarray(v,dtype=np.float64) for v in (a,b,initial)]
 return {'background_drift_mean':float((np.abs(a-initial)[...,mask].mean()+np.abs(b-initial)[...,mask].mean())/2),
         'pair_background_difference':float(np.abs(a-b)[...,mask].mean())}

def save_csv(path,rows):
 with path.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def self_test():
 m=np.zeros((31,31),bool);m[3:28,3:28]=1;r=regions(m)
 assert [int(x.sum()) for x in r.values()]==[625,529,361,264]
 assert not np.any(r['core_3px'] & r['boundary_3px'])
 assert np.array_equal(r['core_3px']|r['boundary_3px'],m)
 a=np.ones((4,3,31,31))*.2;b=np.ones_like(a)*.4;i=np.zeros((3,31,31))
 s=scores(a,b,i,m);assert abs(s['background_drift_mean']-.3)<1e-14 and abs(s['pair_background_difference']-.2)<1e-14
 assert scores(a,a,a[0],m)=={'background_drift_mean':0.,'pair_background_difference':0.}
 edge=np.ones((5,5),bool);assert regions(edge)['core_1px'].sum()==9 and regions(edge)['core_3px'].sum()==0
 return {'status':'passed','checks':['square erosion counts','disjoint complete partition','constant RGB arithmetic','exact zero control','image border and empty core']}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=HERE/'robustness');args=ap.parse_args();out=args.output
 assert not out.exists(),'Refuse overwrite'
 protocol_path=HERE/'robustness_protocol.json';p=json.loads(protocol_path.read_text());audit_path=ROOT/p['audit']
 assert sha(audit_path)==p['audit_sha256'];audit=json.loads(audit_path.read_text());assert audit['status']=='passed'
 before=source_digest();assert before==audit['prespecified_source_sha256']
 inputs={str(protocol_path.relative_to(ROOT)):sha(protocol_path),str(audit_path.relative_to(ROOT)):sha(audit_path)}
 def pin(path,expected=None):
  actual=sha(path);assert expected is None or actual==expected,str(path);inputs[str(path.relative_to(ROOT))]=actual
 def load(role,case,seed,method):
  entry=audit['runs'][role];run=ROOT/'results/milestone2'/Path(entry['run']).name;pin(run/'run.json',entry['run_sha256'])
  pair=run/(case+'_seed'+str(seed)+'_'+method);pin(pair/'pair.json');meta=json.loads((pair/'pair.json').read_text())
  assert meta['split']=='dev' and meta['case_id']==case and meta['seed']==seed and meta['method']==method
  path=pair/'arrays.npz';pin(path,meta['arrays_sha256'])
  with np.load(path,allow_pickle=False) as archive:
   vals={k:archive[k] for k in ('generated_a','generated_b','raw_vae_a','raw_vae_b','initial','mask','factual_reference')}
  for branch in ('a','b'):
   mapped=vals['raw_vae_'+branch]/np.float32(2)+np.float32(.5)
   assert np.array_equal(np.clip(mapped,0,1),vals['generated_'+branch]),'Native display mapping differs'
   vals['unclamped_'+branch]=mapped
  return vals,meta
 rows=[];edits=[];saturation=[];supports=[];original_errors=[];zero_arrays=0
 for case in p['cases']:
  for seed in p['seeds']:
   loaded={name:load(role,case,seed,method) for name,(role,method) in METHODS.items()}
   base,base_meta=loaded['M0'];view=base_meta['selected_view']; masks=regions(base['mask'])
   assert np.array_equal(masks['core_3px']|masks['boundary_3px'],masks['original'])
   assert not np.any(masks['core_3px'] & masks['boundary_3px'])
   for name,mask in masks.items():supports.append({'case_id':case,'seed':seed,'region':name,'pixels':int(mask.sum()),'image_fraction':float(mask.mean()),'eligible':bool(mask.sum()>=p['minimum_region_pixels'])})
   for setting,(values,meta) in loaded.items():
    assert meta['selected_view']==view
    for key in ('initial','mask','factual_reference'):assert np.array_equal(values[key],base[key]),key
    if setting=='M2_zero':
     for key in ('generated_a','generated_b','raw_vae_a','raw_vae_b'):
      assert np.array_equal(values[key],loaded['B_anchor'][0][key]);zero_arrays+=1
    for branch in ('a','b'):
     for camera in range(3):
      raw=values['unclamped_'+branch][camera,1:5]
      saturation.append({'case_id':case,'seed':seed,'setting':setting,'branch':branch,'view':camera,'value_count':raw.size,'below_zero_fraction':float(np.mean(raw<0)),'above_one_fraction':float(np.mean(raw>1))})
    for domain in DOMAINS:
     prefix='generated_' if domain=='clamped_float01' else 'unclamped_'
     a,b=values[prefix+'a'][view,1:5],values[prefix+'b'][view,1:5]
     for region,mask in masks.items():
      n=int(mask.sum());result=scores(a,b,values['initial'][view],mask) if n>=p['minimum_region_pixels'] else {'background_drift_mean':None,'pair_background_difference':None}
      row={'case_id':case,'seed':seed,'setting':setting,'view':view,'domain':domain,'region':region,'pixels':n,'reason':None if n>=p['minimum_region_pixels'] else 'fewer_than_64_pixels',**result};rows.append(row)
      if region=='original' and domain=='clamped_float01':
       role,method=METHODS[setting];old=next(x for x in audit['metric_rows'] if x['campaign_role']==role and x['method']==method and x['case_id']==case and x['seed']==seed)
       for k,v in result.items():original_errors.append(abs(v-old['metrics'][k]))
     if setting!='M0':
      for camera in range(3):
       ea=np.abs(values[prefix+'a'][camera,1:5].astype(np.float64)-base[prefix+'a'][camera,1:5])
       eb=np.abs(values[prefix+'b'][camera,1:5].astype(np.float64)-base[prefix+'b'][camera,1:5])
       whole=float((ea.mean()+eb.mean())/2);inside=outside=share=ratio=None
       if camera==view:
        mask=base['mask'];inside=float((ea[...,mask].mean()+eb[...,mask].mean())/2);outside=float((ea[...,~mask].mean()+eb[...,~mask].mean())/2)
        reconstructed=inside*mask.mean()+outside*(1-mask.mean());assert abs(reconstructed-whole)<1e-14
        share=None if whole==0 else float(inside*mask.mean()/whole);ratio=None if outside==0 else inside/outside
       edits.append({'case_id':case,'seed':seed,'setting':setting,'domain':domain,'view':camera,'selected_guidance_view':camera==view,'whole_frame_abs_edit':whole,'inside_mask_abs_edit_per_pixel':inside,'outside_mask_abs_edit_per_pixel':outside,'inside_share_total_abs_edit':share,'inside_to_outside_per_pixel_ratio':ratio})
 assert len(rows)==240 and len(edits)==144 and len(saturation)==180 and zero_arrays==24
 assert max(original_errors)<1e-14
 keyed={(r['case_id'],r['seed'],r['setting'],r['domain'],r['region']):r for r in rows};contrasts=[]
 for r in rows:
  if not r['setting'].startswith('M2_'):continue
  anchor=keyed[r['case_id'],r['seed'],'B_anchor',r['domain'],r['region']]
  contrasts.append({k:r[k] for k in ('case_id','seed','setting','domain','region','pixels','reason')}|{k:None if r[k] is None else r[k]-anchor[k] for k in ('background_drift_mean','pair_background_difference')})
 aggregate=[]
 for domain in DOMAINS:
  for region in masks:
   for setting in ('M2_zero','M2_quarter','M2_full'):
    rr=[r for r in contrasts if (r['domain'],r['region'],r['setting'])==(domain,region,setting)]
    vals=[r for r in rr if r['reason'] is None]
    item={'domain':domain,'region':region,'setting':setting,'total_units':len(rr),'available_units':len(vals)}
    for metric in ('background_drift_mean','pair_background_difference'):
     data=[r[metric] for r in vals];item[metric+'_delta_mean']=float(np.mean(data)) if data else None;item[metric+'_worse_units']=sum(v>0 for v in data);item[metric+'_better_units']=sum(v<0 for v in data)
    aggregate.append(item)
 selftests=self_test();assert source_digest()==before
 for name,value in inputs.items():assert sha(ROOT/name)==value,'Input mutated'
 out.mkdir(parents=True)
 for name,items in [('region_metrics.csv',rows),('contrasts.csv',contrasts),('edit_locality.csv',edits),('saturation.csv',saturation),('region_support.csv',supports),('aggregate_contrasts.csv',aggregate)]:save_csv(out/name,items)
 result={'status':'passed','date_local':'2026-11-29','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'protocol_sha256':sha(protocol_path),'script_sha256':sha(Path(__file__)),'source_digest':before,'source_unchanged':True,'inputs_unchanged':True,'input_hashes':inputs,'model_calls':0,'gpu_allocations':0,'holdout_consumed':False,'case_seed_units':6,'model_pairs_reanalyzed':30,'region_rows':len(rows),'edit_rows':len(edits),'saturation_rows':len(saturation),'original_score_max_abs_difference':max(original_errors),'zero_recovery_arrays_checked':zero_arrays,'self_test':selftests,'region_support':supports,'aggregate_contrasts':aggregate,'limitations':p['interpretation'],'rows':rows,'edit_rows_data':edits,'saturation_rows_data':saturation}
 (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({k:result[k] for k in ('status','model_calls','gpu_allocations','case_seed_units','model_pairs_reanalyzed','region_rows','original_score_max_abs_difference')},indent=2))
 print(json.dumps(aggregate,indent=2))
if __name__=='__main__':main()
