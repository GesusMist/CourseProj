from pathlib import Path
import hashlib,json,datetime
import numpy as np
root=Path('/home/shig/CS689Zhengzhong');stage=Path('/tmp/cs689_weight_patch_review_20261128');manifest_path=stage/'configs/milestone2/strict_weight_cache_20261128.json';m=json.loads(manifest_path.read_text());checks=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(ok,name):
 if not ok:raise AssertionError(name)
 checks.append(name)
def ah(a):return hashlib.sha256(str(a.shape).encode()+str(a.dtype).encode()+a.tobytes()).hexdigest()
check(sha(manifest_path)=='6767e68238de56d70889ad09864f4f1e561169dbe43187f5a86eda09b14e7655','staged manifest exact pin')
ref=root/'results/milestone2'/m['reference_campaign'];check(sha(ref/'run.json')==m['reference_run_sha256'],'baseline run pin');r=json.loads((ref/'run.json').read_text());check(r['status']=='completed' and r['frozen_state_unchanged'],'baseline completed frozen')
cohort_path=root/'annotations/validated_review/cohort.json';check(sha(cohort_path)==m['cohort_sha256']==r['cohort_sha256'],'cohort pin');cohort=json.loads(cohort_path.read_text());check(cohort['split']=='dev' and m['split']=='dev' and m['heldout_consumed'] is False,'dev-only cohort and manifest');cohort={c['case_id']:c for c in cohort['cases']}
expected=[(case,seed) for case in ['official_899_start8','official_1799_start23','official_18599_start14'] for seed in (0,1)]
check([(x['case_id'],x['seed']) for x in m['cases']]==expected,'exact six ordered identities')
rows=[]
for item in m['cases']:
 case=cohort[item['case_id']];folder=ref/'inputs'/(item['case_id']+'_seed'+str(item['seed']));check(sha(folder/'inputs.npz')==item['inputs_sha256'] and sha(folder/'provenance.json')==item['provenance_sha256'],'cache/provenance pins '+folder.name)
 provenance=json.loads((folder/'provenance.json').read_text());check(provenance['case']==case and item['selected_view']==case['selected_view'] and item['selected_view'] in (0,1),'cohort/external camera '+folder.name)
 check(sha(root/case['mask_path'])==case['mask_sha256'],'frozen mask pin '+folder.name)
 with np.load(folder/'inputs.npz',allow_pickle=False) as f:arrays={k:f[k] for k in f.files}
 check(all(np.isfinite(x).all() for x in arrays.values()),'finite original arrays '+folder.name)
 check(np.array_equal(arrays['mask'],np.load(root/case['mask_path'],allow_pickle=False)>0),'initial mask exactly cached '+folder.name)
 check(np.array_equal(arrays['initial'],arrays['factual_reference'][:,0]),'initial equals reference current slot '+folder.name)
 check(np.array_equal(arrays['factual_reference'],arrays['reference_original_uint8'].transpose(0,1,4,2,3).astype(np.float32)/255),'factual eval reference exact RGB conversion '+folder.name)
 check(np.array_equal(arrays['frame_indices'],np.arange(case['start_idx'],case['start_idx']+5)),'frame alignment '+folder.name)
 check(np.array_equal(arrays['history_latents'],np.repeat(arrays['condition_latents'][:,None],6,axis=1)),'history repeats initial conditioning '+folder.name)
 for key in ('condition_latents','history_latents','raw_noise'):
  x=arrays[key];check(x.dtype==np.float32 and np.all((x.view(np.uint32)&0xffff)==0),'lossless BF16 representability '+folder.name+'/'+key)
 check(np.array_equal(arrays['hold_requested_poses'][6:],np.repeat(arrays['replay_requested_poses'][6:7],5,axis=0)),'hold requested absolute pose '+folder.name)
 check(float(np.max(np.abs(arrays['replay_effective_poses'][6:]-arrays['hold_effective_poses'][6:])))>1e-6,'effective actions noncollapsed '+folder.name)
 matched={'condition_sha256':ah(arrays['condition_latents']),'history_sha256':ah(arrays['history_latents']),'noise_sha256':ah(arrays['raw_noise']),'mask_sha256':case['mask_sha256'],'actions_sha256':hashlib.sha256(json.dumps({'replay':arrays['replay_effective_poses'].tolist(),'hold':arrays['hold_effective_poses'].tolist()},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()}
 check(matched==item['matched_inputs']==provenance['matched_inputs'],'five independently recomputed input hashes '+folder.name)
 rows.append({'case_id':item['case_id'],'seed':item['seed'],'selected_view':item['selected_view'],'inputs_sha256':item['inputs_sha256'],'factual_future_pixels_present_for_evaluation':True,'guidance_argument_excludes_factual_reference':True})
report={'status':'passed','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checks':len(checks),'manifest_sha256':sha(manifest_path),'patch_sha256':sha('/tmp/cs689_strict_weight_study_20261128.patch'),'script_sha256':sha(__file__),'units':rows,'scope':'Independent file/array/provenance checks on saved six input caches. Source review confirms execute_pair passes only condition/history/noise, initial images, mask and requested actions to sample_guided_pair; factual future pixels are only retained for evaluation. No model work or patch application.'}
Path('/tmp/independent_weight_cache_check_20261128.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
