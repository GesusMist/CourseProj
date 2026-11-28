"""Read-only terminal provenance audit after source/input snapshots exist; startup checkpoints are not measurements."""
import argparse,hashlib,json,pathlib,tarfile
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);a=p.parse_args()
r=a.run.resolve();record=json.loads((r/'run.json').read_text());checks=[];errors=[]
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def check(ok,name):
 checks.append(name)
 if not ok:errors.append(name)
check(record['status'] in {'completed','failed','interrupted','budget_exhausted'},'terminal application status')
check(record['run_id']==r.name,'run folder identity')
manifest=json.loads((r/'source_manifest.json').read_text());check(manifest==record['source_manifest'],'source manifests match')
with tarfile.open(r/'source_snapshot.tar.gz') as tar:
 check({x.name for x in tar.getmembers() if x.isfile()}==set(manifest),'archived source inventory')
 for name,digest in manifest.items():check(hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest,'archived source '+name)
inputs=json.loads((r/'input_manifest.json').read_text());check(inputs==record['specification'],'input manifests match')
check(sha(r/'observed_inputs.npz')==record['observed_inputs_sha256'],'saved initial input checksum')
check(sha(pathlib.Path(inputs['inputs'])/'inputs.npz')==inputs['inputs_sha256']==record['config']['reference_inputs_sha256'],'original input checksum')
fixed=inputs['fixed_state_source'];check(sha(fixed['path'])==fixed['sha256']==record['config']['fixed_state_sha256'],'pinned original fixed-state checksum')
check(sha(pathlib.Path(fixed['run'])/'run.json')==fixed['run_sha256']==record['config']['fixed_state_run_sha256'],'pinned original diagnostic checksum')
retry=inputs['retry_source'];oldpath=pathlib.Path(retry['run'])/'run.json';old=json.loads(oldpath.read_text())
check(sha(oldpath)==retry['run_sha256']==record['config']['retry_of_run_sha256'],'interrupted original attempt checksum')
check(old['status']=='failed' and old['completed_stages']==[] and old['branches']=={} and not list(oldpath.parent.glob('*.pt')),'original failure has no measured gradients')
science=('active_phase','split','case_id','seed','reference_campaign','reference_inputs_sha256','step','repeats','numerical_mode','cublas_workspace_config','fixed_state_run','fixed_state_sha256','fixed_state_run_sha256','deterministic_probe')
check(all(record['config'][k]==old['config'][k] for k in science),'scientific settings unchanged from original strict attempt')
identifier=hashlib.sha256(json.dumps({'config':record['config'],'sources':manifest,'inputs':inputs['inputs_sha256']},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:20]
check(r.name==record['config']['output_prefix']+'_'+identifier,'derived execution identity')
summary=json.loads((r/'summary.json').read_text());check(all(record[k]==v for k,v in summary.items()),'summary matches terminal execution')
counts={'decoder_vjp_repeats':sum(len(v.get('decoder_repeats',[])) for v in record['branches'].values()),'denoiser_vjp_repeats':sum(len(v.get('denoiser_repeats',[])) for v in record['branches'].values()),'objective_gradient_decompositions':sum(len(v.get('objective_gradients',{})) for v in record['branches'].values())}
check(counts==record['measurement_counts'],'measurement counts reflect saved derivative records')
artifacts={}
def collect(obj):
 if isinstance(obj,dict):
  if {'path','sha256','tensors'}<=set(obj):artifacts[obj['path']]=obj
  for v in obj.values():collect(v)
 elif isinstance(obj,list):
  for v in obj:collect(v)
collect(record)
for name,item in artifacts.items():check(sha(r/name)==item['sha256'],'registered tensor artifact checksum '+name)
actual={x.name for x in r.glob('*.pt')};check(set(artifacts)<=actual,'all registered artifact files exist')
check(record['holdout_consumed'] is False and record['inference_updates_applied']==0,'no reported holdout or sampling updates')
check(record['sources_unchanged'] is True,'runtime source stability recorded')
if 'frozen_state_unchanged' in record:
 check(record['frozen_state_unchanged'] and record['frozen_state_before_sha256']==record['frozen_state_after_sha256'],'completed frozen-model hash comparison')
result={'run_id':r.name,'audit_status':'passed' if not errors else 'failed','application_status':record['status'],'checks':len(checks),'problems':errors,'record_sha256':sha(r/'run.json'),'source_files_verified':len(manifest),'measurement_counts':counts,'saved_tensor_files':len(actual),'registered_tensor_files':len(artifacts),'unregistered_tensor_files':sorted(actual-set(artifacts)),'completed_stages':record['completed_stages'],'startup_timing':record['startup_timing'],'elapsed_seconds':record['elapsed_seconds'],'numerical_backend':record.get('numerical_backend'),'frozen_state_unchanged':record.get('frozen_state_unchanged'),'reason':record.get('reason'),'failure_category':record.get('failure_category'),'signal':record.get('received_signal'),'last_recorded_stage':record.get('current_stage'),'note':'Provenance and saved-file checksum audit only. Derivative arithmetic and repeatability require the separate full numerical auditor. Failed or partial measurements do not establish successful strict reproducibility.'}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if errors:raise SystemExit(1)
