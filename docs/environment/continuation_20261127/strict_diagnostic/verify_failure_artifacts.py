"""Independent integrity audit of a strict-startup attempt interrupted during loading."""
import hashlib,json,pathlib,tarfile
import numpy as np
ROOT=pathlib.Path('/home/shig/CS689Zhengzhong')
RUN=next((ROOT/'results/milestone2').glob('guidance_diagnostic_strict_20261127_*'))
record=json.loads((RUN/'run.json').read_text()); checks=[];problems=[]
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def check(ok,label):
 checks.append(label)
 if not ok:problems.append(label)
check(record['status']=='failed','terminal application status failed')
check(record['completed_stages']==[],'no completed diagnostic stages')
check(record['branches']=={},'no branch diagnostic records')
check(record['optional_probe']=={'status':'not_started'},'optional probe not started')
check(record.get('state_snapshot') is None,'no strict fixed-state snapshot')
check(record.get('fixed_scheduler_restore') is None,'saved original state not restored into the model')
check(record.get('strict_forward_vs_original_fixed_state') is None,'no original-versus-strict forward comparisons')
check(not list(RUN.glob('*.pt')),'zero strict tensor/gradient artifact files')
check(record['inference_updates_applied']==0 and record['holdout_consumed'] is False,'no reported sampler updates or held-out data')
check(all(k not in record for k in ('frozen_state_before_sha256','frozen_state_after_sha256','frozen_state_unchanged')),'frozen-state verification not claimed for failed load')
check('Signal 15' in record['reason'] and 'load_state_dict' in record['traceback'],'signal15 occurred inside state-dictionary loading')
check('load_native_agent' in record['traceback'] and 'UNetSpatioTemporalConditionModel' in record['reason'],'failure is in model construction before diagnostics')
check(record['sources_unchanged'] is True,'runner records unchanged executed source on failure')
summary=json.loads((RUN/'summary.json').read_text());check(all(summary[k]==record[k] for k in summary),'failure summary matches final run')
manifest=json.loads((RUN/'source_manifest.json').read_text());check(manifest==record['source_manifest'],'source manifest matches run')
with tarfile.open(RUN/'source_snapshot.tar.gz') as tar:
 names={m.name for m in tar.getmembers() if m.isfile()};check(names==set(manifest),'source archive inventory matches manifest')
 for name,digest in manifest.items():check(hashlib.sha256(tar.extractfile(name).read()).hexdigest()==digest,'archive checksum '+name)
 batch=tar.extractfile('slurm/guidance_diagnostic.sbatch').read().decode()
 check('#SBATCH --signal=TERM@90' in batch,'archived scheduler script requests early TERM')
 check(hashlib.sha256(tar.extractfile('configs/milestone2/guidance_diagnostic_strict.yaml').read()).hexdigest()==record['launch_config_sha256'],'queued strict config hash')
inputs=json.loads((RUN/'input_manifest.json').read_text());check(inputs==record['specification'],'input manifest consistency')
check(sha(RUN/'observed_inputs.npz')==record['observed_inputs_sha256'],'observed input file checksum')
source_npz=pathlib.Path(inputs['inputs'])/'inputs.npz';check(sha(source_npz)==inputs['inputs_sha256']==record['config']['reference_inputs_sha256'],'original baseline input checksum')
allowed={'initial','condition_latents','history_latents','raw_noise','mask','replay_requested_poses','hold_requested_poses','replay_effective_poses','hold_effective_poses'}
with np.load(RUN/'observed_inputs.npz',allow_pickle=False) as new,np.load(source_npz,allow_pickle=False) as old:
 check(set(new.files)==allowed,'only allowed initial/conditioning arrays retained')
 for key in new.files:check(new[key].dtype==old[key].dtype and np.array_equal(new[key],old[key]),'exact observed input '+key)
fixed=inputs['fixed_state_source'];check(sha(fixed['path'])==fixed['sha256']==record['config']['fixed_state_sha256'],'planned original fixed-state checksum unchanged')
old_record_path=pathlib.Path(fixed['run'])/'run.json';check(sha(old_record_path)==fixed['run_sha256']==record['config']['fixed_state_run_sha256'],'planned original run checksum unchanged')
old_record=json.loads(old_record_path.read_text());check(old_record['status']=='completed' and old_record['state_snapshot']['sha256']==fixed['sha256'],'completed original diagnostic remains valid')
identifier=hashlib.sha256(json.dumps({'config':record['config'],'sources':manifest,'inputs':inputs['inputs_sha256']},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:20]
check(RUN.name==record['config']['output_prefix']+'_'+identifier,'strict run identity checksum')
backend=record['numerical_backend'];check(backend['deterministic_algorithms'] is True and backend['cudnn_deterministic'] is True and backend['cublas_workspace_config']==':4096:8','strict startup flags recorded before interrupted load')
check(record['config']['gpu_walltime_hours']==1/6 and record['config']['soft_budget_seconds']==500,'bounded strict request')
files=[{'path':str(p.relative_to(RUN)),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(RUN.iterdir()) if p.is_file()]
result={'run_id':RUN.name,'audit_status':'passed' if not problems else 'failed','application_status':record['status'],'checks':len(checks),'problems':problems,'evidence_files':files,'source_files_verified':len(manifest),
 'diagnostic_evidence_counts':{'completed_stages':0,'branches':0,'strict_tensor_files':0,'decoder_repeats':0,'denoiser_repeats':0,'original_versus_strict_forward_comparisons':0},
 'elapsed_seconds':record['elapsed_seconds'],'reason':record['reason'],'strict_backend_record':backend,
 'interpretation':'SIGTERM was wrapped by PyTorch as a state-dictionary-loading RuntimeError before model construction returned. The archived script requests TERM90seconds before allocation end; the runtime signal is consistent with that request. The strict numerical mode was configured, but no strict gradients, forward comparisons or repeatability tests executed. No unsupported strict operator was tested, and no successful deterministic behavior is established.',
 'not_established':['Cause of slow model loading','Strict-mode repeatability or numerical stability','Equality or inequality of original-versus-strict forward predictions','Frozen-model hash verification for the interrupted loading attempt','Any final-video efficacy or action adherence change'],
 'unchanged_historical_evidence':'The original completed diagnostic and its pinned fixed-state tensor hashes remain intact. This failed attempt does not overturn its measured gradient variability.'}
out=pathlib.Path('/tmp/cs689_guidance_strict_failure_verification.json');out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='evidence_files'},indent=2,allow_nan=False))
if problems:raise SystemExit(1)
