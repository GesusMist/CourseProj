"""Record the single audited final bridge and its terminal scheduler accounting."""
from pathlib import Path
import datetime,fcntl,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from collect_evidence import FIELDS,parse_accounting
from causal_guidance.utils.provenance import atomic_json
JOB='3299968'
RUN='final_mask_bridge_20261206_98451ec7410cb095fd68'
SOURCE='2e2d19b38351085af0016afdc62400c95bc877c857a0d36b31fbd9b91f658715'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
runpath=ROOT/'results/milestone2'/RUN/'run.json'
run=json.loads(runpath.read_text())
auditpath=HERE/'bridge_independent_verification.json';audit=json.loads(auditpath.read_text())
assert run['status']=='completed' and run['sources_unchanged'] and run['frozen_state_unchanged']
assert run['source_digest']==run['launch_source_digest']==SOURCE and run['slurm_job_id']==JOB
assert run['holdout_consumed'] is False and len(run['pairs'])==14
assert audit['status']=='passed' and audit['all_inputs_unchanged']
assert audit['run_json_sha256']==sha(runpath) and audit['source_digest']==SOURCE
assert audit['run_id']==RUN and audit['config_sha256']==run['launch_config_sha256']
assert audit['script_sha256']==sha(HERE/'verify_bridge.py') and audit['analysis_helper_sha256']==sha(HERE/'analyze_evidence.py')
assert audit['new_scientific_pairs']==12 and audit['technical_pairs_excluded']==2 and audit['native_videos_checked']==84
preflightpath=ROOT/'docs/environment/final_mask_bridge_20261206/submission_preflight.json'
preflight=json.loads(preflightpath.read_text())
assert preflight['source_digest']==SOURCE and preflight['config_sha256']==run['launch_config_sha256']
assert preflight['cap_gpu_hours']==15.5 and preflight['requested_gpu_hours']==.5 and preflight['hourly_rate_su']==135
priorpath=ROOT/'docs/environment/user_mask_long_video_20261130/job_accounting.json'
prior=json.loads(priorpath.read_text())
assert prior['total_gpu_seconds']==17958 and prior['all_recorded_accounting_final']
raw=subprocess.check_output(['sacct','-n','-P','-j',JOB,'--format='+','.join(FIELDS)],env=dict(os.environ,TZ='UTC'),universal_newlines=True,timeout=30)
actual=parse_accounting(raw,{JOB})[JOB]
assert actual['accounting_final'] and actual['scheduler_state']=='COMPLETED' and actual['exit_code']=='0:0'
assert actual['allocated_gpus']==1 and actual['elapsed_seconds']>0
active=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],universal_newlines=True,timeout=30)
assert not any('|cs689-' in x for x in active.splitlines())
now=datetime.datetime.now(datetime.timezone.utc).isoformat()
entry=dict(run_id=RUN,status='completed',reported_status='completed',scheduler_state='COMPLETED',slurm_job_id=JOB,
 source_record=str(runpath.resolve()),source_record_sha256=sha(runpath),source_digest=SOURCE,split='dev',holdout_consumed=False,
 started_utc=run['started_utc'],finished_utc=run['finished_utc'],frozen_state_unchanged=True,sources_unchanged=True,
 artifact_validation='passed',artifact_verification=str(auditpath.relative_to(ROOT)),artifact_verification_sha256=sha(auditpath),
 evidence_type='same_camera_user_mask_bridge',case_ids=run['config']['case_ids'],seeds=[0,1],methods=['B_anchor','M2_full'],
 main_pairs=12,technical_control_pairs=2,total_pairs=14,unique_case_seed_units=6,camera_videos=84,
 guidance_views_by_case=run['config']['guidance_views_by_case'],evaluation_views=[0,1],stage='development_pilot',
 mask_manifest=run['config']['mask_manifest'],mask_manifest_sha256=run['config']['mask_manifest_sha256'])
jobs=ROOT/'manifests/jobs';jobpath=jobs/(JOB+'.json');ledger=ROOT/'manifests/experiment_ledger.jsonl'
with (jobs/'.submission.lock').open('r') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 job=json.loads(jobpath.read_text())
 assert job['submission_key']==preflight['submission_key'] and job['reserved_gpu_hours']==.5
 entries=[json.loads(x) for x in ledger.read_text().splitlines() if x.strip()]
 existing=[r for r in entries if r.get('run_id')==RUN or str(r.get('slurm_job_id'))==JOB]
 assert not existing or existing==[entry]
 reservations=sum(float(json.loads(p.read_text()).get('reserved_gpu_hours',0)) for p in jobs.glob('*.json'))
 assert abs(reservations-15.5)<1e-8
 total=prior['total_gpu_seconds']+actual['elapsed_seconds']
 accounting=dict(client_date='2026-12-06',observed_utc=now,job_id=JOB,job=actual,sacct_raw=raw,
  prior_accounting_path=str(priorpath.relative_to(ROOT)),prior_accounting_sha256=sha(priorpath),prior_gpu_seconds=17958,
  new_gpu_seconds=actual['elapsed_seconds'],total_gpu_seconds=total,total_gpu_hours=total/3600,
  reserved_gpu_hours=round(reservations,3),rate_estimate_su_per_hour=135,
  new_estimated_su=actual['elapsed_seconds']/3600*135,estimated_su_is_not_posted_billing=True,
  all_recorded_accounting_final=True,active_project_jobs=[],preflight_sha256=sha(preflightpath),
  completed_run_sha256=sha(runpath),independent_audit_sha256=sha(auditpath))
 if (HERE/'final_accounting.json').exists():
  old=json.loads((HERE/'final_accounting.json').read_text())
  assert all(old[k]==accounting[k] for k in accounting if k!='observed_utc')
 else:atomic_json(HERE/'final_accounting.json',accounting)
 if not existing:
  with ledger.open('a') as f:f.write(json.dumps(entry,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
 if job.get('status')=='completed':assert job['accounting']==actual
 if job.get('status')!='completed':
  job.update(status='completed',accounting=actual,accounting_observed_utc=now,artifact_validation='passed',artifact_verification=str(auditpath.relative_to(ROOT)))
  atomic_json(jobpath,job)
print(json.dumps({'status':'completed','job':JOB,'total_gpu_seconds':total,'new_gpu_seconds':actual['elapsed_seconds'],'total_gpu_hours':total/3600,'reserved_gpu_hours':round(reservations,3)},indent=2))
