"""Publish one completed, independently audited two-case long-video allocation.

All artifact/launch/accounting gates pass before publishing any completion record.
An existing shared submission lock serializes manifest/ledger publication. Repeating
the command validates and preserves the existing ledger/accounting bytes. No old
accounting, model output, or one-second score workbook is edited.
"""
from __future__ import annotations
import argparse,datetime,fcntl,hashlib,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'src'))
from collect_evidence import FIELDS,parse_accounting
from causal_guidance.utils.provenance import atomic_json

JOB='3289561'
SOURCE='0b9d47abfb5e555a9c09dfbb6626d1ade4aae4c315250784bd6d05ea3dba88fb'
PREFLIGHT_SHA='7280ca02b9f3d6f4668659493e76380ecdd83ae515e3e22458739a7797c05ee1'
PRIOR_PATH=ROOT/'docs/environment/user_background_20261130/job_accounting.json'
PRIOR_SHA='cbe8f9efee6d158dababbfcd26b067060809a27466873fd132c54ae6d6db142a'
PRIOR_GPU_SECONDS=15618
CASES=['official_18599_start14','official_199_start6']
METHODS=['M0','B_anchor','M2_full','M2_quarter']
COUNTS={'denoiser_forwards':5456,'solver_advances':5000,'decoder_vjps':228,'denoiser_vjps':228,'guidance_per_view_decodes':1368}


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_results(run,audit,run_digest):
    require(run.get('status')=='completed' and bool(run.get('finished_utc')),'Run must be terminal and completed')
    require(run.get('sources_unchanged') is True and run.get('frozen_state_unchanged') is True,'Run integrity checks must pass')
    require(str(run['slurm_job_id'])==JOB and run['holdout_consumed'] is False,'Wrong job or holdout scope')
    require(run['source_digest']==run['launch_source_digest']==SOURCE,'Executed source differs from approved tested snapshot')
    require(run['frozen_state_sha256']==run['frozen_state_after_sha256'],'Frozen model digest changed')
    require(run['evidence_type']=='exploratory_user_mask_two_case_long_rollout','Wrong experiment kind')
    config=run['config'];spec=run['specification']
    require(config['case_ids']==CASES and config['seed']==0 and config['methods']==METHODS and config['chunks']==6,'Wrong study identities')
    require(config['guidance_views']==[0,1] and config['phase2_gpu_hours_cap']==15. and config['gpu_walltime_hours']==1.,'Wrong camera or resource scope')
    require((spec['main_pairs'],spec['control_pairs'],spec['pairs'])==(48,2,50),'Wrong planned counts')
    require(run['counts']==spec['expected_counts']==COUNTS,'Incomplete operation counters')
    require(run['noise_draws']==10 and run['observation_encodings']==0,'Changed cached-input policy')
    identities={(x['case_id'],x['method'],x['chunk_index']) for x in run['chunks']}
    require(len(run['chunks'])==48 and identities=={(c,m,k) for c in CASES for m in METHODS for k in range(6)},'Missing or duplicate main chunks')
    require(set(run['rollouts'])=={c+'/'+m for c in CASES for m in METHODS},'Missing stitched rollout')
    require(audit.get('kind')=='independent_two_case_user_mask_long_rollout_audit','Unexpected independent audit kind')
    require(audit.get('status')=='passed' and not audit.get('problems'),'Independent native audit must pass')
    require(audit['run_sha256']==run_digest,'Audit must pin exact completed run bytes')
    require((audit['main_pairs'],audit['control_pairs'],audit['stitched_pair_outputs'])==(48,2,8),'Audit does not cover all outputs')
    require(audit['actual_counts']==COUNTS and audit['display_videos_decoded']==48 and audit['container_duration_checked'] is True,'Require full counts and all48decoded videos')
    for method in METHODS:
        for bridges in (run['first_chunk_bridges'],audit['first_chunk_bridges']):
            b=bridges[CASES[0]][method]
            require(b['bridge_policy']=='exact' and b['gate_passed'] is True and b['exact_match'] is True,'All18599first chunks must exactly bridge')
    for bridges in (run['first_chunk_bridges'],audit['first_chunk_bridges']):
        b=bridges[CASES[1]]['M0']
        require(b['bridge_policy']=='diagnostic_only' and b['gate_passed'] is True,'199historical backend comparison must remain diagnostic')
    for case in CASES:
        controls=run['controls'][case];require(set(controls)=={'zero_pair_chunk02'},'Missing active zero control')
        c=controls['zero_pair_chunk02']['checks'];a=audit['zero_controls'][case]
        require(c['passed'] is True and c['scheduled_corrections']==6 and all(x>0 for x in c['active_corrections_by_branch']),'Producer control must exercise both branches')
        require(a['scheduled']==6 and a['applied_by_branch']==c['active_corrections_by_branch'] and all(a['distinct_branch_inputs'].values()),'Independent zero control must match activity and branch lineage')
    require(audit['correction_activity']['scheduled']==228,'Wrong total scheduled correction count')


def ledger_entry(run,run_path,digest,audit_relative,audit_digest):
    return dict(run_id=run['run_id'],status='completed',reported_status='completed',scheduler_state='COMPLETED',slurm_job_id=JOB,
        source_record=str(run_path),source_record_sha256=digest,source_digest=SOURCE,split='dev',holdout_consumed=False,
        started_utc=run['started_utc'],finished_utc=run['finished_utc'],frozen_state_unchanged=True,sources_unchanged=True,
        artifact_validation='passed',artifact_verification=audit_relative,artifact_verification_sha256=audit_digest,
        evidence_type=run['evidence_type'],case_ids=CASES,seeds=[0],stage='development_pilot',study_role='user_mask_two_case_autoregressive_video',
        main_pairs=48,technical_control_pairs=2,total_pairs=50,methods=METHODS,unique_case_seed_units=2,chunks_per_rollout=6,
        stitched_pair_outputs=8,camera_videos=48,display_frames_per_video=25,future_frames_per_video=24,
        display_seconds_per_video=5.,first_to_last_nominal_seconds=4.8,guidance_views=[0,1],
        mask_manifest=run['config']['mask_manifest'],mask_manifest_sha256=run['config']['mask_manifest_sha256'],
        exact_first_chunk_bridge_units=1,exact_first_chunk_bridge_methods=METHODS,
        historical_default_backend_diagnostic_units=1,active_zero_control_units=2,
        score_scope='Separate exploratory long videos; existing one-second score workbook unchanged.')


def existing_ledger_entry(entries,entry):
    related=[r for r in entries if r.get('run_id')==entry['run_id'] or str(r.get('slurm_job_id'))==JOB]
    if related:
        require(len(related)==1 and all(related[0].get(k)==v for k,v in entry.items()),'Preserve conflicting or duplicate ledger entry')
    return bool(related)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job',required=True);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--audit',type=Path,required=True)
    args=parser.parse_args(argv);require(args.job==JOB,'Recorder is bounded to the approved job')
    run_path=args.run.resolve()/'run.json';run_bytes=run_path.read_bytes();run=json.loads(run_bytes);digest=hashlib.sha256(run_bytes).hexdigest()
    audit_path=args.audit.resolve();audit_relative=str(audit_path.relative_to(ROOT));audit_bytes=audit_path.read_bytes();audit=json.loads(audit_bytes)
    audit_digest=hashlib.sha256(audit_bytes).hexdigest();validate_results(run,audit,digest)
    require(Path(audit['run_path']).resolve()==run_path.parent,'Audit references a different output directory')
    require(audit['script_sha256']==sha(HERE/'verify_run.py'),'Independent auditor source changed after verification')
    preflight_path=HERE/'submission_preflight.json';preflight_bytes=preflight_path.read_bytes();preflight=json.loads(preflight_bytes)
    require(hashlib.sha256(preflight_bytes).hexdigest()==PREFLIGHT_SHA,'Approved preflight changed')
    require(preflight['source_digest']==SOURCE and preflight['config_sha256']==run['launch_config_sha256'],'Launch pins differ')
    require(preflight['hourly_rate_su']==135. and preflight['cap_gpu_hours']==15. and preflight['requested_gpu_hours']==1.,'Approved accounting scope differs')
    prior_bytes=PRIOR_PATH.read_bytes();prior=json.loads(prior_bytes)
    require(hashlib.sha256(prior_bytes).hexdigest()==PRIOR_SHA and prior['total_gpu_seconds']==PRIOR_GPU_SECONDS and prior['all_recorded_accounting_final'] is True,'Prior accounting baseline changed')
    raw=subprocess.check_output(['sacct','-n','-P','-j',JOB,'--format='+','.join(FIELDS)],text=True,env=dict(os.environ,TZ='UTC'),timeout=30)
    actual=parse_accounting(raw,{JOB})[JOB]
    require(actual['accounting_final'] and actual['scheduler_state']=='COMPLETED' and actual['exit_code']=='0:0','Scheduler must be terminal successful')
    require(actual['job_id']==JOB and actual['allocated_gpus']==1 and type(actual['elapsed_seconds']) is int and actual['elapsed_seconds']>0,'Invalid allocation accounting')
    active=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True,timeout=30)
    require(not any(line.split('|')[0].strip()==JOB for line in active.splitlines()),'Approved job remains active')
    now=datetime.datetime.now(datetime.timezone.utc).isoformat();entry=ledger_entry(run,run_path,digest,audit_relative,audit_digest)
    jobs_dir=ROOT/'manifests/jobs';job_path=jobs_dir/(JOB+'.json');ledger=ROOT/'manifests/experiment_ledger.jsonl';account_path=HERE/'job_accounting.json'
    # Use the existing project submission/accounting lock, without creating a new file.
    with (jobs_dir/'.submission.lock').open('r') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        job_bytes=job_path.read_bytes();job=json.loads(job_bytes)
        require(str(job['job_id'])==JOB and job['config']==preflight['config'] and job['submission_key']==preflight['submission_key'] and job['reserved_gpu_hours']==1.,'Submitted job identity differs')
        ledger_bytes=ledger.read_bytes();entries=[json.loads(line) for line in ledger_bytes.decode().splitlines() if line.strip()];previous=existing_ledger_entry(entries,entry)
        reservations=[json.loads(p.read_text()).get('reserved_gpu_hours',0) for p in jobs_dir.glob('*.json')]
        require(all(isinstance(x,(int,float)) and math.isfinite(x) and x>=0 for x in reservations),'Invalid GPU reservation')
        reserved=sum(reservations);require(0<=reserved<=15.+1e-9,'Cumulative reservation exceeds bounded cap')
        seconds=actual['elapsed_seconds'];rate=135.
        report=dict(observed_utc=now,client_date='2026-11-30',jobs={JOB:actual},long_video_gpu_seconds=seconds,
            further_study_gpu_seconds=seconds,further_study_gpu_minutes=seconds/60,estimated_further_study_su=seconds/3600*rate,
            rate_estimate_su_per_hour=rate,estimated_su_is_not_posted_billing=True,prior_gpu_seconds=PRIOR_GPU_SECONDS,
            prior_accounting_path=str(PRIOR_PATH.relative_to(ROOT)),prior_accounting_sha256=PRIOR_SHA,
            total_gpu_seconds=PRIOR_GPU_SECONDS+seconds,total_allocated_gpu_hours=(PRIOR_GPU_SECONDS+seconds)/3600,
            conservative_reserved_gpu_hours=reserved,phase2_cap_gpu_hours=15.,
            completion_scope='Two development cases, four methods, six generated chunks each;50pairs,8stitchedpairoutputs,48cameraMP4s. Existing one-second scores unchanged.',
            active_project_jobs=[line for line in active.splitlines() if '|cs689-' in line],all_recorded_accounting_final=True,
            completed_run_sha256=digest,independent_audit_sha256=audit_digest,preflight_sha256=PREFLIGHT_SHA,
            sacct_raw=raw,recorder_sha256=sha(__file__))
        if account_path.exists():
            existing=json.loads(account_path.read_text())
            require(existing['jobs']==report['jobs'] and all(existing.get(k)==report[k] for k in
                ('completed_run_sha256','independent_audit_sha256','preflight_sha256','prior_gpu_seconds','prior_accounting_sha256','total_gpu_seconds','phase2_cap_gpu_hours')),'Preserve mismatching prior accounting record')
            require(previous and job.get('status')=='completed_validated' and job.get('run_record_sha256')==digest,'Existing accounting requires matching published completion')
            print(json.dumps({'job':JOB,'run':run['run_id'],'status':'already_recorded_validated','elapsed_seconds':seconds},indent=2));return
        if job.get('status')=='completed_validated':require(job.get('run_record_sha256')==digest,'Preserve conflicting completed job manifest')
        job.update(status='completed_validated',accounting=actual,accounting_observed_utc=now,artifact_validation='passed',artifact_verification=audit_relative,
            artifact_verification_sha256=audit_digest,run_id=run['run_id'],run_record_sha256=digest)
        require(run_path.read_bytes()==run_bytes and audit_path.read_bytes()==audit_bytes and preflight_path.read_bytes()==preflight_bytes and PRIOR_PATH.read_bytes()==prior_bytes,'Evidence changed during completion checks')
        require(job_path.read_bytes()==job_bytes and ledger.read_bytes()==ledger_bytes,'Manifest or ledger changed during validation')
        # All gates and external reads passed; publish only this experiment.
        atomic_json(job_path,job)
        if not previous:
            with ledger.open('a') as stream:
                stream.write(json.dumps(entry,sort_keys=True)+'\n');stream.flush();os.fsync(stream.fileno())
        atomic_json(account_path,report)
    print(json.dumps({'job':JOB,'run':run['run_id'],'status':'completed_validated','elapsed_seconds':seconds,
        'estimated_su':report['estimated_further_study_su'],'total_gpu_seconds':report['total_gpu_seconds']},indent=2))


if __name__=='__main__':main()
