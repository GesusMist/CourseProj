#!/usr/bin/env python3
"""Validate and optionally submit one bounded locality-pilot allocation.

Real submissions are journaled before contacting Slurm. An unresolved attempt
blocks future submissions; a failed/empty client response never proves that no
job was accepted. Reconcile against scheduler evidence before marking an attempt
resolved. Accepted resolutions require a matching jobs/<numeric-id>.json record.
An explicit not_accepted resolution requires reconciliation_evidence and retains
its reservation conservatively. Attempts never expire or retry automatically.
"""
import argparse
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import uuid
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from causal_guidance.utils.provenance import atomic_json,digest_json,source_digest


def parse_job_id(output):
    """Accept only sbatch --parsable's allocation ID and optional cluster."""
    if not isinstance(output, str):
        return None
    match = re.fullmatch(r'([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?', output.strip())
    return match.group(1) if match else None


def durable_json(path, value):
    atomic_json(path, value)
    with Path(path).open('rb') as stream:
        os.fsync(stream.fileno())
    descriptor = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def attempt_reservations(folder, jobs):
    """Fail closed for unresolved attempts; avoid double-counting accepted jobs."""
    extra = 0.0
    by_id = {str(job.get('job_id')): job for job in jobs}
    for path in sorted(folder.glob('*.json')):
        attempt = json.loads(path.read_text())
        hours = float(attempt['reserved_gpu_hours'])
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError('Invalid submission-attempt reservation: ' + str(path))
        if attempt.get('status') != 'resolved':
            raise ValueError('Unresolved Slurm submission attempt; reconcile scheduler acceptance before retrying: ' + str(path))
        resolution = attempt.get('resolution')
        if resolution == 'accepted':
            jid = attempt.get('job_id')
            job = by_id.get(jid)
            if parse_job_id(jid) != jid or job is None or any(
                    job.get(key) != attempt.get(key)
                    for key in ('submission_key', 'config', 'reserved_gpu_hours')):
                raise ValueError('Accepted attempt lacks a matching numeric job manifest: ' + str(path))
        elif resolution == 'not_accepted' and isinstance(attempt.get('reconciliation_evidence'), str) and attempt['reconciliation_evidence'].strip():
            # Explicit external reconciliation can unblock a versioned retry,
            # but it does not silently return the reserved hours to the budget.
            extra += hours
        else:
            raise ValueError('Submission attempt lacks an evidenced resolution: ' + str(path))
    return extra


def submit_once(cmd, env, folder, attempts, record):
    """Make one RPC only; ambiguous outcomes remain durable and block retries."""
    attempt_id = uuid.uuid4().hex
    path = attempts / (attempt_id + '.json')
    attempt = dict(record, attempt_id=attempt_id, status='submission_in_progress',
                   resolution=None, job_id=None,
                   started_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                   command=cmd)
    durable_json(path, attempt)
    try:
        result = subprocess.run(cmd, cwd=ROOT, env=env, text=True,
                                capture_output=True, timeout=60, check=False)
        attempt.update(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr)
        jid = parse_job_id(result.stdout)
        if jid is not None:
            attempt['candidate_job_id'] = jid
        if result.returncode != 0 or jid is None:
            raise RuntimeError('sbatch did not return a successful, valid numeric job ID')
        job_path = folder / (jid + '.json')
        if job_path.exists():
            raise RuntimeError('sbatch returned a job ID with an existing manifest')
        durable_json(job_path, dict(record, job_id=jid, attempt_id=attempt_id,
                                   status='submitted_not_completed'))
    except Exception as error:
        attempt.update(status='ambiguous', error_type=type(error).__name__, error=str(error))
        for key in ('stdout', 'stderr'):
            value = getattr(error, key, None)
            if value is not None:
                attempt[key] = value.decode(errors='replace') if isinstance(value, bytes) else str(value)
        attempt['updated_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        durable_json(path, attempt)
        raise RuntimeError('Slurm submission outcome is ambiguous; reservation retained. '
                           'Reconcile scheduler acceptance before resubmission: ' + str(path)) from error
    attempt.update(status='resolved', resolution='accepted', job_id=jid,
                   updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    durable_json(path, attempt)
    return jid


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--submit',action='store_true')
    a=p.parse_args(argv);cfg=yaml.safe_load((ROOT/a.config).read_text())
    if cfg.get('active_phase')!=2 or cfg.get('split')!='dev':raise ValueError('Phase2 development only')
    hours=float(cfg['gpu_walltime_hours'])
    if not 0<hours<=2:raise ValueError('Pilot allocations limited to two hours each')
    subprocess.run([sys.executable,'scripts/run_pilot.py','--config',a.config,'--plan'],cwd=ROOT,check=True)
    if cfg['stage']!='smoke':
        gate=json.loads((ROOT/'docs/environment/guidance_gate.json').read_text())
        if gate['status']!='passed':raise ValueError('Real-model guidance smoke gate has not passed')
    local=yaml.safe_load((ROOT/'configs/local.yaml').read_text())
    account=str(local['account'])
    if not account.isdecimal():raise ValueError('Valid discovered allocation required')
    folder=ROOT/'manifests/jobs';folder.mkdir(parents=True,exist_ok=True)
    attempts=ROOT/'manifests/submission_attempts';attempts.mkdir(parents=True,exist_ok=True)
    with (folder/'.submission.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        records=[json.loads(x.read_text()) for x in folder.glob('*.json')]
        extra_reserved=attempt_reservations(attempts, records)
        active=subprocess.check_output(['squeue','-h','-u',os.environ['USER'],'-o','%i|%j'],text=True).splitlines()
        if any('|cs689-' in line for line in active):raise ValueError('Another project allocation is active')
        reserved=sum(float(x.get('reserved_gpu_hours',0)) for x in records)+extra_reserved
        if reserved+hours>float(cfg['phase2_gpu_hours_cap']):raise ValueError('Conservative cumulative reservation exceeds phase2 cap')
        key=digest_json(dict(config=cfg,source=source_digest(ROOT)))
        if any(x.get('submission_key')==key for x in records):raise ValueError('Exact source/config previously submitted; inspect before explicit versioned retry')
        env=dict(os.environ,REPO_ROOT=str(ROOT),RUN_CONFIG=a.config)
        seconds=int(hours*3600);wall=f'{seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}'
        cmd=['sbatch','--account='+account,'--time='+wall,'--export=ALL',
             '--mem='+str(cfg.get('host_memory','48G')),'--gres=gpu:'+cfg.get('gpu_type','a100')+':1',
             'slurm/locality_pilot.sbatch']
        subprocess.run(cmd[:1]+['--test-only']+cmd[1:],cwd=ROOT,env=env,check=True)
        if a.submit:
            jid=submit_once(cmd[:1]+['--parsable']+cmd[1:],env,folder,attempts,
                            dict(name='cs689-guidance',submission_key=key,config=a.config,reserved_gpu_hours=hours))
            print(jid)

if __name__=='__main__':main()
