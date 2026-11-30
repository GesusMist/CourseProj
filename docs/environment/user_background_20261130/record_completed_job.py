"""Record this validated experiment only after all gates and cost reads pass.

Job manifest, ledger and accounting writes occur together at the end, after
all application/audit/source/control/accounting checks and scheduler reads.
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_evidence import FIELDS, parse_accounting
from causal_guidance.utils.provenance import atomic_json

if not __debug__:
    raise RuntimeError("Completion validation requires assertions; do not run this recorder with Python -O")

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--job", required=True)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--audit", type=Path, required=True)
a = p.parse_args()
assert a.job.isdecimal()
run_path = a.run.resolve() / "run.json"
run = json.loads(run_path.read_text())
audit_path = a.audit.resolve()
audit_relative = str(audit_path.relative_to(ROOT))
audit_bytes = audit_path.read_bytes()
audit = json.loads(audit_bytes)
assert audit.get("kind") == "independent_revised_mask_native_generation_audit"
assert audit.get("status") == "passed" and not audit.get("problems"), "Independent audit must pass"
assert (audit.get("pairs"), audit.get("main_pairs"), audit.get("technical_controls")) == (20, 18, 2)
assert Path(audit["run_path"]).resolve() == run_path.parent
assert run["status"] == "completed" and run.get("finished_utc")
assert run["sources_unchanged"] is True and run["frozen_state_unchanged"] is True
assert str(run["slurm_job_id"]) == a.job and run["holdout_consumed"] is False
digest = hashlib.sha256(run_path.read_bytes()).hexdigest()
assert audit["run_sha256"] == digest, "Audit must pin this completed run record"
raw = subprocess.check_output(["sacct", "-n", "-P", "-j", a.job,
    "--format=" + ",".join(FIELDS)], text=True, env=dict(os.environ, TZ="UTC"))
actual = parse_accounting(raw, {a.job})[a.job]
assert actual["accounting_final"] and actual["scheduler_state"] == "COMPLETED" and actual["exit_code"] == "0:0"
assert actual["job_id"] == a.job and type(actual["elapsed_seconds"]) is int and actual["elapsed_seconds"] > 0
assert actual["allocated_gpus"] == 1, "This approved allocation has exactly one GPU"
preflight_path = Path(__file__).parent / "submission_preflight.json"
preflight_bytes = preflight_path.read_bytes()
preflight = json.loads(preflight_bytes)
rate = preflight["hourly_rate_su"]
assert isinstance(rate, (int, float)) and math.isfinite(rate) and rate > 0
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
job_path = ROOT / "manifests/jobs" / (a.job + ".json")
job = json.loads(job_path.read_text())
assert str(job["job_id"]) == a.job and job["config"] == preflight["config"]
assert job["submission_key"] == preflight["submission_key"]
assert run["launch_config_sha256"] == preflight["config_sha256"]
assert run["source_digest"] == run["launch_source_digest"] == preflight["source_digest"]
job.update(status="completed_validated", accounting=actual, accounting_observed_utc=now,
    artifact_validation="passed", artifact_verification=audit_relative,
    run_id=run["run_id"], run_record_sha256=digest)

ledger = ROOT / "manifests/experiment_ledger.jsonl"
entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
previous = [item for item in entries if item.get("run_id") == run["run_id"]]
entry = dict(run_id=run["run_id"], status="completed", reported_status="completed",
    scheduler_state="COMPLETED", slurm_job_id=a.job, source_record=str(run_path),
    source_record_sha256=digest, split="dev", holdout_consumed=False,
    started_utc=run["started_utc"], finished_utc=run["finished_utc"],
    frozen_state_unchanged=True, sources_unchanged=True, artifact_validation="passed",
    artifact_verification=audit_relative,
    evidence_type=run["evidence_type"])
assert len(run["pairs"]) == len(set(run["pairs"])) == 20 and len(run["specification"]["units"]) == 6
assert run["checks"]["m0_bridge"]["passed"] and run["checks"]["active_zero_pair"]["passed"]
assert run["config"]["guidance_views"] == [0, 1]
assert run["source_digest"] == "e59d43c130cbda2e0695bb4b9f4a329279c0911439cd2e194cd9f72481203439"
entry.update(case_ids=run["config"]["case_ids"], seeds=run["config"]["seeds"],
    stage="development_pilot", study_role="user_selected_two_camera_background_guidance",
    main_pairs=18, technical_control_pairs=2, total_pairs=20,
    methods=run["config"]["methods"], unique_case_seed_units=6,
    display_frames_per_video=5, display_seconds_per_video=1,
    camera_videos=120, guidance_views=[0, 1],
    mask_manifest=run["config"]["mask_manifest"],
    mask_manifest_sha256=run["config"]["mask_manifest_sha256"],
    m0_baseline_reused_units=6, native_m0_bridge_units=1)

if previous:
    assert len(previous) == 1 and all(previous[0].get(k) == value for k, value in entry.items()), "Preserve mismatching existing ledger entry"

out = Path(__file__).parent
account_path = out / "job_accounting.json"
report = json.loads(account_path.read_text()) if account_path.exists() else {"jobs": {}}
report["jobs"][a.job] = actual
for item in report["jobs"].values():
    assert item["accounting_final"] is True
    assert type(item["elapsed_seconds"]) is int and item["elapsed_seconds"] >= 0
    assert type(item["allocated_gpus"]) is int and item["allocated_gpus"] >= 0
seconds = sum(item["elapsed_seconds"] * item["allocated_gpus"] for item in report["jobs"].values())
reserved = sum(json.loads(path.read_text()).get("reserved_gpu_hours", 0) for path in (ROOT / "manifests/jobs").glob("*.json"))
assert math.isfinite(reserved) and 0 <= reserved <= 14 + 1e-9
active = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i|%j"], text=True)
report.update(observed_utc=now, client_date="2026-11-30", further_study_gpu_seconds=seconds,
    further_study_gpu_minutes=seconds / 60, estimated_further_study_su=seconds / 3600 * rate,
    rate_estimate_su_per_hour=rate, estimated_su_is_not_posted_billing=True,
    prior_gpu_seconds=14625, total_gpu_seconds=14625 + seconds,
    total_allocated_gpu_hours=(14625 + seconds) / 3600,
    conservative_reserved_gpu_hours=reserved, phase2_cap_gpu_hours=14,
    completion_scope="user-selected-background two-camera study; all15 historical rescoring separately audited",
    active_project_jobs=[line for line in active.splitlines() if "|cs689-" in line],
    all_recorded_accounting_final=all(item["accounting_final"] for item in report["jobs"].values()))
assert hashlib.sha256(run_path.read_bytes()).hexdigest() == digest
assert audit_path.read_bytes() == audit_bytes and preflight_path.read_bytes() == preflight_bytes

# Every gate and external read has passed. Only now publish completion records.
atomic_json(job_path, job)
if not previous:
    with ledger.open("a") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")
atomic_json(account_path, report)
print(json.dumps({"job": a.job, "run": run["run_id"], "status": "completed_validated",
    "elapsed_seconds": actual["elapsed_seconds"], "cumulative_further_study_seconds": seconds,
    "estimated_further_study_su": report["estimated_further_study_su"]}, indent=2))
