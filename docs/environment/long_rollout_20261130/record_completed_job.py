"""Record independently validated genuine long-rollout output and final allocation cost."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from collect_evidence import FIELDS, parse_accounting
from causal_guidance.utils.provenance import atomic_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--job", required=True)
p.add_argument("--run", type=Path, required=True)
p.add_argument("--audit", type=Path, required=True)
a = p.parse_args()
assert a.job.isdecimal()
run_path = a.run.resolve() / "run.json"
run = json.loads(run_path.read_text())
audit = json.loads(a.audit.read_text())
assert audit.get("status") == "passed", "Independent audit must pass"
assert run["status"] == "completed" and run["sources_unchanged"] and run["frozen_state_unchanged"]
assert str(run["slurm_job_id"]) == a.job and run["holdout_consumed"] is False
digest = hashlib.sha256(run_path.read_bytes()).hexdigest()
if "run_sha256" in audit:
    assert audit["run_sha256"] == digest
elif "runs" in audit:
    assert any(item.get("run_sha256") == digest for item in audit["runs"].values())
else:
    raise ValueError("Audit must pin the completed run record")
raw = subprocess.check_output(["sacct", "-n", "-P", "-j", a.job,
    "--format=" + ",".join(FIELDS)], text=True, env=dict(os.environ, TZ="UTC"))
actual = parse_accounting(raw, {a.job})[a.job]
assert actual["accounting_final"] and actual["scheduler_state"] == "COMPLETED" and actual["exit_code"] == "0:0"
rate = json.loads((Path(__file__).parent / "submission_preflight.json").read_text())["hourly_rate_su"]
assert rate > 0
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
job_path = ROOT / "manifests/jobs" / (a.job + ".json")
job = json.loads(job_path.read_text())
job.update(status="completed_validated", accounting=actual, accounting_observed_utc=now,
    artifact_validation="passed", artifact_verification=str(a.audit.relative_to(ROOT)),
    run_id=run["run_id"], run_record_sha256=digest)
atomic_json(job_path, job)

ledger = ROOT / "manifests/experiment_ledger.jsonl"
entries = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
previous = [item for item in entries if item.get("run_id") == run["run_id"]]
entry = dict(run_id=run["run_id"], status="completed", reported_status="completed",
    scheduler_state="COMPLETED", slurm_job_id=a.job, source_record=str(run_path),
    source_record_sha256=digest, split="dev", holdout_consumed=False,
    started_utc=run["started_utc"], finished_utc=run["finished_utc"],
    frozen_state_unchanged=True, sources_unchanged=True, artifact_validation="passed",
    artifact_verification=str(a.audit.relative_to(ROOT)),
    evidence_type=run["evidence_type"], study_role=run["config"].get("control_role", "controlled_gradient_modes"))
entry.update(case_id=run["config"]["case_id"], seed=run["config"]["seed"],
    stage="autoregressive_development_pilot", study_role="exploratory_longer_replay_hold",
    main_pair_chunks=len(run["chunks"]), zero_pair_control_pairs=len(run["controls"]),
    paired_long_rollouts=len(run["rollouts"]), methods=run["config"]["methods"],
    unique_case_seed_units=1, display_frames_per_video=25, camera_videos=18)
if previous:
    assert len(previous) == 1 and previous[0]["source_record_sha256"] == digest
else:
    with ledger.open("a") as stream:
        stream.write(json.dumps(entry, sort_keys=True) + "\n")

out = Path(__file__).parent
account_path = out / "job_accounting.json"
report = json.loads(account_path.read_text()) if account_path.exists() else {"jobs": {}}
report["jobs"][a.job] = actual
seconds = sum(item["elapsed_seconds"] * item["allocated_gpus"] for item in report["jobs"].values())
reserved = sum(json.loads(path.read_text()).get("reserved_gpu_hours", 0) for path in (ROOT / "manifests/jobs").glob("*.json"))
active = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i|%j"], text=True)
report.update(observed_utc=now, client_date="2026-11-30", further_study_gpu_seconds=seconds,
    further_study_gpu_minutes=seconds / 60, estimated_further_study_su=seconds / 3600 * rate,
    rate_estimate_su_per_hour=rate, estimated_su_is_not_posted_billing=True,
    prior_gpu_seconds=13747, total_gpu_seconds=13747 + seconds,
    total_allocated_gpu_hours=(13747 + seconds) / 3600,
    conservative_reserved_gpu_hours=reserved, phase2_cap_gpu_hours=14,
    active_project_jobs=[line for line in active.splitlines() if "|cs689-" in line],
    all_recorded_accounting_final=all(item["accounting_final"] for item in report["jobs"].values()))
atomic_json(account_path, report)
print(json.dumps({"job": a.job, "run": run["run_id"], "status": "completed_validated",
    "elapsed_seconds": actual["elapsed_seconds"], "cumulative_further_study_seconds": seconds,
    "estimated_further_study_su": report["estimated_further_study_su"]}, indent=2))
