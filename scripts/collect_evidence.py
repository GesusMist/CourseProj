#!/usr/bin/env python3
"""Collect project-only Slurm accounting and individual run evidence atomically.

Scheduler completion is recorded separately from verified application output.
Failed setup jobs and failed/interrupted experiment attempts are never dropped.
"""
from __future__ import annotations

import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from causal_guidance.utils.provenance import atomic_json

FIELDS = ["JobIDRaw", "JobName", "State", "ExitCode", "ElapsedRaw", "AllocTRES", "AllocCPUS", "Start", "End"]
TERMINAL_STATES = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def gpu_count(allocated_tres):
    """Prefer aggregate gres/gpu; typed entries otherwise sum without double counting."""
    if not allocated_tres:
        return 0  # no allocated resources, e.g. a pending allocation
    counts = {}
    for item in allocated_tres.split(","):
        if "=" not in item: continue
        key, value = item.split("=", 1)
        if key == "gres/gpu" or key.startswith("gres/gpu:"):
            if not value.isdecimal():
                raise ValueError("Unrecognized GPU allocation count: " + item)
            counts[key] = int(value)
    if "gres/gpu" in counts:
        return counts["gres/gpu"]
    return sum(counts.values())


def parse_accounting(text, requested_ids):
    records = {}
    for line in text.splitlines():
        if not line.strip(): continue
        values = line.split("|")
        if len(values) != len(FIELDS):
            raise ValueError("Unexpected sacct field count")
        row = dict(zip(FIELDS, values))
        job_id = row["JobIDRaw"]
        if job_id not in requested_ids:
            continue  # never sum .batch/.extern steps or unrelated allocations
        state = row["State"].split()[0].rstrip("+")
        elapsed = int(row["ElapsedRaw"]) if row["ElapsedRaw"].isdecimal() else None
        allocated_gpus = gpu_count(row["AllocTRES"])
        final = state in TERMINAL_STATES
        records[job_id] = {
            "job_id": job_id, "job_name": row["JobName"], "scheduler_state": state,
            "scheduler_state_raw": row["State"], "exit_code": row["ExitCode"],
            "elapsed_seconds": elapsed, "allocated_tres": row["AllocTRES"],
            "allocated_gpus": allocated_gpus,
            "allocated_cpus": int(row["AllocCPUS"]) if row["AllocCPUS"].isdecimal() else None,
            "allocated_gpu_hours": allocated_gpus * elapsed / 3600 if elapsed is not None else None,
            "accounting_final": final,
            "gpu_hours_interpretation": "final_allocated_elapsed" if final else "observed_so_far_not_final",
            "started": row["Start"], "ended": row["End"], "sacct_display_timezone": "UTC",
            "application_success": None,
            "application_success_reason": "Scheduler state alone does not verify experiment artifacts",
        }
    return records


def collect_jobs(jobs_dir, accounting_path):
    jobs_dir.mkdir(parents=True, exist_ok=True)
    error = None
    with (jobs_dir / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        paths = sorted(jobs_dir.glob("*.json"))
        submissions = [(path, json.loads(path.read_text())) for path in paths]
        ids = {str(record["job_id"]) for _, record in submissions}
        if any(not re.fullmatch(r"[0-9]+(?:_[0-9]+)?", value) for value in ids):
            raise ValueError("Unexpected project job identifier")
        records = {}
        command = ["sacct", "-n", "-P", "-j", ",".join(sorted(ids)), "--format=" + ",".join(FIELDS)]
        if ids:
            try:
                completed = subprocess.run(command, env=dict(os.environ, TZ="UTC"),
                    text=True, capture_output=True, check=True, timeout=45)
                records = parse_accounting(completed.stdout, ids)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                error = str(exc)
        observed = utc_now()
        combined = []
        for path, record in submissions:
            record.setdefault("submission_status", record.get("status"))
            actual = records.get(str(record["job_id"]))
            if actual is not None:
                record["status"] = "completed_scheduler_only" if actual["scheduler_state"] == "COMPLETED" else actual["scheduler_state"].lower()
                record["accounting"] = actual
                record["accounting_observed_utc"] = observed
                record.pop("accounting_lookup_error", None)
                atomic_json(path, record)
            else:
                # Preserve any previous known failure/state when sacct is unavailable.
                record["accounting_lookup_error"] = error or "Requested job absent from sacct response"
                record["accounting_lookup_utc"] = observed
                atomic_json(path, record)
            combined.append(record)
        actuals = [r["accounting"] for r in combined if r.get("accounting")]
        unknown = [r["job_id"] for r in combined if not r.get("accounting") or r.get("accounting_lookup_error")]
        report = {
            "observed_utc": observed, "source": "project submission IDs only; sacct allocation rows",
            "command": command if ids else None,
            "jobs": combined, "lookup_error": error, "unknown_or_stale_job_ids": unknown,
            "total_allocated_gpu_hours_observed": sum(x["allocated_gpu_hours"] for x in actuals if x["allocated_gpu_hours"] is not None),
            "total_is_final": not unknown and all(x["accounting_final"] for x in actuals),
            "budget_note": "Includes allocated elapsed time; excludes duplicate batch/extern steps. Running jobs are provisional. Reservations are preserved separately.",
        }
        atomic_json(accounting_path, report)
    return report


def collect_runs(runs_root, jobs, ledger_path):
    by_job = {str(j["job_id"]): j.get("accounting", {}) for j in jobs}
    ledger = []
    for path in sorted(runs_root.rglob("run.json")) if runs_root.exists() else []:
        try:
            raw = path.read_bytes()
            record = json.loads(raw)
            status = record.get("status", "unknown")
            job = by_job.get(str(record.get("slurm_job_id")), {})
            entry = {"run_id": record.get("run_id", path.parent.name), "status": status,
                "reported_status": status, "source_record": str(path.resolve()),
                "source_record_sha256": hashlib.sha256(raw).hexdigest(),
                "evidence_type": record.get("evidence_type"), "slurm_job_id": record.get("slurm_job_id"),
                "scheduler_state": job.get("scheduler_state"),
                "started_utc": record.get("started_utc"), "finished_utc": record.get("finished_utc"),
                "reason": record.get("reason"), "artifact_validation": "not_completed",
                "human_review": record.get("human_review", "unreviewed")}
            cfg = record.get("config", {})
            is_pilot = record.get("evidence_type") in ("model_locality_pilot", "model_guidance_smoke") or (
                str(record.get("run_id", path.parent.name)).startswith("pilot_") and bool(cfg.get("cohort")))
            entry.update(case_id=cfg.get("case_id"), split=cfg.get("split"), method=cfg.get("method"),
                seeds=cfg.get("seeds"), source_digest=record.get("source_digest",cfg.get("source_digest")),
                asset_manifest_hash=cfg.get("asset_manifest_hash"))
            if is_pilot:
                entry.update(evidence_type="model_guidance_smoke" if cfg.get("stage")=="smoke" else "model_locality_pilot", methods=cfg.get("methods"),
                    stage=cfg.get("stage"), case_ids=cfg.get("case_ids"), guidance_enabled=True)
            if status == "completed":
                if is_pilot:
                    try:
                        from validate_pilot_artifacts import validate_pilot_artifacts
                        metrics=validate_pilot_artifacts(path.parent)
                        entry.update(artifact_validation="passed",pilot_validation=metrics,
                            completed_pairs=metrics["pairs"],equivalence_controls=metrics["equivalence_controls"],
                            applied_branch_corrections=metrics["applied_branch_corrections"])
                    except Exception as exc:
                        entry.update(status="artifact_validation_failed",artifact_validation="failed",
                            reason=type(exc).__name__+": "+str(exc))
                elif record.get("evidence_type") in ("model_native_smoke", "model_paired_diagnostic"):
                    try:
                        if cfg.get("experiment") == "paired_diagnostic":
                            from causal_guidance.sampling.paired import validate_paired_artifacts
                            metrics = validate_paired_artifacts(path.parent)
                        else:
                            from causal_guidance.backbone.ctrl_world_adapter import validate_native_artifacts
                            metrics = validate_native_artifacts(path.parent)
                        entry["artifact_validation"] = "passed"
                        if cfg.get("experiment") == "paired_diagnostic":
                            entry["paired_equivalence"] = "passed"
                            entry["guidance_enabled"] = False
                        else:
                            entry["gate_g0"] = metrics.get("gate_g0", "awaiting_visual_review")
                    except Exception as exc:
                        entry.update(status="artifact_validation_failed", artifact_validation="failed",
                            reason=type(exc).__name__ + ": " + str(exc))
                else:
                    entry.update(status="completed_unverified", artifact_validation="unsupported_experiment_type")
            elif status == "running" and job.get("scheduler_state") in TERMINAL_STATES:
                entry.update(status="incomplete_after_job_termination",
                    reason="Run record remains running after scheduler termination; no verified completion")
            ledger.append(entry)
        except (OSError, ValueError, TypeError) as exc:
            ledger.append({"run_id": path.parent.name, "status": "unreadable_record",
                "source_record": str(path.resolve()), "reason": type(exc).__name__ + ": " + str(exc)})
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    temp = ledger_path.with_name(ledger_path.name + ".tmp-" + str(os.getpid()))
    temp.write_text("".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in ledger))
    os.replace(temp, ledger_path)
    return ledger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path)
    args = parser.parse_args(argv)
    if args.runs is not None:
        runs = args.runs.resolve()
    else:
        storage = os.environ.get("PROJECT_STORAGE")
        if not storage and os.environ.get("SCRATCH"):
            storage = str(Path(os.environ["SCRATCH"]) / "cs689_causal_guidance")
        if not storage:
            parser.error("Set PROJECT_STORAGE/SCRATCH or pass --runs; no storage location is guessed")
        runs = Path(storage) / "results"
    report = collect_jobs(ROOT / "manifests/jobs", ROOT / "docs/environment/job_accounting.json")
    ledger = collect_runs(runs, report["jobs"], ROOT / "manifests/experiment_ledger.jsonl")
    print(json.dumps({"jobs": len(report["jobs"]), "attempted_runs": len(ledger),
        "verified_completed_runs": sum(r["status"] == "completed" and r["artifact_validation"] == "passed" for r in ledger),
        "allocated_gpu_hours_observed": report["total_allocated_gpu_hours_observed"],
        "accounting_final": report["total_is_final"], "lookup_error": report["lookup_error"]}))
    return 2 if report["lookup_error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
