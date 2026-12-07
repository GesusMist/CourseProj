#!/usr/bin/env python3
"""Plan/submit a bounded precision or strict-rollout development study.

Uses the explicitly configured project account, submission journal and cumulative
reservation cap. No retry is inferred from an empty or timed-out sbatch response.
"""
import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from submit_pilot import attempt_reservations, submit_once
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest


def account_balance(output, account):
    rows = [[cell.strip() for cell in line.split("|")[1:-1]]
            for line in output.splitlines() if line.startswith("|")]
    matches = [row for row in rows if row and row[0] == account]
    if len(matches) != 1 or len(matches[0]) < 6:
        raise ValueError("Configured project account not uniquely found in myproject")
    balance = float(matches[0][5].replace(",", ""))
    if not math.isfinite(balance) or balance <= 0:
        raise ValueError("Configured account has no finite positive balance")
    return balance


def su_hourly_rate(output):
    # maxconfig displays (CPU + (GPU * count)) * hours * nodes = total.
    matches = re.findall(r"\(\s*\d+\s*\+\s*\(\s*\d+\s*\*\s*1\s*\)\s*\)"
                         r"\s*\*\s*1\s*\*\s*1\s*=\s*([0-9.]+)", output)
    if len(matches) != 1:
        raise ValueError("Cannot verify maxconfig's one-hour service-unit estimate")
    rate = float(matches[0])
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Invalid service-unit rate")
    return rate


def preflight_destination(config):
    relative = Path(config.get("submission_preflight_path",
                               "docs/environment/diagnostic_submission_preflight_20261127.json"))
    base = (ROOT / "docs/environment").resolve()
    if (relative.is_absolute() or ".." in relative.parts or
            relative.parts[:2] != ("docs", "environment") or relative.suffix != ".json"):
        raise ValueError("Submission preflight must be a JSON path under docs/environment")
    destination = (ROOT / relative).resolve()
    if not destination.is_relative_to(base):
        raise ValueError("Submission preflight path escapes docs/environment")
    return destination


POLICIES = {
    "final_mask_bridge_20261206": ("scripts/run_final_mask_bridge.py", "slurm/final_mask_bridge.sbatch", "cs689-final-mask-bridge"),
    "user_mask_long_video_20261130": ("scripts/run_user_mask_long_video.py", "slurm/user_mask_long_video.sbatch", "cs689-user-long-video"),
    "user_background_20261130": ("scripts/run_user_background_study.py", "slurm/user_background.sbatch", "cs689-user-background"),
    "long_rollout_20261130": ("scripts/run_long_rollout.py", "slurm/long_rollout.sbatch", "cs689-long-rollout"),
    "gradient_modes_20261129": ("scripts/diagnose_gradient_modes.py", "slurm/gradient_modes.sbatch", "cs689-grad-mode"),
    "precision_additivity_20261128": ("scripts/diagnose_precision.py", "slurm/precision_diagnostic.sbatch", "cs689-precision"),
    "strict_rollout_20261128": ("scripts/run_strict_pilot.py", "slurm/strict_pilot.sbatch", "cs689-strict-pilot"),
    "strict_weight_study_20261128": ("scripts/run_strict_pilot.py", "slurm/strict_pilot.sbatch", "cs689-strict-weight"),
}


def execution_policy(config):
    if config.get("budget_policy") not in POLICIES or config.get("numerical_mode") != "strict_deterministic":
        raise ValueError("Unknown or non-strict further-study policy")
    if config["budget_policy"] == "final_mask_bridge_20261206":
        max_hours, max_cap = .5, 15.5
    elif config["budget_policy"] == "user_mask_long_video_20261130":
        max_hours, max_cap = 1.0, 15.0
    else:
        max_hours, max_cap = .5, 14.0
    hours = float(config["gpu_walltime_hours"])
    if not math.isfinite(hours) or hours <= 0 or hours > max_hours:
        raise ValueError("Study exceeds bounded allocation policy")
    seconds = round(hours * 3600)
    if seconds <= 0 or abs(hours * 3600 - seconds) > 1e-6:
        raise ValueError("Study walltime must be a positive whole number of seconds")
    cap = float(config["phase2_gpu_hours_cap"])
    if not math.isfinite(cap) or not 0 < cap <= max_cap:
        raise ValueError("Study exceeds the authorized bounded reservation cap")
    if config.get("host_memory") != "24G" or config.get("gpu_type") != "a100":
        raise ValueError("Re-estimate resources before changing the 24G/A100 study")
    if not config.get("submission_preflight_path"):
        raise ValueError("Each new study requires its own submission preflight path")
    return (*POLICIES[config["budget_policy"]], seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args(argv)
    config = yaml.safe_load((ROOT / args.config).read_text())
    local = yaml.safe_load((ROOT / "configs/local.yaml").read_text())
    preflight_path = preflight_destination(config)
    if config.get("active_phase") != 2 or config.get("split") != "dev":
        raise ValueError("Study is restricted to Phase 2 development inputs")
    runner, slurm, job_name, seconds = execution_policy(config)
    hours = seconds / 3600
    local_cap = float(local["phase2_gpu_hours_cap"])
    if not math.isfinite(local_cap) or local_cap <= 0:
        raise ValueError("Invalid local project cap")
    cap = min(float(config["phase2_gpu_hours_cap"]), local_cap)
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("Invalid project cap")
    account = str(local["account"])
    if not re.fullmatch(r"[0-9]+", account):
        raise ValueError("Configured project allocation is invalid")
    subprocess.run([sys.executable, runner, "--config", args.config,
                    "--plan"], cwd=ROOT, check=True)
    gate = json.loads((ROOT / "docs/environment/guidance_gate.json").read_text())
    if gate.get("status") != "passed":
        raise ValueError("Real-model guidance gate must pass before this diagnostic")
    jobs = ROOT / "manifests/jobs"
    attempts = ROOT / "manifests/submission_attempts"
    jobs.mkdir(parents=True, exist_ok=True)
    attempts.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs/slurm").mkdir(parents=True, exist_ok=True)
    with (jobs / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = [json.loads(path.read_text()) for path in jobs.glob("*.json")]
        reservations = [float(item.get("reserved_gpu_hours", 0)) for item in records]
        if any(not math.isfinite(value) or value < 0 for value in reservations):
            raise ValueError("Invalid historical GPU reservation")
        reserved = sum(reservations)
        reserved += attempt_reservations(attempts, records)
        if reserved + hours > cap:
            raise ValueError("Study exceeds existing cumulative reservation cap")
        active = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"],
                                          "-o", "%i|%j"], text=True)
        if any("|cs689-" in line for line in active.splitlines()):
            raise ValueError("Another project job is active")
        balance = account_balance(subprocess.check_output(["myproject", "-l"], text=True), account)
        rate_output = subprocess.check_output(["maxconfig", "-p", "gpu", "-g", "a100",
                                              "-G", "1", "-t", "1", "-c", "4", "-m", "24",
                                              "-h", "1"], text=True)
        rate = su_hourly_rate(rate_output)
        if rate * hours > balance:
            raise ValueError("Study exceeds the configured account's live SU balance")
        source_hash = source_digest(ROOT)
        config_hash = hashlib.sha256((ROOT / args.config).read_bytes()).hexdigest()
        slurm_hash = hashlib.sha256((ROOT / slurm).read_bytes()).hexdigest()
        key = digest_json(dict(config=config, source=source_hash, slurm=slurm_hash))
        if any(item.get("submission_key") == key for item in records):
            raise ValueError("Exact study already submitted; inspect before versioned retry")
        wall = f"{seconds // 3600:02}:{seconds % 3600 // 60:02}:{seconds % 60:02}"
        command = ["sbatch", "--account=" + account, "--time=" + wall, "--export=ALL",
                   "--mem=24G", "--cpus-per-task=4", "--gres=gpu:a100:1",
                   slurm]
        environment = dict(os.environ, REPO_ROOT=str(ROOT), RUN_CONFIG=args.config,
                           DIAGNOSTIC_EXPECTED_SOURCE_DIGEST=source_hash,
                           DIAGNOSTIC_EXPECTED_CONFIG_SHA256=config_hash)
        subprocess.run(command[:1] + ["--test-only"] + command[1:], cwd=ROOT,
                       env=environment, check=True)
        preflight = dict(config=args.config, runner=runner, slurm=slurm, account=account, reserved_gpu_hours_before=reserved,
                         requested_gpu_hours=hours, cap_gpu_hours=cap,
                         live_account_balance_su=balance, hourly_rate_su=rate,
                         maximum_requested_su=rate * hours, submission_key=key,
                         source_digest=source_hash, config_sha256=config_hash,
                         slurm_sha256=slurm_hash, holdout_consumed=False)
        atomic_json(preflight_path, preflight)
        print(json.dumps(preflight, indent=2), flush=True)
        if args.submit:
            job_id = submit_once(command[:1] + ["--parsable"] + command[1:], environment,
                                 jobs, attempts, dict(name=job_name,
                                 submission_key=key, config=args.config, reserved_gpu_hours=hours))
            print(json.dumps(dict(job_id=job_id, status="submitted_not_completed")), flush=True)


if __name__ == "__main__":
    main()
