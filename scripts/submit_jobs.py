#!/usr/bin/env python3
"""Submit one ready native job, with project lock, outstanding-job and budget caps."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.cli import native_blockers
from causal_guidance.config import load_config
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="Submit after all checks; default is test-only")
    parser.add_argument("--config", default="configs/milestone2/native_smoke.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    if config["experiment"] not in ("native_smoke", "paired_diagnostic"):
        raise SystemExit("Only validated reproduction/paired diagnostics can be submitted")
    blockers = native_blockers(config)
    if blockers:
        raise SystemExit("Blocked: " + "; ".join(blockers))
    import yaml
    local = yaml.safe_load((ROOT / "configs/local.yaml").read_text())
    account = str(local["account"])
    if not account.isdecimal():
        raise SystemExit("Missing discovered local allocation")
    jobs_dir = ROOT / "manifests/jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs/slurm").mkdir(parents=True, exist_ok=True)
    with (jobs_dir / ".submission.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = [json.loads(p.read_text()) for p in jobs_dir.glob("*.json")]
        active = subprocess.check_output(["squeue", "-h", "-u", os.environ["USER"], "-o", "%i|%j"], text=True).splitlines()
        project_active = [x for x in active if "|cs689-" in x]
        if len(project_active) >= 2 or any("|cs689-native" in x or "|cs689-paired" in x for x in project_active):
            raise SystemExit("Project outstanding/concurrent GPU cap reached")
        reserved = sum(r.get("reserved_gpu_hours", 0) for r in records)
        if reserved + config["gpu_walltime_hours"] > config["phase2_gpu_hours_cap"]:
            raise SystemExit("Conservative cumulative GPU-hour reservation cap reached")
        key = digest_json({"config": config, "source": source_digest(ROOT)})
        matching = [r for r in records if r.get("submission_key") == key]
        if matching:
            raise SystemExit("This exact source/config has a prior submission; inspect its outcome before an explicit retry")
        env = dict(os.environ, REPO_ROOT=str(ROOT), RUN_CONFIG=args.config)
        paired = config["experiment"] == "paired_diagnostic"
        name = "cs689-paired" if paired else "cs689-native"
        seconds = int(config["gpu_walltime_hours"] * 3600)
        walltime = "{:02d}:{:02d}:{:02d}".format(seconds // 3600, (seconds % 3600) // 60, seconds % 60)
        command = ["sbatch", "--account=" + account, "--export=ALL", "--job-name=" + name,
                   "--time=" + walltime, "--mem=" + config.get("host_memory", "64G"), "slurm/native_smoke.sbatch"]
        subprocess.run(command[:1] + ["--test-only"] + command[1:], cwd=ROOT, env=env, check=True)
        if not args.submit:
            return
        job_id = subprocess.check_output(command[:1] + ["--parsable"] + command[1:], cwd=ROOT, env=env, text=True).strip().split(";")[0]
        atomic_json(jobs_dir / (job_id + ".json"), {"job_id": job_id, "name": name, "submission_key": key,
                    "reserved_gpu_hours": config["gpu_walltime_hours"], "status": "submitted_not_completed"})
        print(job_id)


if __name__ == "__main__":
    main()
