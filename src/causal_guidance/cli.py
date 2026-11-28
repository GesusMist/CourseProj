"""Project commands. Blocked gates return nonzero; synthetic tests are separate."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

from .config import ROOT, load_config
from .utils.provenance import atomic_json, digest_json, source_digest


def emit(value):
    print(json.dumps(value, indent=2, sort_keys=True, allow_nan=False))


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def is_locality_campaign(config):
    # Early guidance-smoke configs predate the explicit experiment field.
    return bool(config.get("cohort")) and (config.get("experiment") == "locality_pilot"
        or config.get("stage") in ("smoke", "pilot"))


def validate_saved(config, path):
    if is_locality_campaign(config):
        scripts = str(ROOT / "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        from validate_pilot_artifacts import validate_pilot_artifacts
        return validate_pilot_artifacts(path)
    if config.get("experiment") == "paired_diagnostic":
        from .sampling.paired import validate_paired_artifacts
        return validate_paired_artifacts(path)
    from .backbone.ctrl_world_adapter import validate_native_artifacts
    return validate_native_artifacts(path)


def native_blockers(config):
    blockers = []
    if not config["project_storage"]:
        blockers.append("SCRATCH or PROJECT_STORAGE must be set")
    for stamp in ("setup_completed_job.txt", "assets_completed_job.txt"):
        if not (ROOT / "docs/environment" / stamp).is_file():
            blockers.append("Missing successful " + stamp)
    assets = rows(ROOT / "manifests/assets.jsonl")
    import importlib.util
    spec = importlib.util.spec_from_file_location("project_asset_plan", ROOT / "scripts/fetch_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected = module.asset_plan(Path(config["project_storage"] or "UNSET_PROJECT_STORAGE"))
    identity_keys = ("repo_id", "revision", "filename", "path", "expected_bytes", "publisher_sha256")
    identities = lambda rs: {tuple(r[k] for k in identity_keys) for r in rs}
    if len(assets) != len(expected) or identities(assets) != identities(expected):
        blockers.append("Asset manifest does not match the exact pinned files and active storage")
    for asset in assets:
        p = Path(asset["path"])
        if asset.get("status") != "verified_local" or not p.is_file() or p.stat().st_size != asset["expected_bytes"]:
            blockers.append("Missing or incomplete asset: " + str(p))
    for asset in expected:
        p = Path(asset["path"])
        if asset.get("git_blob_sha1") and p.is_file():
            content = p.read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            if blob != asset["git_blob_sha1"]:
                blockers.append("Pinned metadata content mismatch: " + str(p))
    upstream = ROOT / config.get("upstream_root", "third_party/Ctrl-World")
    try:
        revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(upstream), "status", "--porcelain"], text=True).strip()
        if revision != config.get("upstream_commit") or dirty:
            blockers.append("Upstream revision mismatch or modified checkout")
    except (OSError, subprocess.CalledProcessError):
        blockers.append("Pinned upstream checkout unavailable")
    if config.get("experiment") == "paired_diagnostic":
        parent = Path(config["parent_native_run"])
        if not parent.is_absolute():
            parent = ROOT / parent
        try:
            from .backbone.ctrl_world_adapter import validate_native_artifacts
            validate_native_artifacts(parent)
            gates = json.loads((ROOT / "docs/gates.json").read_text())
            if gates["G0"]["status"] != "passed" or gates["G0"]["run_id"] != parent.name:
                blockers.append("G0 visual-review evidence does not match the cached parent run")
        except (OSError, ValueError, KeyError) as exc:
            blockers.append("Unvalidated native parent/G0: " + str(exc))
    return blockers


def plan(config):
    if config.get("experiment") == "locality_pilot" and config.get("cohort"):
        cohort = json.loads((ROOT / config["cohort"]).read_text())
        wanted = set(config.get("case_ids", []))
        cases = [c for c in cohort["cases"] if not wanted or c["case_id"] in wanted]
        if wanted and {c["case_id"] for c in cases} != wanted:
            raise ValueError("Requested locality cases are missing from the reviewed cohort")
        for key in ("seeds", "methods"):
            if len(set(config[key])) != len(config[key]):
                raise ValueError("Duplicate " + key)
        gate_path = ROOT / "docs/environment/guidance_gate.json"
        gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
        return {"experiment":"locality_pilot", "cases":len(cases),
                "human_assigned_scene_labels":len({c["scene_id"] for c in cases}),
                "physical_site_independence_verified":False,
                "paired_runs":len(cases)*len(config["seeds"])*len(config["methods"]),
                "methods":config["methods"], "seeds":config["seeds"], "split":"dev",
                "mask_coverage":[c["mask_coverage"] for c in cases],
                "action_guidance_enabled":False,
                "maximum_allocation_gpu_hours":config["gpu_walltime_hours"],
                "blockers":[] if gate.get("status")=="passed" else ["Real-model guidance smoke must pass before matrix execution"]}
    if config["experiment"] == "paired_diagnostic":
        return {"experiment": "paired_diagnostic", "cases": 1, "physical_scenes_verified": 0,
                "denoising_calls": 6, "shared_noise_action_pairs": 1, "independent_noise_diagnostics": 1,
                "split": "dev", "guidance": False, "decode_policy": "sequence_safe",
                "maximum_allocation_gpu_hours": config["gpu_walltime_hours"],
                "blockers": native_blockers(config)}
    if config["experiment"] == "native_smoke":
        blockers = native_blockers(config)
        return {"experiment": "native_smoke", "cases": 1, "physical_scenes_verified": 0,
                "seeds": config["seeds"], "repeated_single_branch_chunks": config["repetitions"],
                "paired_runs": 0, "split": "dev", "required_model_bytes": 18905784695,
                "measured_gpu_seconds": None, "maximum_allocation_gpu_hours": config["gpu_walltime_hours"],
                "phase2_gpu_hours_cap": config["phase2_gpu_hours_cap"], "blockers": blockers}
    cases = rows(ROOT / config["manifest"])
    from .data.cases import validate_splits
    validate_splits(cases, rows(ROOT / "manifests/test_cases.jsonl"))
    for key in ("seeds", "methods"):
        if len(set(config[key])) != len(config[key]):
            raise ValueError("Duplicate " + key)
    eligible = [c for c in cases if c.get("eligibility") == "eligible"]
    count = sum(len(c["action_pairs"]) for c in eligible) * len(config["seeds"]) * len(config["methods"])
    return {"experiment": config["experiment"], "eligible_cases": len(eligible),
            "unique_scenes": len({c["scene_id"] for c in eligible}), "methods": config["methods"],
            "seeds": config["seeds"], "paired_runs": count, "branch_videos": 2 * count,
            "split": "dev", "estimated_gpu_hours": None,
            "blockers": ["Scientific pilot gates remain incomplete; see docs/gates.json",
                         "Guidance integration and measured guidance-pair cost are unavailable",
                         "No eligible reviewed scene/mask cohort or validated action measurements"]}


def run(config, resume):
    if config.get("experiment") == "locality_pilot" and config.get("cohort"):
        if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_GPUS"):
            emit({"status":"blocked", "reasons":["Locality pilot requires a Slurm GPU allocation"]})
            return 2
        readiness = plan(config)
        if readiness["blockers"]:
            emit(readiness)
            return 2
        command=[sys.executable,str(ROOT/"scripts/run_pilot.py"),"--config",config["config_path"]]
        if resume:
            command.append("--resume")
        return subprocess.call(command,cwd=ROOT)
    if config["experiment"] not in ("native_smoke", "paired_diagnostic"):
        emit(plan(config))
        return 2
    blockers = native_blockers(config)
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_GPUS"):
        blockers.append("Native inference requires a Slurm GPU allocation")
    if blockers:
        emit({"status": "blocked", "reasons": blockers})
        return 2
    assets = rows(ROOT / "manifests/assets.jsonl")
    config["asset_manifest_hash"] = digest_json(assets)
    if config["experiment"] == "paired_diagnostic":
        parent = Path(config["parent_native_run"])
        parent = parent if parent.is_absolute() else ROOT / parent
        metadata = json.loads((parent / "native_metrics.json").read_text())
        config["parent_input_hashes"] = {a["path"]: a["sha256"] for a in metadata["artifacts"]
                                         if a["path"] == "repeat_00/native_arrays.npz"}
        config["parent_metadata_hash"] = hashlib.sha256((parent / "native_metrics.json").read_bytes()).hexdigest()
    lock_path = ROOT / "docs/environment/requirements.lock.txt"
    config["environment_lock_sha256"] = hashlib.sha256(lock_path.read_bytes()).hexdigest()
    installed = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    if installed.strip() != lock_path.read_text().strip():
        raise ValueError("Installed packages differ from the saved environment lock; revalidate setup")
    config["source_digest"] = source_digest(ROOT)
    run_id = digest_json(config)[:20]
    output = Path(config["results_root"]) / run_id
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "run.json"
    if record_path.exists():
        old = json.loads(record_path.read_text())
        if old["status"] == "completed":
            validate_saved(config, output)
            if resume:
                emit({"status": "skipped_completed", "run_id": run_id, "output": str(output)})
                return 0
            raise ValueError("Completed run exists; use --resume")
        raise ValueError("An earlier incomplete/failed attempt exists. Preserve it and use a versioned retry config after inspecting its job/lock")
    lock = output / ".active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.write(fd, (os.environ["SLURM_JOB_ID"] + "\n").encode())
    os.close(fd)
    record = {"run_id": run_id, "status": "running", "evidence_type": "model_" + config["experiment"],
              "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "config": config, "command": sys.argv, "human_review": "unreviewed"}
    atomic_json(record_path, record)
    def interrupt(signum, frame):
        raise InterruptedError("Signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)
    try:
        storage = Path(config["project_storage"]) / "assets"
        native_config = dict(config, upstream_path=str(ROOT / config["upstream_root"]),
                             svd_model_path=str(storage / "stabilityai--stable-video-diffusion-img2vid"),
                             clip_model_path=str(storage / "openai--clip-vit-base-patch32"),
                             checkpoint_path=str(storage / "yjguo--Ctrl-World/checkpoint-10000.pt"),
                             seed=config["seeds"][0], repeats=config.get("repetitions", 2), steps=config["num_inference_steps"])
        if config["experiment"] == "paired_diagnostic":
            from .sampling.paired import run_paired
            parent = Path(config["parent_native_run"])
            native_config["parent_native_run"] = str(parent if parent.is_absolute() else ROOT / parent)
            metrics = run_paired(native_config, output)
        else:
            from .sampling.native import run_native
            metrics = run_native(native_config, output)
        record.update(status="completed", metrics=metrics)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else "numerical_failure"
        if "out of memory" in str(exc).lower():
            status = "oom"
        record.update(status=status, reason=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        record["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        atomic_json(record_path, record)
        lock.unlink(missing_ok=True)
    emit({"run_id": run_id, "status": record["status"], "output": str(output)})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "preflight"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        if name == "run":
            p.add_argument("--resume", action="store_true")
    p = sub.add_parser("prepare")
    p.add_argument("--manifest", required=True)
    p = sub.add_parser("validate")
    p.add_argument("--suite", choices=["cpu", "gpu"], required=True)
    p.add_argument("--config")
    p = sub.add_parser("evaluate")
    p.add_argument("--runs", required=True)
    p.add_argument("--split", choices=["dev"], required=True)
    p = sub.add_parser("report")
    p.add_argument("--milestone", type=int, choices=[2], required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "plan":
            emit(plan(load_config(args.config)))
        elif args.command == "run":
            return run(load_config(args.config), args.resume)
        elif args.command == "preflight":
            load_config(args.config)
            return subprocess.call(["bash", str(ROOT / "scripts/preflight.sh")])
        elif args.command == "prepare":
            from .data.cases import load_jsonl, validate_cases
            records = load_jsonl(args.manifest)
            validate_cases(records)
            emit({"cases": len(records), "status": "validated" if records else "empty_no_eligible_cases"})
        elif args.command == "validate":
            if args.suite == "cpu":
                return subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests/unit"), "-v"])
            if not os.environ.get("SLURM_JOB_GPUS"):
                emit({"status": "blocked", "reason": "GPU validation requires Slurm GPU allocation"})
                return 2
            import torch
            a = torch.ones(4, device="cuda")
            torch.cuda.synchronize()
            emit({"cuda_allocation": bool(a.sum().item() == 4), "gpu": torch.cuda.get_device_name(0),
                  "model_integration": "not_run_use_native_smoke"})
        elif args.command == "evaluate":
            runs_root = Path(args.runs).resolve()
            paths = [runs_root / "run.json"] if (runs_root / "run.json").is_file() else sorted(runs_root.glob("*/run.json"))
            selected = [(p, json.loads(p.read_text())) for p in paths]
            selected = [(p, r) for p, r in selected if r.get("config", {}).get("split") == args.split]
            records = [r for _, r in selected]
            valid = 0
            failures = []
            pilot_comparisons, guidance_smoke_runs = [], []
            for path, record in selected:
                if record["status"] == "completed":
                    try:
                        validation = validate_saved(record["config"], path.parent)
                        valid += 1
                        config = record["config"]
                        if is_locality_campaign(config):
                            campaign = {"run_id":record["run_id"], "path":str(path.parent), "validation":validation}
                            if config.get("stage") == "smoke":
                                guidance_smoke_runs.append(campaign)
                            else:
                                destination = ROOT / "docs/environment/pilot_analysis" / record["run_id"]
                                campaign.update(analysis_command=[sys.executable, str(ROOT / "scripts/evaluate_pilot.py"),
                                    "--runs", str(path.parent), "--output", str(destination)],
                                    comparison_scope="This campaign only; smoke and other campaigns are excluded")
                                pilot_comparisons.append(campaign)
                    except (ValueError, OSError) as exc:
                        failures.append({"run_id": record["run_id"], "reason": str(exc)})
            emit({"attempted_runs": len(records), "recorded_completed_runs": sum(r["status"] == "completed" for r in records),
                  "validated_completed_runs": valid, "integrity_failures": failures,
                  "paired_method_comparison": "available_per_validated_pilot_campaign" if pilot_comparisons else "unavailable_no_validated_pilot_campaign",
                  "pilot_comparisons":pilot_comparisons, "guidance_smoke_runs":guidance_smoke_runs,
                  "records": records})
        elif args.command == "report":
            return subprocess.call(["bash", str(ROOT / "reports/milestone2/reproduce_report.sh")])
    except (ValueError, OSError) as exc:
        emit({"status": "blocked", "reason": str(exc)})
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
