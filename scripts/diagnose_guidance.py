#!/usr/bin/env python3
"""Bounded fixed-state decoder/denoiser VJP audit on one saved development input.

This never changes model weights, historical runs, or final held-out inputs.
Core and optional-probe results are checkpointed independently. Completion of this
diagnostic is not evidence of better generated videos or action correctness.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import socket
import sys
import tarfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def verify_launch_snapshot(config_path):
    expected_source = os.environ.get("DIAGNOSTIC_EXPECTED_SOURCE_DIGEST")
    expected_config = os.environ.get("DIAGNOSTIC_EXPECTED_CONFIG_SHA256")
    if not expected_source or not expected_config:
        raise RuntimeError("Submission must pin DIAGNOSTIC_EXPECTED_SOURCE_DIGEST and DIAGNOSTIC_EXPECTED_CONFIG_SHA256")
    if source_digest(ROOT) != expected_source or sha(config_path) != expected_config:
        raise RuntimeError("Queued diagnostic source/config changed; refusing model work")


def configure_launch_environment(config):
    """Set cuBLAS workspace before importing torch or initializing CUDA."""
    mode = config.get("numerical_mode", "historical_defaults")
    if mode not in ("historical_defaults", "strict_deterministic"):
        raise ValueError("Unknown diagnostic numerical mode")
    if mode == "strict_deterministic":
        if config.get("cublas_workspace_config") != ":4096:8":
            raise ValueError("Strict diagnostic requires the declared :4096:8 workspace")
        existing = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        if existing and existing != ":4096:8":
            raise ValueError("Existing cuBLAS workspace conflicts with strict configuration")
        loaded = sys.modules.get("torch")
        if loaded is not None and loaded.cuda.is_initialized():
            raise RuntimeError("Strict workspace must be configured before CUDA initialization")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    return mode


STRICT_RETRY_POLICY = "strict_retry_20261128"
STRICT_FAILED_RUN = "guidance_diagnostic_strict_20261127_0ef3464485cbfdd23c1c"


def validate_retry(config):
    """Authorize only the versioned retry of the recorded interrupted startup."""
    policy = config.get("budget_policy")
    if policy is None:
        if config.get("retry_of") or config.get("retry_of_run_sha256"):
            raise ValueError("A retry requires its explicit versioned budget policy")
        return None
    if policy != STRICT_RETRY_POLICY or config.get("numerical_mode") != "strict_deterministic":
        raise ValueError("Unknown or non-strict diagnostic retry policy")
    if config.get("retry_of") != STRICT_FAILED_RUN:
        raise ValueError("Retry must name the known interrupted strict startup")
    if config.get("phase2_gpu_hours_cap") != 10.0 or config.get("host_memory") != "24G" or config.get("gpu_type") != "a100":
        raise ValueError("Retry requires the bounded ten-hour project cap and existing A100/24G resources")
    if config.get("submission_preflight_path") != "docs/environment/continuation_20261128/submission_preflight_retry.json":
        raise ValueError("Retry preflight must use its new dated evidence path")
    if config.get("output_prefix") != "guidance_diagnostic_strict_retry_20261128":
        raise ValueError("Retry requires a distinct dated output prefix")
    path = ROOT / "results/milestone2" / STRICT_FAILED_RUN / "run.json"
    if sha(path) != config.get("retry_of_run_sha256"):
        raise ValueError("Pinned interrupted-attempt record changed")
    failed = json.loads(path.read_text())
    if (failed.get("run_id") != STRICT_FAILED_RUN or failed.get("status") != "failed"
            or not failed.get("sources_unchanged") or failed.get("completed_stages") != []
            or failed.get("branches") != {} or "Signal 15" not in failed.get("reason", "")):
        raise ValueError("Retry source is not the preserved zero-measurement interrupted startup")
    scientific_keys = ("active_phase", "split", "case_id", "seed", "reference_campaign",
        "reference_inputs_sha256", "step", "repeats", "numerical_mode", "cublas_workspace_config",
        "fixed_state_run", "fixed_state_sha256", "fixed_state_run_sha256", "deterministic_probe")
    previous = failed.get("config", {})
    for key in scientific_keys:
        if key not in config or key not in previous or config[key] != previous[key]:
            raise ValueError("Retry changes a scientific setting: " + key)
    return {"run": str(path.parent.resolve()), "run_sha256": config["retry_of_run_sha256"],
            "status": failed["status"], "reason": failed["reason"], "scientific_settings_unchanged": True}


def diagnostic_measurement_counts(branches):
    """Count saved derivative measurements, independently of startup checkpoints."""
    return {"decoder_vjp_repeats": sum(len(b.get("decoder_repeats", [])) for b in branches.values()),
            "denoiser_vjp_repeats": sum(len(b.get("denoiser_repeats", [])) for b in branches.values()),
            "objective_gradient_decompositions": sum(len(b.get("objective_gradients", {})) for b in branches.values())}


def plan(config):
    if config.get("active_phase") != 2 or config.get("split") != "dev":
        raise ValueError("Diagnostic is development Phase 2 only")
    if config.get("case_id") != "official_899_start8" or config.get("seed") != 0:
        raise ValueError("Diagnostic is restricted to the prespecified baseline case/seed")
    if config.get("reference_campaign") != "pilot_a7a01624017344a5e44d":
        raise ValueError("Unexpected reference campaign")
    if config.get("step") != 30 or not 2 <= config.get("repeats", 0) <= 4:
        raise ValueError("Use the first baseline guidance step and 2–4 repeats")
    retry = validate_retry(config)
    maximum_soft, maximum_hours = (1500, .5) if retry else (1000, 1 / 3)
    if not 0 < config.get("soft_budget_seconds", 0) <= maximum_soft:
        raise ValueError("Soft budget exceeds the selected bounded diagnostic policy")
    if not 0 < config.get("gpu_walltime_hours", 0) <= maximum_hours:
        raise ValueError("Diagnostic allocation exceeds the selected bounded policy")
    if retry and config["soft_budget_seconds"] + 120 > config["gpu_walltime_hours"] * 3600:
        raise ValueError("Retry needs walltime margin beyond its soft deadline")
    reference = ROOT / "results/milestone2" / config["reference_campaign"]
    inputs = reference / "inputs" / (config["case_id"] + "_seed0")
    provenance = json.loads((inputs / "provenance.json").read_text())
    observed = sha(inputs / "inputs.npz")
    if observed != config["reference_inputs_sha256"] or observed != provenance["inputs_sha256"]:
        raise ValueError("Pinned baseline inputs changed")
    if provenance["case"]["case_id"] != config["case_id"] or provenance["case"]["selected_view"] not in (0, 1):
        raise ValueError("Invalid case identity or external camera")
    run = json.loads((reference / "run.json").read_text())
    if run.get("status") != "completed" or not run.get("frozen_state_unchanged"):
        raise ValueError("Reference campaign lacks completed frozen-weight evidence")
    result = {"status": "planned", "case_id": config["case_id"], "seed": 0,
            "reference": str(reference.resolve()), "inputs": str(inputs.resolve()),
            "inputs_sha256": observed, "provenance_sha256": sha(inputs / "provenance.json"),
            "reference_run_sha256": sha(reference / "run.json"),
            "selected_view": provenance["case"]["selected_view"],
            "step": 30, "repeats": config["repeats"], "branches": 2,
            "soft_budget_seconds": config["soft_budget_seconds"],
            "holdout_consumed": False, "inference_updates_applied": 0}
    if retry:
        result["retry_source"] = retry
        result["budget_policy"] = STRICT_RETRY_POLICY
    if config.get("numerical_mode") == "strict_deterministic":
        if not retry and (config.get("soft_budget_seconds", 0) > 500 or config.get("gpu_walltime_hours", 0) > 1 / 6):
            raise ValueError("Strict follow-up must fit 500 seconds and a 10-minute allocation")
        if config.get("deterministic_probe", True) or config.get("cublas_workspace_config") != ":4096:8":
            raise ValueError("Strict follow-up uses strict main execution, without a second optional probe")
        if config.get("cleanup_reserve_seconds") != (90 if retry else 20):
            raise ValueError("Strict diagnostic cleanup reserve differs from its policy")
        fixed_run = ROOT / "results/milestone2" / config["fixed_state_run"]
        fixed_record_path = fixed_run / "run.json"
        if sha(fixed_record_path) != config["fixed_state_run_sha256"]:
            raise ValueError("Completed fixed-state source run changed")
        fixed_record = json.loads(fixed_record_path.read_text())
        if fixed_record.get("status") != "completed" or not fixed_record.get("frozen_state_unchanged") or not fixed_record.get("sources_unchanged"):
            raise ValueError("Fixed-state source run must be completed with unchanged source/weights")
        if fixed_record["config"]["case_id"] != config["case_id"] or fixed_record["config"]["seed"] != config["seed"] or fixed_record["config"]["step"] != config["step"]:
            raise ValueError("Fixed-state source case/seed/step differs")
        if fixed_record["specification"]["inputs_sha256"] != observed or fixed_record["specification"]["selected_view"] != result["selected_view"]:
            raise ValueError("Fixed-state source observation/noise/camera differs")
        fixed_path = fixed_run / "fixed_state.pt"
        if sha(fixed_path) != config["fixed_state_sha256"] or fixed_record["state_snapshot"]["sha256"] != config["fixed_state_sha256"]:
            raise ValueError("Pinned fixed-state source changed")
        result["fixed_state_source"] = {"run": str(fixed_run.resolve()), "path": str(fixed_path.resolve()),
            "sha256": config["fixed_state_sha256"], "run_sha256": config["fixed_state_run_sha256"],
            "sigma": fixed_record["sigma"], "tensor_manifest": fixed_record["state_snapshot"]["tensors"]}
    elif config.get("fixed_state_run"):
        raise ValueError("Fixed-state reuse is reserved for the strict follow-up")
    return result


class SoftBudgetExceeded(RuntimeError):
    pass


def main():
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    import yaml
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = yaml.safe_load(config_path.read_text())
    specification = plan(config)
    if args.plan:
        print(json.dumps(specification, indent=2)); return
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Model diagnostics require a Slurm GPU allocation")
    verify_launch_snapshot(config_path)
    numerical_mode = configure_launch_environment(config)

    paths = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__), config_path,
        ROOT / "scripts/env_paths.sh", ROOT / "scripts/activate_env.sh", ROOT / "slurm/guidance_diagnostic.sbatch"]
    sources = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    identifier = digest_json({"config": config, "sources": sources, "inputs": specification["inputs_sha256"]})[:20]
    output = Path(os.environ["PROJECT_STORAGE"]) / "results/milestone2" / (config["output_prefix"] + "_" + identifier)
    output.mkdir(parents=True, exist_ok=False)
    record = {"status": "running", "run_id": output.name, "started_utc": utc(),
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "config": config, "specification": specification, "source_manifest": sources,
        "evidence_type": "model_fixed_state_guidance_diagnostic", "holdout_consumed": False,
        "launch_source_digest": os.environ["DIAGNOSTIC_EXPECTED_SOURCE_DIGEST"],
        "launch_config_sha256": os.environ["DIAGNOSTIC_EXPECTED_CONFIG_SHA256"],
        "warmup_policy": ("Saved identical pre-step30 latents; no prefix replay" if numerical_mode == "strict_deterministic"
                          else "Common unguided prefix only; no full historical M0 warmup/order reproduction"),
        "inference_updates_applied": 0, "completed_stages": [], "branches": {}, "optional_probe": {"status": "not_started"},
        "startup_timing": {}, "measurement_counts": diagnostic_measurement_counts({})}
    atomic_json(output / "run.json", record)
    atomic_json(output / "source_manifest.json", sources)
    atomic_json(output / "input_manifest.json", specification)
    try:
        with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as archive:
            for path in paths:
                archive.add(path, arcname=str(path.relative_to(ROOT)))
        # Retain the exact initial-only arrays used below, never re-encode observations.
        import numpy as np
        allowed = ("initial", "condition_latents", "history_latents", "raw_noise", "mask",
            "replay_requested_poses", "hold_requested_poses", "replay_effective_poses", "hold_effective_poses")
        with np.load(Path(specification["inputs"]) / "inputs.npz", allow_pickle=False) as saved:
            arrays = {key: saved[key].copy() for key in allowed}
        np.savez_compressed(output / "observed_inputs.npz", **arrays)
        record["observed_inputs_sha256"] = sha(output / "observed_inputs.npz")
    except BaseException as exc:
        record.update(status="failed", reason=repr(exc), traceback=traceback.format_exc(), finished_utc=utc())
        atomic_json(output / "run.json", record)
        raise

    def checkpoint(stage=None):
        if stage: record["completed_stages"].append(stage)
        record["elapsed_seconds"] = time.monotonic() - started
        record["measurement_counts"] = diagnostic_measurement_counts(record["branches"])
        atomic_json(output / "run.json", record)
        atomic_json(output / "summary.json", {k: record[k] for k in (
            "status", "run_id", "specification", "completed_stages", "branches", "optional_probe", "elapsed_seconds",
            "startup_timing", "measurement_counts")})
        if stage: print(json.dumps({"stage": stage, "elapsed_seconds": record["elapsed_seconds"]}), flush=True)

    def startup_event(name):
        record["startup_timing"][name] = {"elapsed_seconds": time.monotonic() - started, "utc": utc()}
        record["current_stage"] = name
        checkpoint()
        print(json.dumps({"startup_stage": name, **record["startup_timing"][name]}), flush=True)

    def budget(reserve=None):
        if reserve is None: reserve = config.get("cleanup_reserve_seconds", 45)
        if time.monotonic() - started > config["soft_budget_seconds"] - reserve:
            raise SoftBudgetExceeded("Soft deadline reached; completed stages preserved")

    def interrupted(signum, frame):
        record["received_signal"] = signum
        record["signal_received_utc"] = utc()
        record["signal_received_elapsed_seconds"] = time.monotonic() - started
        atomic_json(output / "signal.json", {k: record.get(k) for k in (
            "received_signal", "signal_received_utc", "signal_received_elapsed_seconds", "current_stage")})
        raise InterruptedError("Signal " + str(signum))
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)

    agent = None
    before = None
    try:
        startup_event("runtime_import_started")
        import torch
        from causal_guidance.backbone.ctrl_world_adapter import load_native_agent, frozen_state_digest
        from causal_guidance.sampling.guided import _prepare_branch, _model_output, _selected_video, bounded_correction
        from causal_guidance.sampling.paired import NEUTRAL_INSTRUCTION
        from causal_guidance.sampling.scheduler_adapter import predict_clean_latent, euler_clean_coefficients
        from causal_guidance.diagnostics.guidance import (tensor_fingerprint, tensor_comparison,
            gradient_geometry, loss_cotangents, decoder_vjp, denoiser_vjp,
            load_fixed_state, initialize_fixed_scheduler)
        startup_event("import_ready")
        if numerical_mode == "strict_deterministic":
            torch.use_deterministic_algorithms(True, warn_only=False)
            torch.backends.cudnn.deterministic = True
        if not torch.cuda.is_available(): raise RuntimeError("No allocated CUDA device")
        torch.backends.cudnn.benchmark = False
        random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
        record["numerical_backend"] = {"torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(), "cudnn": torch.backends.cudnn.version(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
        assets = Path(os.environ["PROJECT_STORAGE"]) / "assets"
        budget()
        startup_event("model_load_started")
        agent, _ = load_native_agent({"upstream_path": str(ROOT / "third_party/Ctrl-World"),
            "svd_model_path": str(assets / "stabilityai--stable-video-diffusion-img2vid"),
            "clip_model_path": str(assets / "openai--clip-vit-base-patch32"),
            "checkpoint_path": str(assets / "yjguo--Ctrl-World/checkpoint-10000.pt"), "steps": 50})
        startup_event("model_constructed")
        record["model_loading_seconds"] = (record["startup_timing"]["model_constructed"]["elapsed_seconds"]
            - record["startup_timing"]["model_load_started"]["elapsed_seconds"])
        startup_event("prehash_started")
        before = frozen_state_digest(agent.model)
        startup_event("prehash_finished")
        record["initial_frozen_hash_seconds"] = (record["startup_timing"]["prehash_finished"]["elapsed_seconds"]
            - record["startup_timing"]["prehash_started"]["elapsed_seconds"])
        record["frozen_state_before_sha256"] = before
        reference_run = json.loads((Path(specification["reference"]) / "run.json").read_text())
        if before != reference_run["frozen_state_sha256"]:
            raise RuntimeError("Model differs from pinned completed baseline")
        checkpoint("model_loaded_frozen_verified")
        budget()
        record["current_stage"] = "fixed_state_diagnostic"
        def model_tensor(key): return torch.from_numpy(arrays[key]).to(agent.device, agent.dtype)
        condition, history, noise = [model_tensor(k) for k in ("condition_latents", "history_latents", "raw_noise")]
        for branch in ("replay", "hold"):
            actual = agent.normalize_bound(arrays[branch + "_requested_poses"], agent.state_p01, agent.state_p99)
            if not np.array_equal(actual, arrays[branch + "_effective_poses"]):
                raise RuntimeError("Native action normalization changed")
        initial = torch.from_numpy(arrays["initial"]).to(agent.device)
        masks = {specification["selected_view"]: torch.from_numpy(arrays["mask"]).to(agent.device)}
        states = [_prepare_branch(agent, arrays[b + "_requested_poses"], condition, history, noise,
            NEUTRAL_INSTRUCTION, 50) for b in ("replay", "hold")]
        fixed_values = None
        if "fixed_state_source" in specification:
            source = specification["fixed_state_source"]
            fixed_values = load_fixed_state(source["path"], source["sha256"], source["tensor_manifest"], specification["selected_view"])
            record["fixed_scheduler_restore"] = []
            for b, state in enumerate(states):
                state["sample"] = fixed_values[f"branch{b}_current_latent"].to(agent.device)
                record["fixed_scheduler_restore"].append(initialize_fixed_scheduler(state["scheduler"],
                    state["sample"], config["step"], source["sigma"]))
            checkpoint("fixed_state_restored_without_prefix_or_solver_updates")
        else:
            for index in range(config["step"]):
                budget()
                for state in states:
                    timestep = state["scheduler"].timesteps[index]
                    with torch.no_grad():
                        predicted = _model_output(agent, state, state["sample"], timestep)
                        state["sample"] = state["scheduler"].step(predicted, timestep, state["sample"], s_churn=0.).prev_sample.detach()
                    if state["scheduler"].step_index != index + 1:
                        raise RuntimeError("Pre-guidance scheduler state diverged")
        index = config["step"]
        timestep = states[0]["scheduler"].timesteps[index]
        sigma = float(states[0]["scheduler"].sigmas[index])
        prediction_type = states[0]["scheduler"].config.prediction_type
        record["sigma"] = sigma
        record["euler_clean_coefficients"] = list(euler_clean_coefficients(sigma, prediction_type))
        clean, videos, predictions = [], [], []
        with torch.no_grad():
            for state in states:
                predicted = _model_output(agent, state, state["sample"], timestep)
                predictions.append(predicted.detach())
                clean.append(predict_clean_latent(state["sample"], predicted, sigma, prediction_type))
                videos.append(_selected_video(agent.model.pipeline.vae, clean[-1], masks))

        def save(label, tensors):
            path = output / (label + ".pt")
            if path.exists(): raise FileExistsError("Diagnostic tensor artifact already exists")
            cpu = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
            torch.save(cpu, path)
            return {"path": path.name, "sha256": sha(path),
                    "tensors": {key: tensor_fingerprint(value) for key, value in cpu.items()}}

        snapshot = {}
        for b in range(2):
            snapshot.update({f"branch{b}_current_latent": states[b]["sample"],
                f"branch{b}_model_output": predictions[b], f"branch{b}_clean": clean[b]})
            snapshot.update({f"branch{b}_decoded_view{v}": value for v, value in videos[b].items()})
        record["state_snapshot"] = save("fixed_state", snapshot)
        if fixed_values is not None:
            record["strict_forward_vs_original_fixed_state"] = {
                key: tensor_comparison(fixed_values[key], value) for key, value in snapshot.items()}
        checkpoint("fixed_state_at_first_guidance_step")
        deterministic_inputs = None
        for b, state in enumerate(states):
            budget()
            result = {"losses": {}, "cotangents": {}, "decoder_repeats": [], "denoiser_repeats": [],
                "objective_gradients": {}, "interpretation": "Fixed state only; no final video efficacy inference"}
            record["branches"][str(b)] = result
            cotangents = {}
            for objective in ("combined", "anchor", "pair", "zero_pair"):
                cotangents[objective], result["losses"][objective] = loss_cotangents(videos, initial, masks, b, objective)
                result["cotangents"][objective] = save(f"b{b}_{objective}_cotangent", {
                    "view" + str(v): value for v, value in cotangents[objective].items()})
            decode = lambda z: _selected_video(agent.model.pipeline.vae, z, masks)
            forward = lambda z: _model_output(agent, state, z, timestep)
            first_clean_gradient = None
            for repeat in range(config["repeats"]):
                budget()
                gradient, decoded = decoder_vjp(decode, clean[b], cotangents["combined"])
                item = save(f"b{b}_decoder_repeat{repeat}", {"clean_gradient": gradient,
                    **{"decoded_view" + str(v): value for v, value in decoded.items()}})
                item["forward_vs_snapshot"] = {str(v): tensor_comparison(videos[b][v], decoded[v]) for v in masks}
                if first_clean_gradient is None: first_clean_gradient = gradient.detach().clone()
                item["gradient_vs_first"] = tensor_comparison(first_clean_gradient, gradient)
                result["decoder_repeats"].append(item)
                checkpoint(f"branch{b}_decoder_repeat{repeat}")
            first_model = None
            for repeat in range(config["repeats"]):
                budget()
                terms = denoiser_vjp(forward, state["sample"], first_clean_gradient, sigma, prediction_type)
                item = save(f"b{b}_denoiser_repeat{repeat}", terms)
                if first_model is None: first_model = {k: v.detach().clone() for k, v in terms.items()}
                item["vs_first"] = {k: tensor_comparison(first_model[k], v) for k, v in terms.items()}
                item["forward_vs_snapshot"] = tensor_comparison(predictions[b], terms["model_output"])
                result["denoiser_repeats"].append(item)
                checkpoint(f"branch{b}_denoiser_repeat{repeat}")
            # Fixed decoder/output state; independently recompute each objective.
            gradients = {"combined": first_model["latent_gradient"]}
            clean_gradients = {"combined": first_clean_gradient}
            for objective in ("anchor", "pair", "zero_pair"):
                budget()
                gclean, _ = decoder_vjp(decode, clean[b], cotangents[objective])
                terms = denoiser_vjp(forward, state["sample"], gclean, sigma, prediction_type)
                gradients[objective] = terms["latent_gradient"]
                clean_gradients[objective] = gclean
                result["objective_gradients"][objective] = save(f"b{b}_{objective}_gradient", {"clean_gradient": gclean, **terms})
                checkpoint(f"branch{b}_{objective}_decomposition")
            result["anchor_pair_geometry"] = gradient_geometry(gradients["anchor"], gradients["pair"])
            result["zero_pair_vs_anchor"] = {"clean": tensor_comparison(clean_gradients["anchor"], clean_gradients["zero_pair"]),
                "latent": tensor_comparison(gradients["anchor"], gradients["zero_pair"])}
            result["linearity_residual"] = {"clean": tensor_comparison(clean_gradients["anchor"] + clean_gradients["pair"], clean_gradients["combined"]),
                "latent": tensor_comparison(gradients["anchor"] + gradients["pair"], gradients["combined"]),
                "note": "Separate BF16/backward calls may differ; residual is measured, not assumed zero"}
            result["projected_update_diagnostics"] = {}
            for name, gradient in gradients.items():
                updated, info = bounded_correction(state["sample"], gradient, .001, .001)
                delta = updated.float() - state["sample"].float()
                anchor_gradient = gradients["anchor"].double()
                info["first_order_anchor_loss_change"] = float((anchor_gradient * delta.double()).sum())
                info["first_order_pair_loss_change"] = float((gradients["pair"].double() * delta.double()).sum())
                denom = float(anchor_gradient.norm() * delta.double().norm())
                info["cosine_update_with_negative_anchor"] = -info["first_order_anchor_loss_change"] / denom if denom else None
                info["applied_to_sampler"] = False
                result["projected_update_diagnostics"][name] = info
            result["historical_first_gradient_comparison"] = {}
            for method, objective in (("B_anchor", "anchor"), ("M2", "combined")):
                path = Path(specification["reference"]) / (config["case_id"] + "_seed0_" + method) / "gradient_evidence.npz"
                with np.load(path, allow_pickle=False) as historical:
                    result["historical_first_gradient_comparison"][method] = {
                        "source_sha256": sha(path),
                        "clean": tensor_comparison(torch.from_numpy(historical[f"branch{b}_clean_gradient"]), clean_gradients[objective]),
                        "latent": tensor_comparison(torch.from_numpy(historical[f"branch{b}_latent_gradient"]), gradients[objective])}
                diagnostic_path = path.with_name("guidance_diagnostics.json")
                historical_step = json.loads(diagnostic_path.read_text())["guidance_records"][0]
                result["historical_first_gradient_comparison"][method]["forward_check"] = {
                    "diagnostics_sha256": sha(diagnostic_path),
                    "historical_step": historical_step["step"], "historical_sigma": historical_step["sigma"],
                    "loss_difference": {key: result["losses"][current] - historical_step["loss_before"][key]
                        for key, current in (("anchor", "anchor"), ("pair", "pair"), ("total", objective))}}
            result["status"] = "completed"
            result["current_latent_unchanged"] = tensor_fingerprint(state["sample"]) == record["state_snapshot"]["tensors"][f"branch{b}_current_latent"]
            result["scheduler_step_index"] = state["scheduler"].step_index
            if not result["current_latent_unchanged"] or result["scheduler_step_index"] != index:
                raise RuntimeError("Fixed-state diagnostic changed its latent or advanced the scheduler")
            checkpoint(f"branch{b}_core_complete")
            if b == 0: deterministic_inputs = (clean[b], cotangents["combined"], first_clean_gradient, state)
            del gradients, clean_gradients, first_model, terms

        if config.get("deterministic_probe") and time.monotonic() - started < config["soft_budget_seconds"] - 180:
            old_deterministic = torch.are_deterministic_algorithms_enabled()
            old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
            old_cudnn = torch.backends.cudnn.deterministic
            probe = {"status": "running", "branch": 0, "errors": [], "decoder_repeats": [], "denoiser_repeats": []}
            record["optional_probe"] = probe
            try:
                torch.use_deterministic_algorithms(True, warn_only=False)
                torch.backends.cudnn.deterministic = True
                c, cot, gc, state = deterministic_inputs
                for component in ("decoder", "denoiser"):
                    first = None
                    try:
                        for repeat in range(2):
                            budget(90)
                            if component == "decoder":
                                g, decoded = decoder_vjp(lambda z: _selected_video(agent.model.pipeline.vae, z, masks), c, cot)
                                values = {"clean_gradient": g, **{"decoded_view" + str(v): value for v, value in decoded.items()}}
                            else:
                                values = denoiser_vjp(lambda z: _model_output(agent, state, z, timestep), state["sample"], gc, sigma, prediction_type)
                            item = save(f"deterministic_{component}_repeat{repeat}", values)
                            if first is None: first = {k: v.detach().clone() for k, v in values.items()}
                            item["vs_first"] = {k: tensor_comparison(first[k], v) for k, v in values.items()}
                            probe[component + "_repeats"].append(item)
                            checkpoint(f"deterministic_{component}_repeat{repeat}")
                    except RuntimeError as exc:
                        probe["errors"].append({"stage": component, "error": repr(exc)})
                        checkpoint(f"deterministic_{component}_error_preserved")
                probe["status"] = "completed" if not probe["errors"] else "partial_or_unsupported"
            except RuntimeError as exc:
                probe["status"] = "unsupported_or_failed"
                probe["errors"].append({"stage": "setup", "error": repr(exc)})
            finally:
                torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
                torch.backends.cudnn.deterministic = old_cudnn
                checkpoint("optional_deterministic_probe_finished")
        else:
            record["optional_probe"] = {"status": "skipped", "reason": "disabled_or_insufficient_soft_budget"}
        record["status"] = "completed"
    except BaseException as exc:
        record["status"] = "budget_exhausted" if isinstance(exc, SoftBudgetExceeded) else "interrupted" if isinstance(exc, InterruptedError) else "failed"
        record["reason"] = repr(exc)
        record["traceback"] = traceback.format_exc()
        if record.get("received_signal"):
            record["failure_category"] = "signal_interruption_during_" + record.get("current_stage", "unknown_stage")
        raise
    finally:
        if agent is not None and before is not None:
            try:
                from causal_guidance.backbone.ctrl_world_adapter import frozen_state_digest
                after = frozen_state_digest(agent.model)
                record["frozen_state_after_sha256"] = after
                record["frozen_state_unchanged"] = before == after
                record["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
                record["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
                if before != after:
                    record["status"] = "failed"
                    record["reason"] = "Frozen model changed"
            except BaseException as exc:
                record["frozen_state_check_error"] = repr(exc)
                record["status"] = "failed"
        record["sources_unchanged"] = all(sha(ROOT / name) == value for name, value in sources.items())
        if not record["sources_unchanged"]:
            record["status"] = "failed"
            record["reason"] = "Executed source changed during diagnostic"
        record["finished_utc"] = utc()
        checkpoint()
        print(json.dumps({"status": record["status"], "output": str(output)}), flush=True)
    if record["status"] != "completed":
        raise RuntimeError("Diagnostic did not finish all core checks")


if __name__ == "__main__":
    main()
