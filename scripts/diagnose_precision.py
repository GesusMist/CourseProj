#!/usr/bin/env python3
"""Controlled native-precision VJP additivity and clone-only local response audit."""
from __future__ import annotations
import argparse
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
sys.path.insert(0, str(ROOT / "scripts"))
from causal_guidance.utils.provenance import atomic_json, digest_json, source_digest
from diagnose_guidance import (sha, utc, verify_launch_snapshot, configure_launch_environment,
                              SoftBudgetExceeded, plan as reference_plan)

REFERENCE_RUN = "guidance_diagnostic_strict_retry_20261128_1db5cd58472334106183"
REFERENCE_RUN_SHA256 = "abd152b4ffa33873a931f08d14ad303f5a064536cfd1d3154ad1abad5e9b42be"
POLICY = "precision_additivity_20261128"


def validate_config(config):
    expected = {"active_phase": 2, "split": "dev", "budget_policy": POLICY,
        "case_id": "official_899_start8", "seed": 0, "step": 30,
        "reference_strict_run": REFERENCE_RUN, "reference_strict_run_sha256": REFERENCE_RUN_SHA256,
        "numerical_mode": "strict_deterministic", "cublas_workspace_config": ":4096:8",
        "sum_repeats": 2, "network_precision": "native_bfloat16", "response_probe": True,
        "response_step_size": .001, "response_trust_ratio": .001,
        "cleanup_reserve_seconds": 90, "phase2_gpu_hours_cap": 14.,
        "host_memory": "24G", "gpu_type": "a100", "output_prefix": "precision_diagnostic_20261128",
        "submission_preflight_path": "docs/environment/continuation_20261128/precision/submission_preflight.json"}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError("Precision diagnostic setting differs from its bounded policy: " + key)
    if not 0 < config.get("soft_budget_seconds", 0) <= 1500 or not 0 < config.get("gpu_walltime_hours", 0) <= .5:
        raise ValueError("Precision diagnostic exceeds its bounded allocation")
    if config["soft_budget_seconds"] + 120 > config["gpu_walltime_hours"] * 3600:
        raise ValueError("Precision diagnostic needs cleanup margin")


def plan(config):
    validate_config(config)
    directory = ROOT / "results/milestone2" / REFERENCE_RUN
    path = directory / "run.json"
    if sha(path) != REFERENCE_RUN_SHA256:
        raise ValueError("Pinned strict reference run changed")
    reference = json.loads(path.read_text())
    if (reference.get("run_id") != REFERENCE_RUN or reference.get("status") != "completed"
            or not reference.get("frozen_state_unchanged") or not reference.get("sources_unchanged")):
        raise ValueError("Precision study requires completed strict frozen/source evidence")
    for key in ("active_phase", "split", "case_id", "seed", "step", "numerical_mode", "cublas_workspace_config"):
        if reference["config"][key] != config[key]:
            raise ValueError("Precision study changes reference scientific setting: " + key)
    specification = reference_plan(reference["config"])
    # These reference artifacts supply the exact native inputs, not new encodings.
    entries = [reference["state_snapshot"]]
    for branch in ("0", "1"):
        info = reference["branches"][branch]
        if info.get("status") != "completed" or not info.get("current_latent_unchanged") or info.get("scheduler_step_index") != 30:
            raise ValueError("Reference branch lacks fixed-state completion")
        entries += [info["decoder_repeats"][0], info["denoiser_repeats"][0]]
        entries += [info["objective_gradients"][name] for name in ("anchor", "pair")]
        entries += [info["cotangents"][name] for name in ("combined", "anchor", "pair")]
    manifests = {}
    for entry in entries:
        artifact = (directory / entry["path"]).resolve()
        if artifact.parent != directory.resolve() or artifact.suffix != ".pt" or sha(artifact) != entry["sha256"]:
            raise ValueError("Strict reference artifact changed")
        manifests[entry["path"]] = entry["sha256"]
    return {**specification, "budget_policy": POLICY, "soft_budget_seconds": config["soft_budget_seconds"],
        "reference_strict": str(directory.resolve()), "reference_strict_run_sha256": REFERENCE_RUN_SHA256,
        "reference_artifact_sha256": manifests, "sum_repeats": 2,
        "decoder_vjp_measurements_planned": 10, "denoiser_vjp_measurements_planned": 10,
        "clone_response_measurements_planned": 4, "network_precision": "native_bfloat16",
        "reporting_precision": "float64", "inference_updates_applied": 0, "solver_advances": 0}


def diagnostic_measurement_counts(branches):
    return {"decoder_vjps": sum(len(b.get("decoder", {})) for b in branches.values()),
            "denoiser_vjps": sum(len(b.get("denoiser", {})) for b in branches.values()),
            "clone_responses": sum(len(b.get("responses", {})) for b in branches.values())}


def require_exact(comparisons, message):
    if not comparisons or not all(value["exact_equal"] for value in comparisons.values()):
        raise RuntimeError(message)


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

    paths = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "scripts").rglob("*.py")) + [config_path,
        ROOT / "scripts/env_paths.sh", ROOT / "scripts/activate_env.sh", ROOT / "slurm/precision_diagnostic.sbatch"]
    sources = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    identifier = digest_json({"config": config, "sources": sources, "inputs": specification["inputs_sha256"]})[:20]
    output = Path(os.environ["PROJECT_STORAGE"]) / "results/milestone2" / (config["output_prefix"] + "_" + identifier)
    output.mkdir(parents=True, exist_ok=False)
    record = {"status": "running", "run_id": output.name, "started_utc": utc(),
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "host": socket.gethostname(),
        "config": config, "specification": specification, "source_manifest": sources,
        "evidence_type": "model_fixed_state_precision_diagnostic", "holdout_consumed": False,
        "launch_source_digest": os.environ["DIAGNOSTIC_EXPECTED_SOURCE_DIGEST"],
        "launch_config_sha256": os.environ["DIAGNOSTIC_EXPECTED_CONFIG_SHA256"],
        "warmup_policy": ("Saved identical pre-step30 latents; no prefix replay" if numerical_mode == "strict_deterministic"
                          else "Common unguided prefix only; no full historical M0 warmup/order reproduction"),
        "inference_updates_applied": 0, "completed_stages": [], "branches": {}, "probe_scope": "native BF16 derivatives; FP64 bookkeeping; clone-only response",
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
            "status", "run_id", "specification", "completed_stages", "branches", "probe_scope", "elapsed_seconds",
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
        from causal_guidance.sampling.guided import _prepare_branch, _model_output, _selected_video, _loss_terms
        from causal_guidance.sampling.paired import NEUTRAL_INSTRUCTION
        from causal_guidance.sampling.scheduler_adapter import predict_clean_latent, euler_clean_coefficients
        from causal_guidance.diagnostics.guidance import (tensor_fingerprint, tensor_comparison,
            gradient_geometry, loss_cotangents, decoder_vjp, denoiser_vjp,
            load_fixed_state, initialize_fixed_scheduler)
        from causal_guidance.diagnostics.precision import (load_artifact, fp32_sum,
            residual_decomposition, accumulation_comparison, one_step_response)
        reference_record = json.loads((Path(specification["reference_strict"]) / "run.json").read_text())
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
        if record["numerical_backend"] != reference_record["numerical_backend"]:
            raise RuntimeError("Numerical backend differs from pinned strict reference")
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
        strict_snapshot = load_artifact(specification["reference_strict"], reference_record["state_snapshot"])
        record["forward_vs_strict_reference"] = {key: tensor_comparison(strict_snapshot[key], value) for key, value in snapshot.items()}
        checkpoint("fixed_state_at_first_guidance_step")
        require_exact(record["strict_forward_vs_original_fixed_state"], "Original fixed-state forward identity failed")
        require_exact(record["forward_vs_strict_reference"], "Strict reference forward identity failed")
        response_gradients = {}
        for b, state in enumerate(states):
            budget()
            record["current_stage"] = f"branch{b}_core"
            result = {"decoder": {}, "denoiser": {}, "responses": {}, "status": "running"}
            record["branches"][str(b)] = result
            reference = reference_record["branches"][str(b)]
            reference_dir = specification["reference_strict"]
            combined_decoder = load_artifact(reference_dir, reference["decoder_repeats"][0])
            combined_terms = load_artifact(reference_dir, reference["denoiser_repeats"][0])
            objectives = {name: load_artifact(reference_dir, reference["objective_gradients"][name]) for name in ("anchor", "pair")}
            gradients = {"combined": combined_decoder["clean_gradient"].to(agent.device),
                **{name: value["clean_gradient"].to(agent.device) for name, value in objectives.items()}}
            gradients["sum"] = fp32_sum(gradients["anchor"], gradients["pair"])
            reference_terms = {"combined": combined_terms, **objectives}
            cotangents = {name: {int(key.removeprefix("view")): value.to(agent.device)
                for key, value in load_artifact(reference_dir, reference["cotangents"][name]).items()}
                for name in ("combined", "anchor", "pair")}
            cotangents["sum"] = {view: fp32_sum(cotangents["anchor"][view], cotangents["pair"][view]) for view in masks}
            result["input_artifact"] = save(f"b{b}_native_inputs", {
                **{f"clean_{name}": value for name, value in gradients.items()},
                **{f"cotangent_{name}_view{view}": value for name, values in cotangents.items() for view, value in values.items()}})
            result["cotangent_sum"] = {str(view): {
                "native_fp32_sum_vs_combined": tensor_comparison(cotangents["sum"][view], cotangents["combined"][view]),
                "fp64_sum_vs_combined": tensor_comparison(cotangents["anchor"][view].double() + cotangents["pair"][view].double(), cotangents["combined"][view])}
                for view in masks}
            result["clean_input_sum"] = {
                "native_fp32_sum_vs_combined": tensor_comparison(gradients["sum"], gradients["combined"]),
                "fp64_sum_vs_native_fp32_sum": tensor_comparison(gradients["anchor"].double() + gradients["pair"].double(), gradients["sum"])}
            checkpoint(f"branch{b}_native_inputs_saved")
            forward = lambda z: _model_output(agent, state, z, timestep)
            decode = lambda z: _selected_video(agent.model.pipeline.vae, z, masks)
            decoder_values = {}
            for name in ("combined", "sum", "anchor", "pair", "sum_repeat"):
                budget()
                incoming = cotangents["sum" if name == "sum_repeat" else name]
                gradient, decoded = decoder_vjp(decode, clean[b], incoming)
                decoder_values[name] = gradient
                item = {"artifact": save(f"b{b}_decoder_{name}", {"clean_gradient": gradient,
                        **{f"decoded_view{view}": value for view, value in decoded.items()}}),
                        "forward_vs_snapshot": {str(view): tensor_comparison(videos[b][view], decoded[view]) for view in masks}}
                if name in ("combined", "anchor", "pair"):
                    item["vs_strict_reference"] = {"clean_gradient": tensor_comparison(gradients[name], gradient)}
                if name == "sum_repeat":
                    item["vs_first_sum"] = {"clean_gradient": tensor_comparison(decoder_values["sum"], gradient)}
                result["decoder"][name] = item
                checkpoint(f"branch{b}_decoder_{name}")
                require_exact(item["forward_vs_snapshot"], "Decoder forward changed")
                for key in ("vs_strict_reference", "vs_first_sum"):
                    if key in item: require_exact(item[key], "Decoder reference/repeat equality failed")
            summary, tensors = residual_decomposition(*(decoder_values[name] for name in ("combined", "sum", "anchor", "pair")))
            result["decoder_residual_decomposition"] = {**summary, "artifact": save(f"b{b}_decoder_residuals_fp64", tensors)}
            terms_by_name = {}
            a, coefficient = euler_clean_coefficients(sigma, prediction_type)
            for name in ("combined", "sum", "anchor", "pair", "sum_repeat"):
                budget()
                incoming = gradients["sum" if name == "sum_repeat" else name]
                terms = denoiser_vjp(forward, state["sample"], incoming, sigma, prediction_type)
                terms_by_name[name] = terms
                actual_scaled = coefficient * incoming
                item = {"artifact": save(f"b{b}_denoiser_{name}", {"clean_gradient": incoming,
                    "direct_before_cast_fp32": a * incoming, "scaled_model_cotangent_fp32": actual_scaled,
                    "effective_model_cotangent_bf16": actual_scaled.to(terms["model_output"].dtype), **terms}),
                    "forward_vs_snapshot": {"model_output": tensor_comparison(predictions[b], terms["model_output"])},
                    "same_component_accumulation": accumulation_comparison(terms)}
                if name in reference_terms:
                    item["vs_strict_reference"] = {key: tensor_comparison(reference_terms[name][key], value) for key, value in terms.items()}
                if name == "sum_repeat":
                    item["vs_first_sum"] = {key: tensor_comparison(terms_by_name["sum"][key], value) for key, value in terms.items()}
                result["denoiser"][name] = item
                checkpoint(f"branch{b}_denoiser_{name}")
                require_exact(item["forward_vs_snapshot"], "Denoiser forward changed")
                for key in ("vs_strict_reference", "vs_first_sum"):
                    if key in item: require_exact(item[key], "Denoiser reference/repeat equality failed")
            result["denoiser_residual_decomposition"] = {}
            decomposition_tensors = {}
            for component in ("direct_gradient", "model_gradient", "latent_gradient"):
                summary, tensors = residual_decomposition(*(terms_by_name[name][component] for name in ("combined", "sum", "anchor", "pair")))
                result["denoiser_residual_decomposition"][component] = summary
                decomposition_tensors.update({component + "_" + key: value for key, value in tensors.items()})
            result["denoiser_residual_artifact"] = save(f"b{b}_denoiser_residuals_fp64", decomposition_tensors)
            result["core_complete"] = True
            checkpoint(f"branch{b}_additivity_core_complete")
            response_gradients[b] = {name: terms_by_name[name]["latent_gradient"] for name in ("anchor", "pair", "combined")}
            result["current_latent_unchanged"] = tensor_fingerprint(state["sample"]) == record["state_snapshot"]["tensors"][f"branch{b}_current_latent"]
            result["scheduler_step_index"] = state["scheduler"].step_index
            if not result["current_latent_unchanged"] or result["scheduler_step_index"] != index:
                raise RuntimeError("Precision core changed fixed state")
        checkpoint("both_branches_additivity_core_complete")
        for b, state in enumerate(states):
            result = record["branches"][str(b)]
            forward = lambda z: _model_output(agent, state, z, timestep)
            decode = lambda z: _selected_video(agent.model.pipeline.vae, z, masks)
            terms_by_name = {name: {"latent_gradient": value} for name, value in response_gradients[b].items()}
            # Diagnostic clones only: the other branch and both solver states remain fixed.
            for name in ("anchor", "combined"):
                budget()
                record["current_stage"] = f"branch{b}_clone_response_{name}"
                with torch.no_grad():
                    before_losses = {key: float(value) for key, value in _loss_terms(videos[0], videos[1], initial, masks, 1., 1.).items()}
                def evaluate_updated(updated):
                    with torch.no_grad():
                        prediction = forward(updated)
                        updated_clean = predict_clean_latent(updated, prediction, sigma, prediction_type)
                        updated_video = decode(updated_clean)
                        paired = list(videos); paired[b] = updated_video
                        losses = {key: float(value) for key, value in _loss_terms(paired[0], paired[1], initial, masks, 1., 1.).items()}
                    return losses, {"model_output": prediction, "clean": updated_clean,
                        **{f"decoded_view{view}": value for view, value in updated_video.items()}}
                response, tensors = one_step_response(state["sample"], terms_by_name[name]["latent_gradient"],
                    evaluate_updated, before_losses, terms_by_name["anchor"]["latent_gradient"], terms_by_name["pair"]["latent_gradient"], terms_by_name["combined"]["latent_gradient"])
                response["objective"] = name
                response["state_checks"] = {str(j): {"current_latent_unchanged": tensor_fingerprint(other["sample"]) == record["state_snapshot"]["tensors"][f"branch{j}_current_latent"],
                    "scheduler_step_index": other["scheduler"].step_index, "sigma": float(other["scheduler"].sigmas[index])} for j, other in enumerate(states)}
                if any(not check["current_latent_unchanged"] or check["scheduler_step_index"] != index or check["sigma"] != sigma for check in response["state_checks"].values()):
                    raise RuntimeError("Clone response changed fixed state/scheduler")
                response["artifact"] = save(f"b{b}_response_{name}", {"original_latent": state["sample"],
                    **{f"other_branch_decoded_view{view}": value for view, value in videos[1-b].items()}, **tensors})
                result["responses"][name] = response
                checkpoint(f"branch{b}_clone_response_{name}")
            result["current_latent_unchanged"] = tensor_fingerprint(state["sample"]) == record["state_snapshot"]["tensors"][f"branch{b}_current_latent"]
            result["scheduler_step_index"] = state["scheduler"].step_index
            if not result["current_latent_unchanged"] or result["scheduler_step_index"] != index:
                raise RuntimeError("Precision diagnostic mutated its fixed latent or advanced a solver")
            result["status"] = "completed"
            checkpoint(f"branch{b}_complete")
        record["diagnostic_clone_responses"] = 4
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
        record["sources_unchanged"] = (source_digest(ROOT) == record["launch_source_digest"] and all(sha(ROOT / name) == value for name, value in sources.items()))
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
