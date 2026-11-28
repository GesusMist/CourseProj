"""Six-call unguided paired diagnostic after a verified native G0 run.

All compared videos use sequence-safe decoding. This is a sampling/control test,
not a guidance, calibrated action-adherence or background-stability experiment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import resource
import random
import shutil
import time

CALLS = (
    ("native_replay_A", "native_reference", "replay", "A"),
    ("paired_replay_A", "latent_adapter", "replay", "A"),
    ("paired_hold_A", "latent_adapter", "hold", "A"),
    ("swapped_hold_A", "latent_adapter", "hold", "A"),
    ("swapped_replay_A", "latent_adapter", "replay", "A"),
    ("independent_hold_B", "latent_adapter", "hold", "B"),
)
NEUTRAL_INSTRUCTION = "Move the robot gripper."


def _hash_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def _hash_array(array):
    h = hashlib.sha256()
    h.update(str(array.shape).encode()); h.update(str(array.dtype).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def _numpy_rng_hash(state):
    h = hashlib.sha256()
    h.update(repr((state[0],state[2],state[3],state[4])).encode())
    h.update(state[1].tobytes())
    return h.hexdigest()


def construct_pose_controls(cached_poses):
    import numpy as np
    replay = np.asarray(cached_poses).copy()
    if replay.shape != (11, 7) or not np.isfinite(replay).all():
        raise ValueError("Expected six history plus five current/future seven-coordinate poses")
    hold = replay.copy()
    hold[6:] = replay[6]
    return {"replay": replay, "hold": hold}


def unpack_views(packed):
    """[1,T,C,3H,W] -> [view,T,C,H,W], preserving the official height bands."""
    if tuple(packed.shape) != (1, 5, 4, 72, 40):
        raise ValueError("Unexpected packed Ctrl-World latent layout")
    return packed.reshape(1,5,4,3,24,40).permute(0,3,1,2,4,5).reshape(3,5,4,24,40)


def compare_arrays(first, second, atol=1e-5, rtol=1e-5):
    import numpy as np
    if first.shape != second.shape or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise ValueError("Comparison requires finite matching arrays")
    return {"max_abs": float(np.abs(first.astype(np.float32)-second.astype(np.float32)).max()),
        "exact_equal": bool(np.array_equal(first, second)),
        "within_tolerance": bool(np.allclose(first, second, atol=atol, rtol=rtol)),
        "atol": atol, "rtol": rtol}


def _latent_only(agent, replay_module, poses, condition, history, raw_noise, instruction):
    import torch
    args = agent.args
    effective = agent.normalize_bound(poses, agent.state_p01, agent.state_p99)
    action = torch.tensor(effective).unsqueeze(0).to(agent.device).to(agent.dtype)
    with torch.no_grad():
        token = agent.model.action_encoder(action, instruction, agent.model.tokenizer, agent.model.text_encoder)
        _, packed = replay_module.CtrlWorldDiffusionPipeline.__call__(
            agent.model.pipeline, image=condition, text=token, width=args.width,
            height=int(args.height*3), num_frames=args.num_frames, history=history,
            num_inference_steps=args.num_inference_steps, decode_chunk_size=args.decode_chunk_size,
            max_guidance_scale=args.guidance_scale, fps=args.fps, motion_bucket_id=args.motion_bucket_id,
            mask=None, output_type="latent", return_dict=False, frame_level_cond=True,
            latents=raw_noise.clone(),
        )
    return unpack_views(packed)


def run_paired(config: dict, output_dir: str | Path) -> dict:
    """Execute the six controls. Required: parent_native_run plus native asset paths.

    Root CLI supplies seed/steps and resolved paths. No model import happens until
    this function is called inside a Slurm GPU allocation.
    """
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Paired GPU diagnostic requires a Slurm allocation")
    import mediapy
    import numpy as np
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    from causal_guidance.backbone.ctrl_world_adapter import (
        UPSTREAM_REVISION, decode_views, frozen_state_digest, load_native_agent, validate_native_artifacts,
    )
    from causal_guidance.utils.provenance import atomic_json

    if not torch.cuda.is_available(): raise RuntimeError("No CUDA GPU visible")
    if not shutil.which("ffmpeg"):
        import imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    instruction = config.get("instruction", NEUTRAL_INSTRUCTION)
    if instruction != NEUTRAL_INSTRUCTION: raise ValueError("The diagnostic fixes one neutral instruction")
    parent = Path(config["parent_native_run"]).resolve()
    parent_record = json.loads((parent / "run.json").read_text())
    if parent_record.get("status") != "completed": raise ValueError("Parent native application is incomplete")
    parent_metrics = validate_native_artifacts(parent)
    if parent_metrics["episode_id"] != "899" or parent_metrics["start_idx"] != 8:
        raise ValueError("Paired diagnostic is fixed to the verified native case")
    root = Path(__file__).resolve().parents[3]
    gates = json.loads((root / "docs/gates.json").read_text())
    # CLI handles the project gate schema; retain its exact record as provenance.
    if gates.get("G0",{}).get("status") != "passed" or gates["G0"].get("run_id") != parent.name:
        raise ValueError("Source G0 visual review does not match the native parent")
    output = Path(output_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    if (output / "paired_metrics.json").exists(): raise FileExistsError("Paired result already exists")
    source_arrays = parent / "repeat_00/native_arrays.npz"
    with np.load(source_arrays, allow_pickle=False) as saved:
        cached = {key: saved[key].copy() for key in (
            "condition_latents", "history_latents", "requested_poses", "reference_original_uint8",
            "frame_indices", "source_frame_indices", "nominal_relative_seconds")}
    controls = construct_pose_controls(cached["requested_poses"])
    seed_a = int(config.get("seed", config.get("seeds", [20261031])[0]))
    seed_b = int(config.get("independent_noise_seed", seed_a + 1))
    if seed_a == seed_b: raise ValueError("Independent-noise diagnostic requires a different seed")
    torch.backends.cudnn.benchmark = False
    random.seed(seed_a); np.random.seed(seed_a)
    torch.manual_seed(seed_a); torch.cuda.manual_seed_all(seed_a)
    start = time.perf_counter(); agent, replay_module = load_native_agent(config)
    torch.cuda.synchronize(); loading_seconds = time.perf_counter()-start
    before_hash = frozen_state_digest(agent.model)
    if before_hash != parent_metrics["frozen_state_sha256"]:
        raise RuntimeError("Loaded model state differs from the frozen native parent")
    pipeline = agent.model.pipeline
    condition = torch.from_numpy(cached["condition_latents"]).to(agent.device, agent.dtype)
    history = torch.from_numpy(cached["history_latents"]).to(agent.device, agent.dtype)
    effective = {name: agent.normalize_bound(poses, agent.state_p01, agent.state_p99) for name, poses in controls.items()}
    effective_difference = float(np.abs(effective["replay"][6:]-effective["hold"][6:]).max())
    if effective_difference <= 1e-6: raise ValueError("Replay and hold collapse after normalization/clipping")
    noises = {label: randn_tensor((1,5,4,72,40), generator=torch.Generator(device=agent.device).manual_seed(seed),
        device=agent.device, dtype=agent.dtype) for label,seed in (("A",seed_a),("B",seed_b))}
    noise_arrays = {key: value.float().cpu().numpy() for key,value in noises.items()}
    if np.array_equal(noise_arrays["A"], noise_arrays["B"]): raise RuntimeError("Independent noises unexpectedly identical")
    np.savez_compressed(output / "paired_inputs.npz", **cached,
        replay_requested_poses=controls["replay"], hold_requested_poses=controls["hold"],
        replay_effective_poses=effective["replay"], hold_effective_poses=effective["hold"],
        raw_noise_A=noise_arrays["A"], raw_noise_B=noise_arrays["B"])
    # The original forward API decodes reference latents after sampling. They were
    # not cached by G0. Encode factual raw references using a separate RNG, solely
    # for that discarded panel; cached conditioning/history are never re-encoded.
    torch.cuda.synchronize(); reference_start = time.perf_counter()
    reference_rng = torch.Generator(device=agent.device).manual_seed(seed_a + 100003)
    reference_latents = []
    with torch.no_grad():
        for view in cached["reference_original_uint8"]:
            frames = torch.from_numpy(view).to(agent.device, agent.dtype).permute(0,3,1,2) / 255.0*2-1
            reference_latents.append(pipeline.vae.encode(frames).latent_dist.sample(generator=reference_rng) * pipeline.vae.config.scaling_factor)
    torch.cuda.synchronize(); reference_encoding_seconds = time.perf_counter()-reference_start
    shared_python_rng = random.getstate()
    shared_numpy_rng = np.random.get_state()
    shared_cpu_rng = torch.get_rng_state().clone()
    shared_cuda_rng = [state.clone() for state in torch.cuda.get_rng_state_all()]
    shared_rng_hashes = {"python": hashlib.sha256(repr(shared_python_rng).encode()).hexdigest(),
        "numpy": _numpy_rng_hash(shared_numpy_rng), "torch_cpu": _hash_array(shared_cpu_rng.numpy()),
        "torch_cuda": [_hash_array(state.cpu().numpy()) for state in shared_cuda_rng]}
    np.savez_compressed(output / "rng_states.npz", torch_cpu=shared_cpu_rng.numpy(),
        numpy_state=shared_numpy_rng[1], **{f"torch_cuda_{i}":state.cpu().numpy() for i,state in enumerate(shared_cuda_rng)})
    condition_hash = _hash_array(condition.float().cpu().numpy())
    history_hash = _hash_array(history.float().cpu().numpy())
    if condition_hash != _hash_array(cached["condition_latents"]) or history_hash != _hash_array(cached["history_latents"]):
        raise RuntimeError("Cached conditioning changed when restored to the model dtype")
    results, arrays_by_call = [], {}
    for call_name, kind, action_name, noise_label in CALLS:
        folder = output / call_name; folder.mkdir(exist_ok=False)
        raw_noise = noises[noise_label]
        random.setstate(shared_python_rng); np.random.set_state(shared_numpy_rng)
        torch.set_rng_state(shared_cpu_rng); torch.cuda.set_rng_state_all(shared_cuda_rng)
        call_generator = torch.Generator(device=agent.device).manual_seed(seed_a + 200003)
        call_generator_before = _hash_array(call_generator.get_state().cpu().numpy())
        raw_hash_before = _hash_array(raw_noise.float().cpu().numpy())
        original_call = replay_module.CtrlWorldDiffusionPipeline.__call__
        original_prepare = pipeline.prepare_latents
        original_step = pipeline.scheduler.step
        counters = {"unet":0, "solver":0}; trace = []; captured = {}
        def capture_prepare(*args, **kwargs):
            prepared = original_prepare(*args, **kwargs)
            captured["scaled_noise"] = prepared.detach().clone()
            expected = raw_noise * pipeline.scheduler.init_noise_sigma
            if not torch.equal(prepared, expected): raise RuntimeError("Initial noise was not scaled exactly once")
            captured["sigmas"] = pipeline.scheduler.sigmas.detach().float().cpu().tolist()
            return prepared
        def counted_step(*args, **kwargs):
            before = pipeline.scheduler.step_index
            result = original_step(*args, **kwargs)
            after = pipeline.scheduler.step_index
            trace.append({"before":before, "after":after})
            counters["solver"] += 1
            return result
        def timed_injected_call(*args, **kwargs):
            if "latents" in kwargs and not torch.equal(kwargs["latents"], raw_noise):
                raise RuntimeError("Requested raw noise differs from control noise")
            kwargs["latents"] = raw_noise.clone()
            kwargs["generator"] = call_generator
            torch.cuda.synchronize(); denoise_start = time.perf_counter()
            result = original_call(*args, **kwargs)
            torch.cuda.synchronize(); captured["denoising_seconds"] = time.perf_counter()-denoise_start
            return result
        def count_unet(_module, _args, _result): counters["unet"] += 1
        handle = agent.model.unet.register_forward_hook(count_unet)
        pipeline.prepare_latents = capture_prepare; pipeline.scheduler.step = counted_step
        replay_module.CtrlWorldDiffusionPipeline.__call__ = timed_injected_call
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); call_start = time.perf_counter()
        try:
            with torch.no_grad():
                if kind == "native_reference":
                    _, _, _, latents = agent.forward_wm(controls[action_name], reference_latents,
                        condition, his_cond=history, text=instruction)
                else:
                    latents = _latent_only(agent, replay_module, controls[action_name], condition, history, raw_noise, instruction)
            torch.cuda.synchronize(); sampler_total_seconds = time.perf_counter()-call_start
        finally:
            handle.remove(); pipeline.prepare_latents = original_prepare
            pipeline.scheduler.step = original_step; replay_module.CtrlWorldDiffusionPipeline.__call__ = original_call
        rng_after_sampling = {"python": hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
            "numpy": _numpy_rng_hash(np.random.get_state()), "torch_cpu": _hash_array(torch.get_rng_state().numpy()),
            "torch_cuda": [_hash_array(state.cpu().numpy()) for state in torch.cuda.get_rng_state_all()]}
        if _hash_array(condition.float().cpu().numpy()) != condition_hash or _hash_array(history.float().cpu().numpy()) != history_hash:
            raise RuntimeError("A sampler call modified cached observation/history")
        if trace != [{"before":i,"after":i+1} for i in range(50)] or counters != {"unet":50,"solver":50}:
            raise RuntimeError("Scheduler did not reset and advance exactly once per timestep")
        if _hash_array(raw_noise.float().cpu().numpy()) != raw_hash_before:
            raise RuntimeError("Raw noise was mutated")
        torch.cuda.synchronize(); decode_start = time.perf_counter()
        decoded = decode_views(pipeline.vae, latents, "sequence_safe", 5)
        torch.cuda.synchronize(); decode_seconds = time.perf_counter()-decode_start
        latent_array = latents.detach().float().cpu().numpy()
        raw_decoded = decoded.float().cpu().numpy()
        if not np.isfinite(latent_array).all() or not np.isfinite(raw_decoded).all(): raise FloatingPointError("Nonfinite paired output")
        float01 = np.clip(raw_decoded/2+.5,0,1)
        display = (float01.transpose(0,1,3,4,2)*255).astype(np.uint8)
        np.savez_compressed(folder / "arrays.npz", output_latents=latent_array,
            sequence_safe_raw_vae=raw_decoded, generated_float01=float01,
            initial_scaled_noise=captured["scaled_noise"].float().cpu().numpy())
        for view in range(3):
            path = folder / f"view{view}.mp4"
            mediapy.write_video(path, display[view], fps=5)
            check = mediapy.read_video(path)
            if check.shape != (5,192,320,3) or not np.isfinite(check).all(): raise RuntimeError("Invalid paired display video")
        record = {"call_id":call_name, "call_path":kind, "action":action_name, "noise":noise_label,
            "raw_noise_sha256_float32":raw_hash_before,
            "global_rng_before_hashes":shared_rng_hashes, "global_rng_after_sampling_hashes":rng_after_sampling,
            "global_rng_unchanged_during_sampling":rng_after_sampling == shared_rng_hashes,
            "pipeline_generator_seed":seed_a + 200003,
            "pipeline_generator_before_hash":call_generator_before,
            "pipeline_generator_after_hash":_hash_array(call_generator.get_state().cpu().numpy()),
            "actual_condition_unchanged":True, "actual_history_unchanged":True,
            "condition_sha256_float32":_hash_array(cached["condition_latents"]),
            "history_sha256_float32":_hash_array(cached["history_latents"]),
            "denoising_seconds":captured["denoising_seconds"], "sampler_total_seconds":sampler_total_seconds,
            "sequence_safe_decode_seconds":decode_seconds,
            "sampler_timing_note":"Native reference includes unused legacy reference/generated decoding; latent adapter does not. denoising_seconds measures the full latent pipeline call, including setup, loop and hooks; it is not U-Net-only kernel time.",
            "peak_allocated_bytes":torch.cuda.max_memory_allocated(), "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
            "process_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "denoiser_evaluations":counters["unet"], "solver_advances":counters["solver"],
            "sequence_safe_decoder_evaluations":3, "unused_legacy_decoder_evaluations":6 if kind=="native_reference" else 0,
            "scheduler_step_trace":trace, "sigmas":captured["sigmas"], "review_status":"unreviewed"}
        atomic_json(folder / "metrics.json", record); results.append(record)
        arrays_by_call[call_name] = {"latent":latent_array, "video":float01}
        del latents, decoded, captured
    atol, rtol = float(config.get("latent_atol",1e-5)), float(config.get("latent_rtol",1e-5))
    checks = {}
    for name, first, second in (
        ("native_vs_adapter", "native_replay_A", "paired_replay_A"),
        ("branch_swap_hold", "paired_hold_A", "swapped_hold_A"),
        ("branch_swap_replay_and_same_action", "paired_replay_A", "swapped_replay_A"),
    ):
        checks[name] = {"first":first,"second":second,
            "latents":compare_arrays(arrays_by_call[first]["latent"],arrays_by_call[second]["latent"],atol,rtol),
            "sequence_safe_pixels":compare_arrays(arrays_by_call[first]["video"],arrays_by_call[second]["video"],atol,rtol)}
    after_hash = frozen_state_digest(agent.model)
    if before_hash != after_hash: raise RuntimeError("Frozen model state changed")
    if not all(item["latents"]["within_tolerance"] and item["sequence_safe_pixels"]["within_tolerance"] for item in checks.values()):
        atomic_json(output / "failed_equivalence_checks.json", checks)
        raise RuntimeError("Paired control equivalence failed; evidence retained")
    differences = []
    replay_video = arrays_by_call["paired_replay_A"]["video"]
    for coupling, hold_call in (("shared", "paired_hold_A"),("independent", "independent_hold_B")):
        hold_video = arrays_by_call[hold_call]["video"]
        for view in range(3):
            for slot in range(1,5):
                differences.append({"noise_coupling":coupling, "view_index":view,"slot":slot,
                    "full_image_l1_float01":float(np.abs(replay_video[view,slot]-hold_video[view,slot]).mean()),
                    "interpretation":"descriptive whole-image difference; not action adherence or background stability"})
    atomic_json(output / "descriptive_differences.json", {"rows":differences,"future_slots":[1,2,3,4]})
    artifacts=[]
    for path in sorted(output.rglob("*")):
        if path.is_file() and (path.parent.name in {c[0] for c in CALLS} or path.name in {"paired_inputs.npz","rng_states.npz","descriptive_differences.json"}):
            if path.stat().st_size<=0: raise RuntimeError("Empty paired artifact")
            artifacts.append({"path":str(path.relative_to(output)),"bytes":path.stat().st_size,"sha256":_hash_file(path)})
    result={"status":"completed", "experiment_kind":"paired_unguided_diagnostic",
        "parent_native_run":str(parent),"parent_run_id":parent_record["run_id"],
        "parent_arrays_sha256":_hash_file(source_arrays),"parent_g0_gate_record":gates,
        "upstream_revision":UPSTREAM_REVISION,"episode_id":"899","start_idx":8,"unique_cases":1,
        "physical_scene_count":None,"physical_scene_count_reason":"Processed examples lack physical setup identity",
        "instruction":instruction,"parent_instruction":parent_metrics["runs"][0]["instruction"],
        "instruction_change":"Fixed neutral text replaces native task instruction for every diagnostic control",
        "conditioning_reencoded":False,"reference_only_reencoded":True,
        "reference_encoding_seconds":reference_encoding_seconds,"reference_encoding_seed":seed_a+100003,
        "reference_encoding_note":"Factual original frames encoded with separate RNG solely for discarded original-forward reference panel; never used for conditioning or guidance",
        "seeds":{"A":seed_a,"B":seed_b},"raw_noise_implementation":"diffusers.randn_tensor with independent explicitly seeded CUDA torch.Generator instances; cloned unscaled tensors",
        "future_slots":[1,2,3,4],"decoder_policy":"sequence_safe","guidance_enabled":False,
        "camera_order":parent_metrics["camera_order"],
        "noninitial_rng_policy":"Restore identical Python/NumPy/Torch CPU/all-CUDA RNG states before each call; supply a same-seeded dedicated pipeline generator. Initial A/B generators are separate.",
        "noninitial_rng_audit":"Latent conditioning bypasses RGB augmentation draw (pipeline lines389-409); explicit latents bypass prepare noise draw; installed Euler scheduler draws only for gamma>0 and native s_churn=0. Model training forward is unused.",
        "shared_python_rng_state":shared_python_rng,
        "shared_numpy_rng_details":{"algorithm":shared_numpy_rng[0],"position":shared_numpy_rng[2],"has_gauss":shared_numpy_rng[3],"cached_gaussian":shared_numpy_rng[4]},
        "shared_rng_hashes":shared_rng_hashes,
        "mask_metrics_enabled":False,"action_metrics_enabled":False,"review_status":"unreviewed",
        "effective_replay_hold_max_abs_difference":effective_difference,
        "model_loading_seconds":loading_seconds,"gpu":torch.cuda.get_device_name(),
        "torch":torch.__version__,"torch_cuda":torch.version.cuda,"precision":str(agent.dtype),
        "slurm_job_id":os.environ["SLURM_JOB_ID"],"scheduler_config":dict(pipeline.scheduler.config),
        "frozen_state_sha256":before_hash,"frozen_state_unchanged":True,
        "cudnn_benchmark":torch.backends.cudnn.benchmark,"deterministic_algorithms":torch.are_deterministic_algorithms_enabled(),
        "calls":results,"equivalence_checks":checks,"descriptive_differences":differences,"artifacts":artifacts}
    atomic_json(output / "paired_metrics.json",result)
    validate_paired_artifacts(output)
    return result


def validate_paired_artifacts(output_dir: str | Path) -> dict:
    import numpy as np
    from causal_guidance.backbone.ctrl_world_adapter import UPSTREAM_REVISION
    root=Path(output_dir).resolve()
    metadata=json.loads((root/"paired_metrics.json").read_text())
    if metadata.get("status")!="completed" or metadata.get("experiment_kind")!="paired_unguided_diagnostic":
        raise ValueError("Invalid paired completion metadata")
    if metadata.get("upstream_revision")!=UPSTREAM_REVISION:
        raise ValueError("Paired result uses an unexpected upstream revision")
    if not metadata.get("frozen_state_unchanged") or metadata.get("guidance_enabled") is not False:
        raise ValueError("Frozen unguided diagnostic contract violated")
    if metadata.get("instruction")!=NEUTRAL_INSTRUCTION or metadata.get("decoder_policy")!="sequence_safe":
        raise ValueError("Paired conditioning/decoding contract changed")
    paths=set()
    for artifact in metadata.get("artifacts",[]):
        path=(root/artifact["path"]).resolve()
        if root not in path.parents or path in paths: raise ValueError("Invalid paired artifact path")
        paths.add(path)
        if not path.is_file() or path.stat().st_size!=artifact["bytes"] or artifact["bytes"]<=0 or _hash_file(path)!=artifact["sha256"]:
            raise ValueError("Missing, truncated or changed paired artifact: "+str(path))
    expected={root/"paired_inputs.npz",root/"rng_states.npz",root/"descriptive_differences.json"}
    for call,_,_,_ in CALLS:
        expected.update(root/call/name for name in ("arrays.npz","metrics.json","view0.mp4","view1.mp4","view2.mp4"))
    if not expected.issubset(paths): raise ValueError("Required paired artifacts omitted")
    if [r.get("call_id") for r in metadata.get("calls",[])] != [c[0] for c in CALLS]:
        raise ValueError("Six-call control sequence missing or changed")
    expected_noise_hashes={}
    with np.load(root/"paired_inputs.npz",allow_pickle=False) as inputs:
        for key in inputs.files:
            if not np.isfinite(inputs[key]).all(): raise ValueError("Nonfinite paired input")
        if not np.array_equal(inputs["frame_indices"],np.arange(8,13)): raise ValueError("Paired frame alignment changed")
        expected_noise_hashes={label:_hash_array(inputs["raw_noise_"+label]) for label in ("A","B")}
        if np.array_equal(inputs["raw_noise_A"],inputs["raw_noise_B"]): raise ValueError("Independent noises are identical")
        if not np.array_equal(inputs["hold_requested_poses"][6:],np.repeat(inputs["replay_requested_poses"][6:7],5,axis=0)):
            raise ValueError("Hold action is not the repeated current absolute pose")
    saved_outputs={}
    for call,_,_,noise_label in CALLS:
        with np.load(root/call/"arrays.npz",allow_pickle=False) as arrays:
            for key in arrays.files:
                if not np.isfinite(arrays[key]).all(): raise ValueError("Nonfinite paired output")
            if arrays["output_latents"].shape!=(3,5,4,24,40) or arrays["sequence_safe_raw_vae"].shape!=(3,5,3,192,320):
                raise ValueError("Unexpected paired output shape")
            if arrays["generated_float01"].shape!=(3,5,3,192,320): raise ValueError("Unexpected display-float shape")
            if not np.array_equal(arrays["generated_float01"],np.clip(arrays["sequence_safe_raw_vae"]/2+.5,0,1)):
                raise ValueError("Saved float video does not match the raw decoder output")
            saved_outputs[call]={"latents":arrays["output_latents"],"sequence_safe_pixels":arrays["generated_float01"]}
        record=json.loads((root/call/"metrics.json").read_text())
        if record.get("raw_noise_sha256_float32")!=expected_noise_hashes[noise_label]:
            raise ValueError("Saved noise hash does not match the declared control")
        if record.get("global_rng_before_hashes") != metadata["shared_rng_hashes"] or not record.get("actual_condition_unchanged") or not record.get("actual_history_unchanged"):
            raise ValueError("Shared randomness or conditioning evidence missing")
        if record.get("solver_advances")!=50 or record.get("denoiser_evaluations")!=50:
            raise ValueError("Wrong native solver/denoiser evaluation count")
        if record.get("scheduler_step_trace")!=[{"before":i,"after":i+1} for i in range(50)]:
            raise ValueError("Scheduler reset/advance trace invalid")
    for check in metadata.get("equivalence_checks",{}).values():
        if not check["latents"]["within_tolerance"] or not check["sequence_safe_pixels"]["within_tolerance"]:
            raise ValueError("Saved paired equivalence failed")
        for key in ("latents","sequence_safe_pixels"):
            observed=compare_arrays(saved_outputs[check["first"]][key],saved_outputs[check["second"]][key],
                check[key]["atol"],check[key]["rtol"])
            if observed!=check[key]: raise ValueError("Saved equivalence metadata differs from output arrays")
    if len(metadata.get("equivalence_checks",{}))!=3: raise ValueError("Missing equivalence checks")
    return metadata
