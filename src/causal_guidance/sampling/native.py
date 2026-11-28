"""Native G0 smoke experiment; no paired guidance or learned updates.

The original replay agent performs sampling and legacy decoding. Additional
sequence-safe decoding is an explicitly separate identical-latent diagnostic.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import resource
import shutil
import time


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, value: dict):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def run_native(config: dict, output_dir: str | Path) -> dict:
    """Execute two matched-seed first chunks using official replay defaults.

    Required config keys: upstream_path, svd_model_path, clip_model_path,
    checkpoint_path. Optional: seed=0, episode_id='899', start_idx=8,
    repeats=2, steps=50, latent_atol=1e-5, latent_rtol=1e-5.
    Must run inside a valid Slurm GPU allocation. Returns verified artifact and
    resource metadata, with visual review explicitly outstanding.
    """
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Native GPU inference requires a Slurm allocation")
    import mediapy
    import numpy as np
    import torch
    from causal_guidance.backbone.ctrl_world_adapter import (
        UPSTREAM_REVISION, decode_views, frozen_state_digest, load_native_agent,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU visible inside this allocation")
    if not shutil.which("ffmpeg"):
        try:
            import imageio_ffmpeg
            mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Video export requires ffmpeg or imageio-ffmpeg") from exc
    repeats = int(config.get("repeats", 2))
    if repeats < 2:
        raise ValueError("Native reproduction needs at least two matched-seed repetitions")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "native_metrics.json").exists():
        raise FileExistsError("Refusing to overwrite an existing native result")
    seed = int(config.get("seed", 0))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    started = time.perf_counter()
    agent, replay = load_native_agent(config)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    parameter_count = sum(p.numel() for p in agent.model.parameters())
    audit_start = time.perf_counter()
    before_digest = frozen_state_digest(agent.model)
    initial_hash_seconds = time.perf_counter() - audit_start
    episode = str(config.get("episode_id", "899"))
    start_idx = int(config.get("start_idx", 8))
    if episode != "899" or start_idx != 8:
        raise ValueError("Initial smoke protocol is pinned to official replay 899, start index 8")
    records = []
    baseline_latents = None
    baseline_pixels = None
    for repeat in range(repeats):
        folder = output_dir / f"repeat_{repeat:02d}"
        folder.mkdir(exist_ok=False)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        enc_start = time.perf_counter()
        # Preserve original first-chunk RNG draws: original replay loads/encodes
        # pred_step*interact_num+8 slots (68), including the future references.
        # Only observation 0 is used as conditioning; reference futures are not guidance.
        eef, joints, raw_videos, video_latents, instruction = agent.get_traj_info(
            episode, start_idx=start_idx,
            steps=int(agent.args.pred_step * agent.args.interact_num + 8),
        )
        torch.cuda.synchronize(); encode_seconds = time.perf_counter() - enc_start
        first_latent = torch.cat([v[0] for v in video_latents], dim=1).unsqueeze(0)
        history = first_latent.unsqueeze(1).repeat(1, agent.args.num_history, 1, 1, 1)
        poses = np.concatenate([np.repeat(eef[0:1], agent.args.num_history, axis=0), eef[:5]], axis=0)
        effective = agent.normalize_bound(poses, agent.state_p01, agent.state_p99)
        truth_latents = [v[:5] for v in video_latents]
        pipeline = agent.model.pipeline
        original_prepare = pipeline.prepare_latents
        original_call = replay.CtrlWorldDiffusionPipeline.__call__
        captured = {}
        def capture_prepare(*args, **kwargs):
            initial = original_prepare(*args, **kwargs)
            captured["initial_scaled_latents"] = initial.detach().clone()
            return initial
        def timed_call(*args, **kwargs):
            torch.cuda.synchronize(); denoise_start = time.perf_counter()
            value = original_call(*args, **kwargs)
            torch.cuda.synchronize()
            captured["denoising_seconds"] = time.perf_counter() - denoise_start
            return value
        counter = {"unet": 0}
        def count_unet(_module, _inputs, _output):
            counter["unet"] += 1
        handle = agent.model.unet.register_forward_hook(count_unet)
        pipeline.prepare_latents = capture_prepare
        replay.CtrlWorldDiffusionPipeline.__call__ = timed_call
        try:
            torch.cuda.synchronize(); forward_start = time.perf_counter()
            with torch.no_grad():
                mosaic, reconstructed, generated, latents = agent.forward_wm(
                    poses, truth_latents, first_latent, his_cond=history, text=instruction,
                )
            torch.cuda.synchronize()
            forward_seconds = time.perf_counter() - forward_start
        finally:
            handle.remove()
            pipeline.prepare_latents = original_prepare
            replay.CtrlWorldDiffusionPipeline.__call__ = original_call
        generation_peak_allocated = torch.cuda.max_memory_allocated()
        generation_peak_reserved = torch.cuda.max_memory_reserved()
        if not torch.isfinite(latents).all() or generated.shape != (3, 5, 192, 320, 3):
            raise FloatingPointError("Native output has unexpected shape or nonfinite latents")
        latent_array = latents.detach().float().cpu().numpy()
        initial_array = captured["initial_scaled_latents"].float().cpu().numpy()
        cond_array = first_latent.detach().float().cpu().numpy()
        original = np.stack([v[:5] for v in raw_videos])
        np.savez_compressed(folder / "native_arrays.npz", generated_uint8=generated,
            reference_original_uint8=original, reference_vae_uint8=reconstructed,
            output_latents=latent_array, condition_latents=cond_array,
            initial_scaled_latents=initial_array, history_latents=history.float().cpu().numpy(),
            requested_poses=poses, effective_normalized_poses=effective,
            frame_indices=np.arange(start_idx, start_idx + 5),
            source_frame_indices=np.arange(start_idx, start_idx + 5) * 3,
            nominal_relative_seconds=np.arange(5) / 5.0)
        for view in range(3):
            mediapy.write_video(folder / f"generated_legacy_view{view}.mp4", generated[view], fps=5)
        mediapy.write_video(folder / "legacy_mosaic.mp4", mosaic, fps=4)
        # Diagnostic is timed separately, never attributed to guidance.
        torch.cuda.synchronize(); decode_start = time.perf_counter()
        legacy = decode_views(pipeline.vae, latents, "legacy_upstream", 7)
        safe = decode_views(pipeline.vae, latents, "sequence_safe", 5)
        torch.cuda.synchronize(); diagnostic_seconds = time.perf_counter() - decode_start
        legacy_display = ((legacy / 2 + 0.5).clamp(0, 1) * 255).float().cpu().numpy().transpose(0,1,3,4,2).astype(np.uint8)
        if not np.array_equal(legacy_display, generated):
            raise RuntimeError("Independent legacy re-decode differs from original replay output")
        np.savez_compressed(folder / "decoder_diagnostic.npz",
            legacy_raw_vae=legacy.float().cpu().numpy(), sequence_safe_raw_vae=safe.float().cpu().numpy())
        safe_display = ((safe / 2 + 0.5).clamp(0, 1) * 255).float().cpu().numpy().transpose(0,1,3,4,2).astype(np.uint8)
        for view in range(3):
            mediapy.write_video(folder / f"diagnostic_sequence_safe_view{view}.mp4", safe_display[view], fps=5)
        if baseline_latents is None:
            baseline_latents, baseline_pixels = latent_array.copy(), generated.copy()
        latent_max_abs = float(np.abs(latent_array - baseline_latents).max())
        pixel_max_abs = int(np.abs(generated.astype(np.int16) - baseline_pixels.astype(np.int16)).max())
        same_seed_match = bool(np.allclose(latent_array, baseline_latents,
            atol=float(config.get("latent_atol", 1e-5)), rtol=float(config.get("latent_rtol", 1e-5))))
        record = {
            "repeat": repeat, "seed": seed, "encoding_seconds": encode_seconds,
            "native_forward_total_seconds": forward_seconds,
            "denoising_seconds": captured["denoising_seconds"],
            "decoder_diagnostic_seconds": diagnostic_seconds,
            "generation_peak_allocated_bytes": generation_peak_allocated,
            "generation_peak_reserved_bytes": generation_peak_reserved,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "denoiser_evaluations": counter["unet"], "native_decoder_evaluations": 6,
            "diagnostic_decoder_evaluations": 6,
            "initial_scaled_latents_sha256_float32": hashlib.sha256(initial_array.tobytes()).hexdigest(),
            "condition_latents_sha256_float32": hashlib.sha256(cond_array.tobytes()).hexdigest(),
            "same_seed_latent_max_abs": latent_max_abs, "same_seed_pixels_max_abs": pixel_max_abs,
            "same_seed_latents_match": same_seed_match,
            "decoder_only_raw_mean_abs_difference": float((safe.float() - legacy.float()).abs().mean().item()),
            "decoder_only_raw_max_abs_difference": float((safe.float() - legacy.float()).abs().max().item()),
            "instruction": instruction, "review_status": "unreviewed",
        }
        _atomic_json(folder / "metrics.json", record)
        records.append(record)
        del raw_videos, video_latents, truth_latents, first_latent, history, latents, legacy, safe, captured
    after_digest = frozen_state_digest(agent.model)
    if before_digest != after_digest:
        raise RuntimeError("Frozen model state changed during native reproduction")
    if not all(r["same_seed_latents_match"] for r in records):
        raise RuntimeError("Same-seed native reproducibility tolerance failed")
    artifacts = []
    for path in sorted(output_dir.glob("repeat_*/*")):
        if path.is_file():
            if path.stat().st_size == 0:
                raise RuntimeError(f"Empty artifact: {path}")
            if path.suffix == ".mp4":
                # Decode every exported MP4 to reject truncated/header-only files.
                decoded = mediapy.read_video(path)
                if len(decoded) != 5 or not np.isfinite(decoded).all():
                    raise RuntimeError(f"Invalid exported MP4: {path}")
            artifacts.append({"path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size, "sha256": _sha256(path)})
    result = {
        "status": "completed", "experiment_kind": "native_reproduction_smoke",
        "gate_g0": "awaiting_visual_review", "review_status": "unreviewed",
        "upstream_revision": UPSTREAM_REVISION, "episode_id": episode, "start_idx": start_idx,
        "unique_cases": 1, "physical_scene_count": None,
        "physical_scene_count_reason": "Scene/setup identity is absent from processed example metadata",
        "seeds": [seed], "repeats": repeats, "prediction_slots": 5,
        "future_metric_slots": [1, 2, 3, 4], "nominal_sampling_interval_seconds": 0.2,
        "timestamp_evidence": "source preprocessing plus MP4; absolute acquisition timestamps unavailable",
        "camera_order": ["exterior_1_left", "exterior_2_left", "wrist_left"],
        "camera_identity_evidence": "upstream extract_latent.py lines 68-71; serials unverified",
        "decoder_policy": "legacy_upstream", "diagnostic_decoder_policy": "sequence_safe",
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "slurm_job_id": os.environ["SLURM_JOB_ID"], "precision": str(agent.dtype),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "scheduler_config": dict(agent.model.pipeline.scheduler.config),
        "initial_noise_sigma": float(agent.model.pipeline.scheduler.init_noise_sigma),
        "model_loading_seconds": load_seconds, "initial_state_hash_seconds": initial_hash_seconds,
        "frozen_parameter_count": parameter_count, "frozen_state_sha256": before_digest,
        "frozen_state_unchanged": True, "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "reproducibility_atol": float(config.get("latent_atol",1e-5)),
        "reproducibility_rtol": float(config.get("latent_rtol",1e-5)),
        "warmup_policy": "No discarded warmup; first and second repeat timings reported separately",
        "runs": records, "artifacts": artifacts,
    }
    _atomic_json(output_dir / "native_metrics.json", result)
    from causal_guidance.backbone.ctrl_world_adapter import validate_native_artifacts
    validate_native_artifacts(output_dir)
    return result
