"""Thin, lazy-loading adapter around the pinned official Ctrl-World replay path.

Upstream: Robert-gyj/Ctrl-World, MIT, copyright 2025 Tsinghua University.
No upstream files are modified. This module performs no training.
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
import subprocess
import sys

UPSTREAM_REVISION = "99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d"


def verify_upstream(path: str | Path) -> Path:
    root = Path(path).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != UPSTREAM_REVISION:
        raise ValueError(f"Upstream revision mismatch: {revision}")
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if dirty:
        raise ValueError("Native reproduction requires an unmodified upstream checkout")
    return root


def load_native_agent(config: dict):
    """Return the official replay agent and module; only paths/settings are overridden."""
    import torch

    root = verify_upstream(config["upstream_path"])
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    upstream_config = importlib.import_module("config")
    if Path(upstream_config.__file__).resolve() != root / "config.py":
        raise RuntimeError("An unrelated Python module named config shadows upstream")
    replay = importlib.import_module("scripts.rollout_replay_traj")
    args = upstream_config.wm_args(task_type="replay")
    args.svd_model_path = str(Path(config["svd_model_path"]).resolve())
    args.clip_model_path = str(Path(config["clip_model_path"]).resolve())
    args.ckpt_path = str(Path(config["checkpoint_path"]).resolve())
    args.val_dataset_dir = str(root / "dataset_example/droid_subset")
    args.data_stat_path = str(root / "dataset_meta_info/droid/stat.json")
    args.num_inference_steps = int(config.get("steps", 50))
    if args.num_inference_steps != 50:
        raise ValueError("The initial native reproduction uses the upstream 50-step default")
    agent = replay.agent(args)
    # Upstream sets U-Net/action encoder trainable; eval alone is insufficient.
    agent.model.eval().requires_grad_(False)
    for component in agent.model.pipeline.components.values():
        if isinstance(component, torch.nn.Module):
            component.eval().requires_grad_(False)
    if any(p.requires_grad for p in agent.model.parameters()):
        raise RuntimeError("At least one parameter is still trainable")
    return agent, replay


def frozen_state_digest(model) -> str:
    """Hash every parameter/buffer in bounded CPU chunks, also checking gradients."""
    import torch

    digest = hashlib.sha256()
    for kind, entries in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in entries:
            if kind == "parameter" and (tensor.requires_grad or tensor.grad is not None):
                raise RuntimeError(f"Nonfrozen parameter or accumulated gradient: {name}")
            digest.update(f"{kind}:{name}:{tuple(tensor.shape)}:{tensor.dtype}".encode())
            flat = tensor.detach().reshape(-1)
            for start in range(0, flat.numel(), 4_000_000):
                cpu_chunk = flat[start:start + 4_000_000].to("cpu").contiguous()
                digest.update(cpu_chunk.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def decode_views(vae, latents, policy: str, chunk_size: int = 7):
    """Decode [view,time,channel,height,width], preserving native or safe boundaries.

    Returns raw VAE output, before display range conversion/clamping. The legacy
    path intentionally retains the upstream camera-boundary issue for diagnosis.
    """
    import torch

    if latents.ndim != 5 or latents.shape[0] != 3:
        raise ValueError("Expected three views in [view,time,channel,height,width]")
    if policy not in {"legacy_upstream", "sequence_safe"}:
        raise ValueError(f"Unknown decoding policy: {policy}")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    views, frames = latents.shape[:2]
    if policy == "legacy_upstream":
        sequences = [latents.flatten(0, 1)]
    else:
        sequences = list(latents.unbind(0))
    outputs = []
    with torch.no_grad():
        for sequence in sequences:
            for begin in range(0, len(sequence), chunk_size):
                chunk = sequence[begin:begin + chunk_size] / vae.config.scaling_factor
                outputs.append(vae.decode(chunk, num_frames=len(chunk)).sample)
    result = torch.cat(outputs, dim=0).reshape(views, frames, 3, *outputs[0].shape[-2:])
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite decoded video")
    return result


def validate_native_artifacts(output_dir: str | Path) -> dict:
    """Reject missing, changed, incomplete or nonfinite saved native artifacts.

    Hash checks revalidate the exact MP4s decoded on first completion. Array
    contents are re-opened independently; a metadata success label is insufficient.
    """
    import json
    import numpy as np

    root = Path(output_dir).resolve()
    metadata = json.loads((root / "native_metrics.json").read_text())
    if metadata.get("status") != "completed" or metadata.get("experiment_kind") != "native_reproduction_smoke":
        raise ValueError("Native completion metadata is missing or invalid")
    if metadata.get("upstream_revision") != UPSTREAM_REVISION:
        raise ValueError("Saved native result has an unexpected upstream revision")
    repeats = metadata.get("repeats", 0)
    if repeats < 2 or len(metadata.get("runs", [])) != repeats:
        raise ValueError("Native result lacks repeated-seed evidence")
    if not metadata.get("frozen_state_unchanged"):
        raise ValueError("Frozen-state verification is missing")
    paths = set()
    for artifact in metadata.get("artifacts", []):
        path = (root / artifact["path"]).resolve()
        if root not in path.parents or str(path) in paths:
            raise ValueError("Invalid or duplicate artifact path")
        paths.add(str(path))
        if not path.is_file() or path.stat().st_size != artifact["bytes"] or artifact["bytes"] <= 0:
            raise ValueError(f"Missing or truncated artifact: {path}")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != artifact["sha256"]:
            raise ValueError(f"Artifact checksum changed: {path}")
    for repeat in range(repeats):
        folder = root / f"repeat_{repeat:02d}"
        expected = {"native_arrays.npz", "decoder_diagnostic.npz", "metrics.json", "legacy_mosaic.mp4"}
        expected.update(f"generated_legacy_view{i}.mp4" for i in range(3))
        expected.update(f"diagnostic_sequence_safe_view{i}.mp4" for i in range(3))
        if any(str((folder / name).resolve()) not in paths for name in expected):
            raise ValueError("Completion record omits a required native artifact")
        with np.load(folder / "native_arrays.npz", allow_pickle=False) as arrays:
            for key in arrays.files:
                if not np.isfinite(arrays[key]).all():
                    raise ValueError(f"Nonfinite native array: {key}")
            for key in ("generated_uint8", "reference_original_uint8", "reference_vae_uint8"):
                if arrays[key].shape != (3, 5, 192, 320, 3) or arrays[key].dtype != np.uint8:
                    raise ValueError(f"Unexpected video array shape or dtype: {key}")
            if arrays["output_latents"].shape != (3, 5, 4, 24, 40):
                raise ValueError("Unexpected native latent layout")
            if not np.array_equal(arrays["frame_indices"], np.arange(8, 13)):
                raise ValueError("Native frame alignment changed")
        with np.load(folder / "decoder_diagnostic.npz", allow_pickle=False) as arrays:
            for key in ("legacy_raw_vae", "sequence_safe_raw_vae"):
                if arrays[key].shape != (3, 5, 3, 192, 320) or not np.isfinite(arrays[key]).all():
                    raise ValueError("Invalid decoder diagnostic array")
    return metadata
