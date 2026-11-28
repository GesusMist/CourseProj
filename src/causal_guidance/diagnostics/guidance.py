"""Fixed-state VJP diagnostics. No sampling correction or model training occurs."""
from __future__ import annotations

import hashlib
from pathlib import Path


def load_fixed_state(path, expected_sha256, tensor_manifest, selected_view):
    """Load only tensor data from a pinned completed diagnostic snapshot."""
    import torch
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Fixed-state artifact hash changed")
    value = torch.load(path, map_location="cpu", weights_only=True)
    specs = {}
    for branch in range(2):
        for name in ("current_latent", "model_output", "clean"):
            specs[f"branch{branch}_{name}"] = ((1, 5, 4, 72, 40), torch.float32 if name == "clean" else torch.bfloat16)
        specs[f"branch{branch}_decoded_view{selected_view}"] = ((5, 3, 192, 320), torch.float32)
    if not isinstance(value, dict) or set(value) != set(specs) or set(tensor_manifest) != set(specs):
        raise ValueError("Fixed-state tensor keys differ from the native two-branch contract")
    for key, (shape, dtype) in specs.items():
        tensor = value[key]
        if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape or tensor.dtype != dtype:
            raise ValueError("Fixed-state tensor shape/dtype changed: " + key)
        actual = tensor_fingerprint(tensor)
        if any(actual[field] != tensor_manifest[key][field] for field in ("shape", "dtype", "elements", "sha256")):
            raise ValueError("Fixed-state tensor fingerprint changed: " + key)
    return value


def initialize_fixed_scheduler(scheduler, sample, step, expected_sigma):
    """Restore Euler's scale-input index without advancing any solver steps."""
    import torch
    if scheduler.__class__.__name__ != "EulerDiscreteScheduler" or scheduler.step_index is not None:
        raise ValueError("A fresh audited Euler scheduler is required")
    if not isinstance(step, int) or not 0 <= step < len(scheduler.timesteps):
        raise ValueError("Invalid fixed-state scheduler step")
    if float(scheduler.sigmas[step]) != float(expected_sigma):
        raise ValueError("Fixed-state sigma differs from the loaded schedule")
    before = sample.detach().clone()
    scheduler.set_begin_index(step)
    scaled = scheduler.scale_model_input(sample, scheduler.timesteps[step])
    if scheduler.step_index != step or not torch.equal(sample, before) or not torch.isfinite(scaled).all():
        raise RuntimeError("Fixed-state scheduler initialization failed")
    return {"begin_index": scheduler.begin_index, "step_index": scheduler.step_index,
            "solver_advances": 0, "sigma": float(scheduler.sigmas[step])}


def tensor_fingerprint(value):
    """Hash native tensor bytes, retaining BF16 dtype rather than converting it."""
    import torch
    value = value.detach().cpu().contiguous()
    if not torch.isfinite(value).all():
        raise FloatingPointError("Diagnostic tensor is nonfinite")
    metadata = {"shape": list(value.shape), "dtype": str(value.dtype), "elements": value.numel()}
    content = value.reshape(-1).view(torch.uint8).numpy().tobytes()
    metadata["sha256"] = hashlib.sha256(str(value.shape).encode() + str(value.dtype).encode() + content).hexdigest()
    metadata["rms"] = float(value.double().square().mean().sqrt())
    return metadata


def tensor_comparison(first, second):
    import torch
    if first.shape != second.shape:
        raise ValueError("Comparison shapes differ")
    a, b = first.detach().cpu().double(), second.detach().cpu().double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise FloatingPointError("Comparison tensors must be finite")
    difference = b - a
    norm = float(a.norm())
    return {"exact_equal": first.dtype == second.dtype and torch.equal(a, b),
            "max_abs": float(difference.abs().max()),
            "rms_difference": float(difference.square().mean().sqrt()),
            "relative_l2": float(difference.norm()) / norm if norm else None,
            "fraction_different": float((a != b).double().mean())}


def gradient_geometry(anchor, pair):
    import torch
    if anchor.shape != pair.shape:
        raise ValueError("Gradient shapes differ")
    a, p = anchor.detach().cpu().double().flatten(), pair.detach().cpu().double().flatten()
    if not torch.isfinite(a).all() or not torch.isfinite(p).all():
        raise FloatingPointError("Gradient geometry requires finite values")
    na, np = float(a.norm()), float(p.norm())
    both = (a != 0) & (p != 0)
    return {"anchor_l2": na, "pair_l2": np,
            "cosine": float(torch.dot(a, p)) / (na * np) if na and np else None,
            "opposite_sign_fraction_all": float((a * p < 0).double().mean()),
            "opposite_sign_fraction_joint_nonzero": float((a[both] * p[both] < 0).double().mean()) if bool(both.any()) else None,
            "joint_nonzero_fraction": float(both.double().mean())}


def decoder_vjp(decode, clean, cotangents):
    """Repeat a decoder derivative using fixed, saved output cotangents."""
    import torch
    with torch.enable_grad():
        leaf = clean.detach().clone().requires_grad_(True)
        videos = decode(leaf)
        if set(videos) != set(cotangents):
            raise ValueError("Decoded views and fixed cotangents differ")
        views = sorted(videos)
        gradient, = torch.autograd.grad(tuple(videos[v] for v in views), leaf,
            grad_outputs=tuple(cotangents[v].detach() for v in views), retain_graph=False, create_graph=False)
    return gradient.detach(), {v: value.detach() for v, value in videos.items()}


def denoiser_vjp(model_forward, sample, clean_gradient, sigma, prediction_type="v_prediction"):
    """Expose the same direct/model accumulation used by the historical sampler."""
    import torch
    from causal_guidance.sampling.scheduler_adapter import euler_clean_coefficients
    a, b = euler_clean_coefficients(sigma, prediction_type)
    direct = (a * clean_gradient).to(sample.dtype)
    with torch.enable_grad():
        leaf = sample.detach().clone().requires_grad_(True)
        output = model_forward(leaf)
        model_gradient, = torch.autograd.grad(output.float(), leaf,
            grad_outputs=b * clean_gradient, retain_graph=False, create_graph=False)
    return {"direct_gradient": direct.detach(), "model_gradient": model_gradient.detach(),
            "latent_gradient": (direct + model_gradient).float().detach(),
            "model_output": output.detach()}


def loss_cotangents(videos, initial, masks, branch, objective):
    """Separate loss algebra from decoder backward, including a zero-pair path."""
    import torch
    from causal_guidance.sampling.guided import _loss_terms
    if objective not in ("anchor", "pair", "combined", "zero_pair"):
        raise ValueError("Unknown diagnostic objective")
    with torch.enable_grad():
        own = {v: value.detach().clone().requires_grad_(True) for v, value in videos[branch].items()}
        pair = [dict(v) for v in videos]
        pair[branch] = own
        terms = _loss_terms(pair[0], pair[1], initial, masks, 1., 0. if objective == "zero_pair" else 1.)
        loss = terms["total"] if objective in ("combined", "zero_pair") else terms[objective]
        views = sorted(own)
        gradients = torch.autograd.grad(loss, tuple(own[v] for v in views))
    return {v: g.detach() for v, g in zip(views, gradients)}, float(loss.detach())
