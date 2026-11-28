"""Validation of fixed binary masks; no generated-output masks are constructed."""
import math


def validate_mask(mask, image_size_hw=None, minimum_coverage=0.01):
    """Return fixed FP32 HxW mask and coverage; reject empty/negligible masks.

    Coverage is a project-configured criterion, not a calibrated scientific
    threshold. Camera identity and human review must be checked separately.
    """
    import torch
    if not math.isfinite(minimum_coverage) or not 0 < minimum_coverage <= 1:
        raise ValueError("minimum_coverage must lie in (0, 1]")
    if mask.ndim != 2 or mask.numel() == 0:
        raise ValueError("mask must be a nonempty HxW tensor")
    if image_size_hw is not None and tuple(mask.shape) != tuple(image_size_hw):
        raise ValueError("mask and image resolution differ")
    if mask.requires_grad:
        raise ValueError("mask must be fixed and detached")
    if not torch.isfinite(mask).all() or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("mask must be finite and binary")
    fixed = mask.to(dtype=torch.float32)
    coverage = fixed.mean()
    if coverage < minimum_coverage:
        raise ValueError("mask has insufficient background coverage")
    return fixed, coverage
