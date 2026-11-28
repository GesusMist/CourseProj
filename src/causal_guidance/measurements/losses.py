"""Differentiable normalized objectives, not an integrated model guidance path."""
import math
from .masks import validate_mask


def _video(video):
    import torch
    if video.ndim != 4 or any(size == 0 for size in video.shape):
        raise ValueError("video must have nonempty T,C,H,W axes")
    if not video.is_floating_point():
        raise TypeError("loss inputs must remain floating point")
    if not torch.isfinite(video).all():
        raise ValueError("nonfinite video")
    return video.float()


def masked_l1(video, reference, mask, minimum_coverage=0.01):
    """L1 averaged over T, C, and selected pixels; reference CHW or TCHW.

    Caller must select genuine future frames and one verified static external
    camera, and use matching float intensity scales. No display clamp is used.
    """
    import torch
    video = _video(video)
    if not reference.is_floating_point() or not torch.isfinite(reference).all():
        raise ValueError("reference must be finite floating point")
    if reference.device != video.device or mask.device != video.device:
        raise ValueError("video, reference, and mask must share a device")
    if reference.shape == video.shape[1:]:
        reference = reference.unsqueeze(0)
    elif reference.shape != video.shape:
        raise ValueError("reference shape must be C,H,W or match video")
    fixed, _ = validate_mask(mask, video.shape[-2:], minimum_coverage)
    t, c = video.shape[:2]
    return ((video - reference.float()).abs() * fixed).sum() / (t * c * fixed.sum())


def locality_terms(video_a, video_b, initial_image, mask, anchor_weight=1.0, pair_weight=1.0, minimum_coverage=0.01):
    """Branch-averaged anchoring and symmetric cross-branch locality terms."""
    if video_a.shape != video_b.shape:
        raise ValueError("branches must have identical video shapes")
    if not all(math.isfinite(w) and w >= 0 for w in (anchor_weight, pair_weight)):
        raise ValueError("loss weights must be finite and nonnegative")
    anchor_a = masked_l1(video_a, initial_image, mask, minimum_coverage)
    anchor_b = masked_l1(video_b, initial_image, mask, minimum_coverage)
    anchor = 0.5 * (anchor_a + anchor_b)
    pair = masked_l1(video_a, video_b, mask, minimum_coverage)
    return {"anchor_a": anchor_a, "anchor_b": anchor_b, "anchor": anchor,
            "pair": pair, "total": anchor_weight * anchor + pair_weight * pair}


def robust_path_error(predicted_xy, target_xy, image_size_hw, delta=0.01, visible=None):
    """Mean radial Huber error on image-diagonal-normalized XY landmarks.

    This consumes coordinates; it supplies no tracker or calibrated target.
    Visibility is detached and fixed. No valid observations is an error, never
    an apparent zero action loss. ``delta`` is in image-diagonal units.
    """
    import torch
    if predicted_xy.shape != target_xy.shape or predicted_xy.ndim != 2 or predicted_xy.shape[-1] != 2 or predicted_xy.shape[0] == 0:
        raise ValueError("landmarks must have matching nonempty T,2 shapes")
    if not predicted_xy.is_floating_point() or not target_xy.is_floating_point():
        raise TypeError("landmarks must be floating point")
    if predicted_xy.device != target_xy.device:
        raise ValueError("landmarks must share a device")
    if not torch.isfinite(predicted_xy).all() or not torch.isfinite(target_xy).all():
        raise ValueError("landmarks must be finite; represent missing observations with visibility")
    if len(image_size_hw) != 2 or any(not math.isfinite(v) or v <= 0 for v in image_size_hw):
        raise ValueError("image_size_hw must contain two positive finite values")
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError("Huber delta must be finite and positive")
    if visible is None:
        visible = torch.ones(predicted_xy.shape[0], dtype=torch.bool, device=predicted_xy.device)
    if visible.shape != predicted_xy.shape[:1] or visible.dtype != torch.bool or visible.device != predicted_xy.device or visible.requires_grad:
        raise ValueError("visibility must be a fixed boolean vector on the landmark device")
    if not visible.any():
        raise ValueError("no valid landmark observations")
    error = torch.linalg.vector_norm((predicted_xy.float() - target_xy.float()) / math.hypot(*image_size_hw), dim=-1)
    penalty = torch.where(error <= delta, 0.5 * error.square(), delta * (error - 0.5 * delta))
    return penalty[visible].mean()
