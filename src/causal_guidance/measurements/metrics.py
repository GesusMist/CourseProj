"""Basic evaluation metrics; unavailable measurements carry an explicit reason."""
import math
from .losses import masked_l1


def background_metrics(video_a, video_b, initial_image, mask, minimum_coverage=0.01):
    """Final measurements in the caller's declared float intensity units."""
    a = float(masked_l1(video_a, initial_image, mask, minimum_coverage).detach().cpu())
    b = float(masked_l1(video_b, initial_image, mask, minimum_coverage).detach().cpu())
    pair = float(masked_l1(video_a, video_b, mask, minimum_coverage).detach().cpu())
    return {"background_drift_a": a, "background_drift_b": b, "background_drift_mean": (a + b) / 2,
            "pair_background_difference": pair, "mask_coverage": float(mask.float().mean().cpu())}


def landmark_metrics(predicted_xy, target_xy, initial_xy, image_size_hw, detectable_motion_pixels, visible=None):
    """Use already measured landmarks; no claim of measurement reliability.

    Direction requires target and output displacement above the same explicitly
    configured threshold. Missing endpoint means endpoint metrics stay null,
    even if earlier landmarks are available. Hold targets report drift instead.
    """
    if len(image_size_hw) != 2 or any(not math.isfinite(v) or v <= 0 for v in image_size_hw):
        raise ValueError("invalid image resolution")
    if not math.isfinite(detectable_motion_pixels) or detectable_motion_pixels <= 0:
        raise ValueError("detectable-motion threshold must be positive")
    if not predicted_xy or len(predicted_xy) != len(target_xy):
        raise ValueError("landmark paths must have matching nonempty time axes")
    if visible is None:
        visible = [True] * len(predicted_xy)
    if len(visible) != len(predicted_xy) or any(type(v) is not bool for v in visible):
        raise ValueError("visibility must be a matching boolean list")
    def point(value):
        if value is None or len(value) != 2 or not all(math.isfinite(x) for x in value):
            raise ValueError("visible landmarks must be finite XY pairs")
        return value
    point(initial_xy)
    for target in target_xy:
        point(target)
    valid_errors = []
    for predicted, target, valid in zip(predicted_xy, target_xy, visible):
        if valid:
            point(predicted)
            valid_errors.append(math.hypot(predicted[0] - target[0], predicted[1] - target[1]))
    scale = math.hypot(*image_size_hw)
    result = {"valid_frames": len(valid_errors), "total_frames": len(predicted_xy),
              "trajectory_error_normalized": sum(valid_errors) / len(valid_errors) / scale if valid_errors else None,
              "endpoint_error_pixels": None, "endpoint_error_normalized": None,
              "direction_cosine": None, "direction_correct": None, "motion_magnitude_ratio": None,
              "hold_drift_normalized": None, "reason": None}
    if not visible[-1]:
        result["reason"] = "endpoint_not_visible"
        return result
    predicted, target = predicted_xy[-1], target_xy[-1]
    error = math.hypot(predicted[0] - target[0], predicted[1] - target[1])
    dp = [predicted[i] - initial_xy[i] for i in range(2)]
    dt = [target[i] - initial_xy[i] for i in range(2)]
    mp, mt = math.hypot(*dp), math.hypot(*dt)
    result.update(endpoint_error_pixels=error, endpoint_error_normalized=error / scale)
    if mt < detectable_motion_pixels:
        result.update(hold_drift_normalized=mp / scale, reason="target_motion_below_threshold")
    elif mp < detectable_motion_pixels:
        result.update(direction_correct=False, motion_magnitude_ratio=mp / mt, reason="generated_motion_below_threshold")
    else:
        cosine = max(-1.0, min(1.0, sum(x * y for x, y in zip(dp, dt)) / (mp * mt)))
        result.update(direction_cosine=cosine, direction_correct=cosine > 0.0, motion_magnitude_ratio=mp / mt)
    return result


def factual_psnr(video, recorded_future, data_range=1.0):
    """PSNR of matched factual future TCHW float arrays, never counterfactuals.

    Infinite PSNR at exact equality is serialized as null plus ``exact_match``.
    No resize, color conversion, or VAE reconstruction is performed here.
    """
    import torch
    if video.shape != recorded_future.shape or video.ndim != 4 or video.numel() == 0:
        raise ValueError("factual arrays must have matching nonempty TCHW shapes")
    if not math.isfinite(data_range) or data_range <= 0:
        raise ValueError("data_range must be positive and finite")
    if not video.is_floating_point() or not recorded_future.is_floating_point():
        raise TypeError("PSNR expects floating-point arrays")
    if not torch.isfinite(video).all() or not torch.isfinite(recorded_future).all():
        raise ValueError("PSNR arrays must be finite")
    mse = float((video.float() - recorded_future.float()).square().mean().detach().cpu())
    return {"psnr_db": None if mse == 0 else 10.0 * math.log10(data_range ** 2 / mse),
            "mse": mse, "reason": "exact_match" if mse == 0 else None, "data_range": data_range}
