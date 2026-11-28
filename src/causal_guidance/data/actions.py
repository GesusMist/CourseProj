"""Absolute-pose constructors; no robot commands are executed here.

Pose dimensions are supplied by the caller. The Ctrl-World interface audit must
establish units, axes, ordering, and timestamps before these are used on data.
"""
import math


def _vector(values, name):
    result = [float(x) for x in values]
    if not result or not all(math.isfinite(x) for x in result):
        raise ValueError(name + " must be a nonempty finite vector")
    return result


def hold_pose(current_pose, num_frames):
    """Repeat an absolute current pose, including orientation and gripper state."""
    if not isinstance(num_frames, int) or isinstance(num_frames, bool) or num_frames < 1:
        raise ValueError("num_frames must be a positive integer")
    pose = _vector(current_pose, "current_pose")
    return [pose[:] for _ in range(num_frames)]


def translation_path(current_pose, displacement, num_frames, include_current=False):
    """Linear absolute XYZ path; remaining pose components stay fixed.

    ``include_current`` is explicit because native slot zero may be the current
    instant. With False, slots cover 1/N,...,1 of the requested displacement.
    """
    path = hold_pose(current_pose, num_frames)
    delta = _vector(displacement, "displacement")
    if len(delta) != 3 or len(path[0]) < 3:
        raise ValueError("translation requires three position coordinates")
    if include_current and num_frames < 2:
        raise ValueError("a path including current and endpoint needs two frames")
    for t, pose in enumerate(path):
        fraction = t / float(num_frames - 1) if include_current else (t + 1) / float(num_frames)
        for axis in range(3):
            pose[axis] += fraction * delta[axis]
    return path


def clip_and_normalize(poses, lower, upper, q01, q99, clip_normalized=True, percentile_epsilon=1e-8):
    """Return requested, workspace-clipped, and percentile-normalized arrays.

    Normalization is 2 * (pose - q01) / (q99 - q01 + epsilon) - 1, with
    the pinned replay epsilon 1e-8. Statistics must
    come from the pinned upstream dataset; never estimate them from this pilot.
    The optional normalized clipping policy must match the audited loader.
    """
    if not math.isfinite(percentile_epsilon) or percentile_epsilon < 0:
        raise ValueError("percentile_epsilon must be finite and nonnegative")
    requested = [_vector(p, "pose") for p in poses]
    if not requested:
        raise ValueError("poses must not be empty")
    lo, hi, qlo, qhi = [_vector(x, "bounds") for x in (lower, upper, q01, q99)]
    width = len(lo)
    if any(len(x) != width for x in [hi, qlo, qhi] + requested):
        raise ValueError("pose and bounds dimensions must agree")
    if any(a > b for a, b in zip(lo, hi)) or any(a >= b for a, b in zip(qlo, qhi)):
        raise ValueError("workspace bounds must be ordered and percentile ranges positive")
    effective = [[min(max(x, a), b) for x, a, b in zip(p, lo, hi)] for p in requested]
    normalized = [[2.0 * (x - a) / (b - a + percentile_epsilon) - 1.0 for x, a, b in zip(p, qlo, qhi)] for p in effective]
    if clip_normalized:
        normalized = [[min(max(x, -1.0), 1.0) for x in p] for p in normalized]
    return {"requested": requested, "effective": effective, "normalized": normalized}


def validate_distinct_actions(branch_a, branch_b, minimum_max_difference):
    """Reject pairs collapsed by clipping/normalization, in normalized units."""
    if not math.isfinite(minimum_max_difference) or minimum_max_difference <= 0:
        raise ValueError("minimum_max_difference must be finite and positive")
    a, b = list(branch_a), list(branch_b)
    if not a or len(a) != len(b):
        raise ValueError("branches need matching nonempty time axes")
    differences = []
    for row_a, row_b in zip(a, b):
        row_a, row_b = _vector(row_a, "branch_a"), _vector(row_b, "branch_b")
        if len(row_a) != len(row_b):
            raise ValueError("branch pose dimensions differ")
        differences.extend(abs(x - y) for x, y in zip(row_a, row_b))
    maximum = max(differences)
    if maximum < minimum_max_difference:
        raise ValueError("effective action pair is indistinguishable at the configured threshold")
    return maximum
