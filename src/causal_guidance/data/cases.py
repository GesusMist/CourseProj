"""Strict manifest checks that can run without the model or numerical packages."""
import json
import math
from pathlib import Path

REQUIRED_FIELDS = (
    "case_id", "scene_id", "episode_id", "dataset_version", "history_indices",
    "history_timestamps", "future_indices", "future_timestamps", "sampling_interval_seconds",
    "camera_ids", "view_order", "image_size_hw", "image_transforms", "initial_state",
    "instruction", "action_pairs", "calibration_id", "mask_ids", "split", "eligibility", "review_status",
)


def load_jsonl(path):
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError("{}:{}: {}".format(path, number, exc))
            if not isinstance(record, dict):
                raise ValueError("{}:{}: each record must be an object".format(path, number))
            records.append(record)
    return records


def _strictly_increasing(values):
    return all(a < b for a, b in zip(values, values[1:]))


def validate_case(case):
    missing = [key for key in REQUIRED_FIELDS if key not in case]
    if missing:
        raise ValueError("case missing fields: " + ", ".join(missing))
    for key in ("case_id", "scene_id", "episode_id", "dataset_version"):
        if not isinstance(case[key], str) or not case[key].strip():
            raise ValueError(key + " must be a nonempty string")
    if case["split"] not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    if case["review_status"] not in ("unreviewed", "human_reviewed"):
        raise ValueError("unknown review_status")
    if case["eligibility"] not in ("pending", "eligible", "excluded"):
        raise ValueError("unknown eligibility")
    if case["review_status"] == "human_reviewed" and not case.get("review_evidence"):
        raise ValueError("human_reviewed needs review_evidence")
    if case["eligibility"] == "excluded" and not case.get("exclusion_reason"):
        raise ValueError("excluded cases need a reason")
    for prefix in ("history", "future"):
        indices, stamps = case[prefix + "_indices"], case[prefix + "_timestamps"]
        if not indices or len(indices) != len(stamps):
            raise ValueError(prefix + " indices/timestamps must be nonempty and aligned")
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in indices):
            raise ValueError("frame indices must be nonnegative integers")
        if not all(isinstance(t, (float, int)) and not isinstance(t, bool) and math.isfinite(t) for t in stamps):
            raise ValueError("timestamps must be finite numbers")
        if not _strictly_increasing(indices) or not _strictly_increasing(stamps):
            raise ValueError(prefix + " frames must be strictly increasing")
    if case["future_indices"][0] <= case["history_indices"][-1] or case["future_timestamps"][0] <= case["history_timestamps"][-1]:
        raise ValueError("future metrics must exclude current/history frames")
    interval = case["sampling_interval_seconds"]
    if not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
        raise ValueError("sampling interval must be finite and positive")
    cameras, order = case["camera_ids"], case["view_order"]
    if not cameras or len(set(cameras)) != len(cameras) or len(order) != len(cameras) or set(cameras) != set(order):
        raise ValueError("camera_ids and view_order must be matching unique identifiers")
    shape = case["image_size_hw"]
    if len(shape) != 2 or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in shape):
        raise ValueError("image_size_hw must contain two positive integers")
    if not isinstance(case["action_pairs"], list) or not case["action_pairs"]:
        raise ValueError("action_pairs must be nonempty")
    pair_ids = [p.get("pair_id") for p in case["action_pairs"]]
    if any(not isinstance(p, str) or not p for p in pair_ids) or len(set(pair_ids)) != len(pair_ids):
        raise ValueError("action pair identifiers must be nonempty and unique")
    if case.get("evidence_type") == "synthetic_test_only" and case["eligibility"] == "eligible":
        raise ValueError("synthetic fixtures cannot be eligible model cases")
    return case


def validate_cases(records):
    seen = set()
    for case in records:
        validate_case(case)
        if case["case_id"] in seen:
            raise ValueError("duplicate case_id: " + case["case_id"])
        seen.add(case["case_id"])
    return {"cases": len(records), "scenes": len({x["scene_id"] for x in records}),
            "eligible_cases": sum(x["eligibility"] == "eligible" for x in records)}


def validate_splits(dev, test):
    """Disallow scene leakage; any exception needs a separately revised protocol."""
    validate_cases(dev + test)
    if any(c["split"] != "dev" for c in dev) or any(c["split"] != "test" for c in test):
        raise ValueError("case split differs from manifest assignment")
    overlap = {c["scene_id"] for c in dev} & {c["scene_id"] for c in test}
    if overlap:
        raise ValueError("development/test scene overlap: " + ", ".join(sorted(overlap)))
    return {"dev": validate_cases(dev), "test": validate_cases(test)}


def validate_measurement_metadata(case, masks, calibrations):
    """Check camera/resolution provenance, including masks fixed before outputs."""
    for mask_id in case["mask_ids"]:
        if mask_id not in masks:
            raise ValueError("unknown mask: " + mask_id)
        mask = masks[mask_id]
        if mask["camera_id"] not in case["camera_ids"] or mask["image_size_hw"] != case["image_size_hw"]:
            raise ValueError("mask camera/resolution does not match case")
        if mask.get("source") not in ("observed_initial", "observed_history"):
            raise ValueError("mask must originate from observed inputs")
    calibration_id = case["calibration_id"]
    if calibration_id is not None:
        if calibration_id not in calibrations:
            raise ValueError("unknown calibration")
        calibration = calibrations[calibration_id]
        if calibration["camera_id"] not in case["camera_ids"] or calibration["image_size_hw"] != case["image_size_hw"]:
            raise ValueError("calibration camera/resolution does not match case")
    return True
