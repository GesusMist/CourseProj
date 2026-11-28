"""Versioned development inputs with explicit recorded-reference eligibility.

This adapter reads only frame zero for official initial-condition snapshots.
Their unverified later frames never become factual targets or action traces.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from causal_guidance.sampling.paired import construct_pose_controls
from causal_guidance.utils.provenance import digest_json


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(value):
    return hashlib.sha256(str(value.shape).encode() + str(value.dtype).encode() + value.tobytes()).hexdigest()


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else Path(root) / path


def opposite_x_controls(current, magnitude):
    current = np.asarray(current, dtype=np.float64)
    if current.shape != (7,) or not np.isfinite(current).all():
        raise ValueError("An initial snapshot needs one finite seven-coordinate pose")
    if not np.isfinite(magnitude) or not 0 < magnitude <= .05:
        raise ValueError("Exploratory native-x displacement must be in (0,.05] meters")
    positive = np.repeat(current[None], 11, axis=0)
    negative = positive.copy()
    ramp = np.arange(5, dtype=np.float64) * float(magnitude) / 4
    positive[6:, 0] += ramp
    negative[6:, 0] -= ramp
    # Legacy key names are storage aliases for branch A and branch B only.
    return {"replay": positive, "hold": negative}


def prepare_pose_inputs(annotation, case):
    family = case["action_family"]
    validated = case["factual_reference_validated"]
    if type(validated) is not bool:
        raise ValueError("Reference eligibility must be explicit Boolean evidence")
    start = int(case["start_idx"])
    if family == "replay_hold":
        if not validated or case["source_role"] != "recorded_droid_trajectory":
            raise ValueError("Replay evaluation requires a validated recorded trajectory")
        indices = np.arange(start, start + 5)
        states = np.asarray(annotation["states"], dtype=np.float64)[indices]
        if states.shape != (5, 7) or not np.isfinite(states).all():
            raise ValueError("Expected five finite recorded poses")
        if np.any(np.abs(np.diff(states[:, 3:6], axis=0)) > np.pi):
            raise ValueError("Orientation representation wraps within this window")
        controls = construct_pose_controls(np.concatenate([np.repeat(states[:1], 6, axis=0), states]))
        labels = {"a": "replay", "b": "hold"}
    elif family == "opposite_native_x":
        if validated or start != 0 or case["source_role"] != "official_new_setup_initial_snapshot":
            raise ValueError("New-setup exploration is restricted to initial frame/state zero")
        indices = np.array([0], dtype=np.int64)
        controls = opposite_x_controls(annotation["states"][0], float(case["translation_magnitude_m"]))
        labels = {"a": "positive native x", "b": "negative native x"}
    else:
        raise ValueError("Unsupported development action family")
    metadata = {
        "action_family": family,
        "branch_labels": labels,
        "source_role": case["source_role"],
        "factual_reference_validated": validated,
        "nominal_source_fps": float(case["nominal_source_fps"]),
        "physical_timing_verified": False,
        "display_fps": 5,
        "input_reviewer_type": case.get("reviewer_type", "assistant"),
    }
    if family == "opposite_native_x":
        metadata["translation_magnitude_m"] = float(case["translation_magnitude_m"])
    return indices, controls, metadata


def load_observations(root, case, video_reader=None):
    """CPU ingestion; injected reader makes frame-access restrictions testable."""
    from PIL import Image
    if video_reader is None:
        from decord import VideoReader, cpu
        video_reader = lambda path: VideoReader(str(path), ctx=cpu(0), num_threads=1)
    base = resolve(root, case["dataset_root"])
    annotation_path = base / case["annotation_path"]
    annotation = json.loads(annotation_path.read_text())
    candidate_path = resolve(root, case["candidate_manifest"])
    candidates = [json.loads(line) for line in candidate_path.read_text().splitlines() if line.strip()]
    selected = [c for c in candidates if c["case_id"] == case["case_id"]]
    if len(selected) != 1:
        raise ValueError("Expected exactly one pinned candidate record")
    candidate = selected[0]
    if candidate["observed_initial_index"] != case["start_idx"] or str(candidate["episode_id"]) != str(case["episode_id"]):
        raise ValueError("Candidate identity differs from cohort")
    for key in ("source_role", "action_family", "factual_reference_validated", "dataset_root", "annotation_path"):
        if candidate.get(key) != case.get(key) or key not in candidate:
            raise ValueError("Candidate source contract differs from cohort: " + key)
    if str(annotation["episode_id"]) != str(case["episode_id"]):
        raise ValueError("Annotation episode differs from cohort")
    annotation_hash = file_hash(annotation_path)
    if candidate.get("annotation_sha256") != annotation_hash or case.get("annotation_sha256") != annotation_hash:
        raise ValueError("Source annotation changed")
    indices, controls, metadata = prepare_pose_inputs(annotation, case)
    if len(annotation["videos"]) != 3 or len(case["initial_image_paths"]) != 3:
        raise ValueError("The frozen backbone requires three source views")
    videos = []
    for view, item in enumerate(annotation["videos"]):
        path = base / item["video_path"]
        if file_hash(path) != candidate["videos"][view]["sha256"]:
            raise ValueError("Source video differs from pinned candidate")
        reader = video_reader(path)
        raw = reader.get_batch(indices).asnumpy()
        if raw.shape != (len(indices), 192, 320, 3) or raw.dtype != np.uint8:
            raise ValueError("Unexpected source frame shape or dtype")
        reviewed = np.asarray(Image.open(resolve(root, case["initial_image_paths"][view])).convert("RGB"))
        if not np.array_equal(raw[0], reviewed):
            raise ValueError("Current image differs from the audited input")
        videos.append(raw)
    frames = np.stack(videos)
    initial = frames[:, 0].transpose(0, 3, 1, 2).astype(np.float32) / 255
    arrays = {"initial": initial, "frame_indices": indices}
    if metadata["factual_reference_validated"]:
        arrays.update(reference_original_uint8=frames,
                      factual_reference=frames.transpose(0, 1, 4, 2, 3).astype(np.float32) / 255)
    else:
        arrays["initial_original_uint8"] = frames[:, 0]
    mask_path = resolve(root, case["mask_path"])
    if file_hash(mask_path) != case["mask_sha256"]:
        raise ValueError("Fixed mask changed")
    mask = np.load(mask_path, allow_pickle=False).astype(bool)
    if mask.shape != (192, 320) or not .01 <= mask.mean() <= .8 or case["selected_view"] not in (0, 1):
        raise ValueError("Invalid fixed external-view mask")
    arrays["mask"] = mask
    metadata.update(source_annotation_sha256=annotation_hash,
                    candidate_manifest_sha256=file_hash(candidate_path))
    return {"arrays": arrays, "controls": controls, "metadata": metadata,
            "original_instruction": annotation["texts"][0]}


def prepare_extended_inputs(agent, case, seed, folder, root):
    """Encode audited current images once with the established case/seed streams."""
    import torch
    data = load_observations(root, case)
    arrays, controls = data["arrays"], data["controls"]
    # Native Ctrl-World stores percentile bounds as (1, 7); some CPU
    # adapters use (7,). Flatten only the validation view, leaving the native
    # normalizer's arguments and arithmetic unchanged.
    bounds = []
    for raw in (agent.state_p01, agent.state_p99):
        bound = np.asarray(raw)
        if bound.shape not in ((7,), (1, 7)) or not np.isfinite(bound).all():
            raise ValueError("Expected finite seven-coordinate native bounds")
        bounds.append(bound.reshape(7))
    low, high = bounds
    if np.any(high[:6] <= low[:6]) or high[6] < low[6]:
        raise ValueError("Native coordinate bounds are not ordered")
    effective = {k: agent.normalize_bound(v, agent.state_p01, agent.state_p99) for k, v in controls.items()}
    if np.max(np.abs(effective["replay"][6:] - effective["hold"][6:])) <= 1e-6:
        raise ValueError("Interventions collapse after native clipping")
    for value in controls.values():
        if np.any(value[:, :6] < low[:6] - 1e-8) or np.any(value[:, :6] > high[:6] + 1e-8):
            raise ValueError("Expansion pose would clip xyz/orientation coordinates")
    encoding_seed = int(digest_json([case["case_id"], seed, "observed_encoding"])[:8], 16)
    generator = torch.Generator(device=agent.device).manual_seed(encoding_seed)
    latents = []
    with torch.no_grad():
        for view in arrays["initial"]:
            rgb = torch.from_numpy(view[None]).to(agent.device, agent.dtype) * 2 - 1
            latents.append(agent.model.pipeline.vae.encode(rgb).latent_dist.sample(generator=generator)
                           * agent.model.pipeline.vae.config.scaling_factor)
    condition = torch.cat(latents, dim=2)
    history = condition.unsqueeze(1).repeat(1, 6, 1, 1, 1)
    noise_seed = int(digest_json([case["case_id"], seed, "initial_noise"])[:16], 16) % (2**63)
    noise = torch.randn((1, 5, 4, 72, 40), device=agent.device, dtype=agent.dtype,
                        generator=torch.Generator(device=agent.device).manual_seed(noise_seed))
    arrays.update(condition_latents=condition.float().cpu().numpy(),
                  history_latents=history.float().cpu().numpy(), raw_noise=noise.float().cpu().numpy(),
                  replay_requested_poses=controls["replay"], hold_requested_poses=controls["hold"],
                  replay_effective_poses=effective["replay"], hold_effective_poses=effective["hold"])
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "inputs.npz", **arrays)
    matched = {"condition_sha256": array_hash(arrays["condition_latents"]),
               "history_sha256": array_hash(arrays["history_latents"]),
               "noise_sha256": array_hash(arrays["raw_noise"]),
               "actions_sha256": digest_json({k: v.tolist() for k, v in effective.items()}),
               "mask_sha256": case["mask_sha256"]}
    return {"condition": condition, "history": history, "noise": noise,
            "initial": arrays["initial"], "mask": arrays["mask"], "controls": controls,
            "arrays": arrays, "matched": matched, "encoding_seed": encoding_seed,
            "noise_seed": noise_seed, "original_instruction": data["original_instruction"],
            "metadata": data["metadata"]}
