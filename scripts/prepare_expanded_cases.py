#!/usr/bin/env python3
"""Prepare versioned, assistant-reviewed development inputs; never inspect outputs.

Original-val windows retain recorded replay references. Published new-setup
snapshots use frame/state zero only and synthetic opposite native-x poses; later
video frames and recorded poses never supply their targets or evaluation truth.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/Ctrl-World"
REVISION = "99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d"
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.data.actions import translation_path

EXPANDED = [("199", 6), ("899", 18), ("899", 113), ("1799", 6),
            ("1799", 14), ("18599", 1), ("18599", 10)]
EXPLORATORY = ["0001", "0007", "0008", "0010", "0012"]
REGIONS = {
    "199": (0, [[250, 157], [310, 157], [310, 185], [250, 185]],
            "Bare floor patch away from drain, floor tape, cable, chair, table, and visible robot."),
    "899": (1, [[30, 5], [70, 5], [70, 42], [30, 42]],
            "Fixed wall patch above the side desk, away from the visible arm and manipulation table."),
    "1799": (0, [[82, 3], [122, 3], [122, 28], [82, 28]],
             "White-wall patch above the green cloth and left of the visible robot."),
    "18599": (0, [[105, 100], [130, 100], [130, 165], [105, 165]],
              "Bare wooden table patch between the robot base and dish rack, excluding arm, cable, and dishes."),
}
NEW_REGION = (0, [[5, 20], [28, 20], [28, 160], [5, 160]],
              "Left fixed-wall patch, separated from the table, curtain seam, visible robot, and task objects.")
PARENT_START = {"199": 8, "899": 8, "1799": 23, "18599": 14}
PROTECTED = ["annotations/reviewed_tasks.json", "annotations/validated_review/cohort.json",
             "manifests/candidates.jsonl", "manifests/dev_cases.jsonl", "manifests/test_cases.jsonl"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def rel(path):
    return str(Path(path).relative_to(ROOT))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def mask_from_polygon(polygon, erosion=2):
    from PIL import Image, ImageDraw
    image = Image.new("L", (320, 192), 0)
    ImageDraw.Draw(image).polygon([tuple(p) for p in polygon], fill=1)
    mask = np.asarray(image, dtype=np.uint8)
    padded = np.pad(mask, erosion, constant_values=0)
    mask = np.minimum.reduce([padded[y:y+192, x:x+320]
        for y in range(2 * erosion + 1) for x in range(2 * erosion + 1)])
    if not .01 <= mask.mean() <= .8:
        raise ValueError("Mask coverage outside pilot contract")
    return mask


def make_actions(annotation, start, family, low, high, magnitude=.03):
    """Return five-slot branch poses; synthetic paths inspect state zero only."""
    if family == "replay_hold":
        a = np.asarray(annotation["states"][start:start+5], dtype=np.float64)
        if a.shape != (5, 7):
            raise ValueError("Replay requires five unpadded seven-dimensional states")
        b = np.repeat(a[:1], 5, axis=0)
        labels = {"a": "replay", "b": "hold"}
    elif family == "opposite_native_x":
        if start != 0:
            raise ValueError("Exploratory snapshots must use frame/state zero")
        initial = np.asarray(annotation["states"][0], dtype=np.float64)
        if initial.shape != (7,):
            raise ValueError("Initial state must be a seven-vector")
        a = np.asarray(translation_path(initial, [magnitude, 0, 0], 5, include_current=True))
        b = np.asarray(translation_path(initial, [-magnitude, 0, 0], 5, include_current=True))
        labels = {"a": "positive native x", "b": "negative native x"}
    else:
        raise ValueError("Unknown action family")
    for branch in (a, b):
        if not np.isfinite(branch).all():
            raise ValueError("Nonfinite action")
        if np.any(np.abs(np.diff(branch[:, 3:6], axis=0)) > np.pi):
            raise ValueError("Euler-coordinate discontinuity")
        if not np.all(branch[:, 6] == branch[0, 6]):
            raise ValueError("Gripper must remain constant")
        if np.any((branch[:, :6] < low[:6]) | (branch[:, :6] > high[:6])):
            raise ValueError("Position/orientation percentile clipping would occur")
    normalize = lambda x: np.clip(2 * (x - low) / (high - low + 1e-8) - 1, -1, 1)
    an, bn = normalize(a), normalize(b)
    difference = float(np.abs(an - bn).max())
    if difference <= 1e-5:
        raise ValueError("Effective action pair collapses")
    return {"family": family, "branch_labels": labels, "requested_a": a.tolist(),
            "requested_b": b.tolist(), "normalized_a": an.tolist(), "normalized_b": bn.tolist(),
            "max_normalized_difference": difference, "constant_gripper": True,
            "orientation_wrap": False, "xyz_orientation_percentile_clipping": False,
            "explicit_workspace_clipping_applied": False,
            "calibrated_action_guidance_validated": False,
            "endpoint_xyz_delta_a": (a[-1, :3] - a[0, :3]).tolist(),
            "endpoint_xyz_delta_b": (b[-1, :3] - b[0, :3]).tolist()}


def protected_hashes():
    paths = [ROOT / p for p in PROTECTED]
    paths += sorted((ROOT / "annotations/initial_views").glob("*.png"))
    paths += sorted((ROOT / "annotations/validated_review").glob("*mask*"))
    return {rel(p): sha(p) for p in paths if p.is_file()}


def loader_evidence():
    path = UPSTREAM / "scripts/rollout_interact_pi.py"
    text = path.read_text()
    required = ["def get_traj_info(self, id, start_idx=0", "car_action = car_action[frames_ids]",
                "true_video = true_video[frames_ids]", "eef_gt[0:1]", "v[0:1] for v in video_dict"]
    if not all(s in text for s in required):
        raise ValueError("Official initial frame/state alignment could not be verified")
    readme = UPSTREAM / "readme.md"
    if "snapshots in `dataset_example/droid_new_setup`" not in readme.read_text():
        raise ValueError("Official snapshot provenance statement is missing")
    return {"loader_path": rel(path), "loader_sha256": sha(path),
            "loader_lines": [94, 104, 111, 112, 128, 330, 336, 340, 342],
            "readme_path": rel(readme), "readme_sha256": sha(readme),
            "verified_scope": "Official published initial-condition snapshot; same-index pose and image selection; loader permits start zero.",
            "configuration_caveat": "Frame zero is our explicit exploratory choice. The stack demonstration configuration mentions start five; this is not a reproduction of that per-task configuration.",
            "later_video_and_state_provenance_validated": False,
            "physical_recording_origin_independently_verified": False}


def prepare_case(output, episode, start, exploratory, stats, evidence):
    from decord import VideoReader, cpu
    from PIL import Image, ImageDraw
    dataset = UPSTREAM / "dataset_example" / ("droid_new_setup" if exploratory else "droid_subset")
    annotation_path = Path("annotation/val") / (episode + ".json")
    annotation = json.loads((dataset / annotation_path).read_text())
    family = "opposite_native_x" if exploratory else "replay_hold"
    case_id = f"{'exploratory' if exploratory else 'official'}_{episode}_start{start}"
    actions = make_actions(annotation, start, family, stats[0], stats[1])
    if not exploratory:
        raw = [p + [g] for p, g in zip(annotation["observation.state.cartesian_position"][::3],
                                        annotation["observation.state.gripper_position"][::3])]
        if annotation["states"] != raw:
            raise ValueError("Original recorded states no longer match stride-three observations")
    if len(annotation["videos"]) != 3:
        raise ValueError("Exactly three official views required")
    selected, polygon, rationale = NEW_REGION if exploratory else REGIONS[episode]
    allowed = [0] if exploratory else [0, start]
    frames, videos, observations = {}, [], []
    for view, entry in enumerate(annotation["videos"]):
        path = dataset / entry["video_path"]
        if not path.resolve().is_relative_to(dataset.resolve()):
            raise ValueError("Source video escapes dataset")
        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        if not exploratory and len(reader) != len(annotation["states"]):
            raise ValueError("Recorded video/state alignment differs")
        fps = float(reader.get_avg_fps())
        if fps != (4.0 if exploratory else 5.0):
            raise ValueError("Unexpected source container frame rate")
        video = {"view_index": view, "path": rel(path), "relative_video_path": entry["video_path"],
                 "sha256": sha(path), "bytes": path.stat().st_size, "frame_count": len(reader),
                 "nominal_source_fps": fps, "view_role": "wrist" if view == 2 else "external"}
        videos.append(video)
        for index in allowed:
            rgb = reader[index].asnumpy()
            if rgb.shape != (192, 320, 3) or rgb.dtype != np.uint8:
                raise ValueError("Unexpected input frame format")
            image_path = output / "inputs" / f"{case_id}__view{view}__frame{index}.png"
            Image.fromarray(rgb).save(image_path)
            frames[view, index] = rgb
            observations.append({"view_index": view, "processed_frame_index": index,
                "image_path": rel(image_path), "image_sha256": sha(image_path),
                "decoded_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "source_video_path": video["path"], "source_video_sha256": video["sha256"]})
    mask = mask_from_polygon(polygon)
    mask_path = output / "masks" / f"{case_id}__view{selected}__mask.npy"
    np.save(mask_path, mask, allow_pickle=False)
    mask_png = mask_path.with_suffix(".png")
    Image.fromarray(mask * 255).save(mask_png)
    # Scientific contact sheets preserve source pixels and separately visualize the fixed mask.
    sheet = Image.new("RGB", (960, 224 * len(allowed)), "white")
    draw = ImageDraw.Draw(sheet)
    for row, index in enumerate(allowed):
        for view in range(3):
            draw.text((320 * view + 4, row * 224 + 4), f"{case_id} view{view} input frame{index}", fill="black")
            sheet.paste(Image.fromarray(frames[view, index]), (320 * view, row * 224 + 28))
    sheet_path = output / "inputs" / f"{case_id}__input_sheet.png"
    sheet.save(sheet_path)
    overlay = frames[selected, start].astype(np.float32).copy()
    overlay[mask > 0] = .65 * overlay[mask > 0] + .35 * np.asarray([40, 235, 75])
    overlay_path = output / "masks" / f"{case_id}__input_overlay.png"
    Image.fromarray(overlay.round().astype(np.uint8)).save(overlay_path)
    selected_observations = [o for o in observations if o["view_index"] == selected]
    initial = [next(o for o in observations if o["view_index"] == v and o["processed_frame_index"] == start) for v in range(3)]
    parents = [] if exploratory else [f"official_{episode}_start{PARENT_START[episode]}__view{v}" for v in range(3)]
    common = {"case_id": case_id, "episode_id": episode, "start_idx": start,
        "scene_id": "assistant_observed_new_setup_shared_01" if exploratory else f"scene_{episode}",
        "physical_site_independence_verified": False,
        "dataset_root": rel(dataset), "annotation_path": str(annotation_path),
        "annotation_sha256": sha(dataset / annotation_path),
        "candidate_manifest": rel(output / "candidates.jsonl"), "selected_view": selected,
        "source_role": "official_new_setup_initial_snapshot" if exploratory else "recorded_droid_trajectory",
        "nominal_source_fps": 4.0 if exploratory else 5.0, "physical_timing_verified": False,
        "factual_reference_validated": not exploratory, "action_family": family,
        "branch_labels": actions["branch_labels"],
        "action_guidance_validated": False, "future_slots": [1, 2, 3, 4],
        "initial_image_paths": [o["image_path"] for o in initial],
        "initial_image_sha256s": [o["image_sha256"] for o in initial],
        "initial_image_path": initial[selected]["image_path"],
        "initial_image_sha256": initial[selected]["image_sha256"],
        "input_sheet": rel(sheet_path), "input_sheet_sha256": sha(sheet_path),
        "input_overlay": rel(overlay_path), "input_review_type": "assistant_visual_inspection_of_official_inputs_only",
        "mask_review_type": "assistant_derived_exploratory_input_mask",
        "reviewer_type": "assistant", "reviewer_name_or_id": "Codex /root/guidance_core",
        "parent_human_task_ids": parents,
        "parent_human_review_path": None if exploratory else "annotations/reviewed_tasks.json",
        "parent_human_review_sha256": None if exploratory else sha(ROOT / "annotations/reviewed_tasks.json"),
        "parent_human_review_applies_to_current_window": False,
        "allowed_observed_history": observations, "native_history_conditioning_indices": [start] * 6,
        "mask_path": rel(mask_path), "mask_sha256": sha(mask_path), "mask_png_path": rel(mask_png),
        "mask_coverage": float(mask.mean()), "mask_shape_hw": [192, 320], "mask_dtype": "uint8",
        "assistant_subset_polygon": polygon, "erosion_pixels": 2,
        "mask_selection_rationale": rationale, "action_pair": actions,
        "split": "dev", "stage": "exploratory_development", "human_reviewed": False,
        "static_camera_evidence": {"kind": "single_snapshot_assumption" if exploratory else "assistant_observed_prefix_comparison",
            "frame_indices": allowed, "reference": rel(sheet_path), "geometrically_verified": False},
        "swept_region_review": {"reviewer_type": "assistant", "generated_or_future_images_used": False,
            "input_only": True, "calibrated_projection_available": False,
            "limitations": "Conservative visible patch; future robot shadows, occlusions, or camera movement are not geometrically excluded."}}
    if exploratory:
        common.update(translation_magnitude_m=.03, initial_snapshot_evidence=evidence,
            action_axis_semantics="Opposite native pose coordinate zero; no calibrated image-space direction or physical outcome claimed.",
            prediction_indices=None, factual_reference_indices=[], nominal_relative_prediction_seconds=None,
            factual_reference_reason="Official snapshot only; later images/states not consumed for target construction or factual evaluation.")
    else:
        common.update(prediction_indices=list(range(start, start+5)),
            factual_reference_indices=list(range(start, start+5)), source_raw_observation_indices=list(range(3*start, 3*(start+5), 3)),
            nominal_relative_prediction_seconds=[0., .2, .4, .6, .8],
            nominal_timing_evidence="Pinned preprocessing stride3 and5FPS container; physical acquisition timestamps unavailable.")
        delta = np.abs(frames[selected, start].astype(np.float32) / 255 - frames[selected, 0].astype(np.float32) / 255)[mask > 0]
        common.update(allowed_history_mask_mean_absolute_difference_rgb01=float(delta.mean()),
                      allowed_history_mask_p95_absolute_difference_rgb01=float(np.quantile(delta, .95)))
    candidate = {**common, "record_type": "assistant_reviewed_development_candidate",
        "observed_initial_index": start, "videos": videos, "image_size_hw": [192, 320],
        "upstream_revision": REVISION, "initial_state": annotation["states"][start],
        "decoded_source_frame_indices": allowed}
    return common, candidate


def prepare():
    revision = subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Unexpected official upstream revision")
    before = protected_hashes()
    evidence = loader_evidence()
    stats_path = UPSTREAM / "dataset_meta_info/droid/stat.json"
    stats = json.loads(stats_path.read_text())
    bounds = np.asarray(stats["state_01"]), np.asarray(stats["state_99"])
    outputs = [ROOT / "annotations/expanded_review", ROOT / "annotations/exploratory_initials"]
    if any(p.exists() for p in outputs):
        raise FileExistsError("Expansion outputs already exist; preserve them and use --verify")
    summaries = []
    for exploratory, output, selection in [(False, outputs[0], EXPANDED), (True, outputs[1], [(e, 0) for e in EXPLORATORY])]:
        (output / "inputs").mkdir(parents=True)
        (output / "masks").mkdir()
        cases, candidates = [], []
        for episode, start in selection:
            case, candidate = prepare_case(output, episode, start, exploratory, bounds, evidence)
            cases.append(case); candidates.append(candidate)
        manifest = output / "candidates.jsonl"
        manifest.write_text("".join(json.dumps(c, sort_keys=True, allow_nan=False) + "\n" for c in candidates))
        cohort = {"artifact_type": "assistant_derived_development_cohort", "schema_version": 1,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "upstream_revision": REVISION,
            "case_count": len(cases), "cases": cases, "action_guidance_validated": False,
            "physical_site_independence_verified": False, "holdout_consumed": False,
            "candidate_manifest": rel(manifest), "candidate_manifest_sha256": sha(manifest),
            "normalization_statistics_sha256": sha(stats_path), "input_reviewer_type": "assistant",
            "human_review_scope": "Parent human reviews remain restricted to their original task images; all additional judgments are assistant-derived.",
            "source_role": cases[0]["source_role"]}
        write_json(output / "cohort.json", cohort)
        summaries.append({"cohort": rel(output / "cohort.json"), "case_count": len(cases),
                          "cohort_sha256": sha(output / "cohort.json")})
    if protected_hashes() != before:
        raise RuntimeError("Protected original artifacts changed during preparation")
    audit = {"status": "prepared", "cohorts": summaries, "protected_original_hashes": before,
             "protected_original_artifacts_unchanged": True, "holdout_consumed": False,
             "no_future_images_used_for_masks": True, "initial_snapshot_loader_evidence": evidence}
    write_json(ROOT / "docs/environment/expanded_input_audit.json", audit)
    return audit


def verify():
    audit = json.loads((ROOT / "docs/environment/expanded_input_audit.json").read_text())
    if protected_hashes() != audit["protected_original_hashes"]:
        raise ValueError("Protected artifacts changed")
    count = 0
    for item in audit["cohorts"]:
        path = ROOT / item["cohort"]
        if sha(path) != item["cohort_sha256"]:
            raise ValueError("Cohort hash differs")
        cohort = json.loads(path.read_text())
        if sha(ROOT / cohort["candidate_manifest"]) != cohort["candidate_manifest_sha256"]:
            raise ValueError("Candidate manifest differs")
        for case in cohort["cases"]:
            if sha(ROOT / case["mask_path"]) != case["mask_sha256"]:
                raise ValueError("Mask differs")
            for p, digest in zip(case["initial_image_paths"], case["initial_image_sha256s"]):
                if sha(ROOT / p) != digest:
                    raise ValueError("Initial image differs")
            count += 1
    return {"status": "verified", "cases": count, "protected_original_artifacts_unchanged": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify() if args.verify else prepare(), indent=2))
