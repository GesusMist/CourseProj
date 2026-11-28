#!/usr/bin/env python3
"""Import the completed human review without changing its original bytes.

The normalized copy records mechanical corrections separately. Experimental masks
are explicitly assistant-audited subsets of the human proposals, selected from
permitted recorded observations before new generation. No action calibration or
human review of generated outputs is asserted.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("prepare_review_ingestion", ROOT / "scripts/prepare_review.py")
review = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(review)

# These regions were inspected in both permitted recorded observations, with the
# recorded replay/hold pose arrays available. Coordinates never use output videos.
SELECTIONS = [
    {"case_id": "official_899_start8", "view_index": 1,
     "polygon": [[30, 5], [70, 5], [70, 42], [30, 42]],
     "rationale": "Small fixed wall patch above the side desk, away from the visible arm, cups, trays, and tabletop manipulation area. The larger human polygon contains movable objects and is not used in full."},
    {"case_id": "official_1799_start23", "view_index": 0,
     "polygon": [[82, 3], [122, 3], [122, 28], [82, 28]],
     "rationale": "Fixed white-wall patch above the green cloth, left of the arm in both permitted views. Excludes cloth, table, target cup, and hanging arm cable rather than using the full human band."},
    {"case_id": "official_18599_start14", "view_index": 0,
     "polygon": [[105, 100], [130, 100], [130, 165], [105, 165]],
     "rationale": "Bare wooden tabletop patch between the visible robot base and dish rack. Excludes the robot, cable, dishes, and reflective/cluttered upper background. The requested replay differs little from hold; remaining uncalibrated shadow/swept-region uncertainty is disclosed."},
]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def normalize_tasks(tasks, *, all_completed=False, approved_18599_rectangle=False):
    """Apply only disclosed structural fixes and specifically authorized geometry."""
    result = copy.deepcopy(tasks)
    changes = []

    def change(task, field, old, new, reason):
        changes.append({"task_id": task["task_id"], "field": field,
                        "old": old, "new": new, "reason": reason})

    for task in result:
        ident = task["reviewer"].get("name_or_id")
        if isinstance(ident, int) and not isinstance(ident, bool):
            task["reviewer"]["name_or_id"] = str(ident)
            change(task, "reviewer.name_or_id", ident, str(ident), "Preserve supplied reviewer identifier as the schema-required string.")
        polygons = task["background"]["polygons_xy"]
        if (polygons and all(isinstance(p, list) and len(p) == 2 and
                             all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p)
                             for p in polygons)):
            task["background"]["polygons_xy"] = [polygons]
            change(task, "background.polygons_xy", polygons, [polygons], "Wrap a single supplied polygon in the required list of polygons; vertex values are unchanged.")
        if task["task_id"] == "official_18599_start14__view1" and approved_18599_rectangle:
            old = task["background"]["polygons_xy"]
            expected = [[[230, 0], [319, 191], [319, 191], [230, 191]]]
            corrected = [[[230, 0], [319, 0], [319, 191], [230, 191]]]
            if old == expected:
                task["background"]["polygons_xy"] = corrected
                change(task, "background.polygons_xy", old, corrected,
                       "User explicitly clarified the intended rectangle in the continuing conversation; this view is not selected for pilot guidance.")
            elif old != corrected:
                raise ValueError("The approved rectangle correction does not match the supplied geometry")
        if task["task_id"] == "official_199_start8__view0":
            old = task["scene_identity_basis"]
            if isinstance(old, str) and "official_100_start8__view0.png" in old:
                new = old.replace("official_100_start8__view0.png", "official_199_start8__view0.png")
                task["scene_identity_basis"] = new
                change(task, "scene_identity_basis", old, new,
                       "Correct the filename typo to the immutable source/task identity; no scene grouping was inferred.")
        evidence = task.get("static_camera_evidence")
        if all_completed and isinstance(evidence, dict) and evidence.get("kind") == "observed_history":
            canonical = f"annotations/observed_prefix_sheets/{task['task_id']}.png"
            stale_frame_suffix = canonical.replace(".png", "__frame0.png")
            if evidence.get("reference") in (canonical, stale_frame_suffix):
                actual_indices = [h["processed_frame_index"] for h in task["allowed_observed_history"]]
                if evidence.get("frame_indices") != actual_indices:
                    old = evidence.get("frame_indices")
                    evidence["frame_indices"] = actual_indices
                    change(task, "static_camera_evidence.frame_indices", old, actual_indices,
                           "Resolve the supplied task-specific comparison-sheet reference to its immutable recorded frame indices; copied frame numbers were inconsistent. User inspection itself cannot be authenticated.")
                if evidence["reference"] != canonical:
                    old = evidence["reference"]
                    evidence["reference"] = canonical
                    change(task, "static_camera_evidence.reference", old, canonical,
                           "Remove the single-frame suffix from the named task's comparison-sheet path; only the canonical two-frame sheet exists in this directory.")
        if all_completed and task["review_status"] == "unreviewed":
            task["review_status"] = "human_reviewed"
            change(task, "review_status", "unreviewed", "human_reviewed",
                   "User explicitly stated that all 12 human review tasks were completed; the record already supplies decisions, human reviewer, and completion time.")
    return result, changes


def rasterize(polygons, size_hw):
    import numpy as np
    from PIL import Image, ImageDraw
    height, width = size_hw
    image = Image.new("L", (width, height), 0)
    drawer = ImageDraw.Draw(image)
    for polygon in polygons:
        review.validate_polygon(polygon, size_hw)
        drawer.polygon([tuple(v) for v in polygon], fill=1)
    return np.asarray(image, dtype=np.uint8).copy()


def conservative_mask(human_polygons, selection_polygon, size_hw, erosion_pixels=2, minimum_coverage=0.01):
    import numpy as np
    human = rasterize(human_polygons, size_hw)
    selected = rasterize([selection_polygon], size_hw)
    if np.any(selected > human):
        raise ValueError("Assistant selection must be entirely inside the supplied human polygon")
    if not isinstance(erosion_pixels, int) or erosion_pixels < 0:
        raise ValueError("erosion_pixels must be a nonnegative integer")
    if erosion_pixels:
        padded = np.pad(selected, erosion_pixels, constant_values=0)
        height, width = selected.shape
        selected = np.minimum.reduce([
            padded[y:y + height, x:x + width]
            for y in range(2 * erosion_pixels + 1)
            for x in range(2 * erosion_pixels + 1)])
    if float(selected.mean()) < minimum_coverage:
        raise ValueError("Selected mask has negligible coverage after erosion")
    return selected.astype(np.uint8)


def save_fixed_mask(path, mask):
    """A later import must never silently change a mask used by an experiment."""
    import numpy as np
    path = Path(path)
    if path.exists():
        existing = np.load(path, allow_pickle=False)
        if existing.dtype != mask.dtype or not np.array_equal(existing, mask):
            raise ValueError("Existing fixed mask differs; choose a new versioned output directory")
    else:
        np.save(path, mask, allow_pickle=False)


def action_pair(candidate):
    import numpy as np
    annotation = json.loads((ROOT / candidate["annotation_path"]).read_text())
    start = candidate["observed_initial_index"]
    replay = np.asarray(annotation["states"][start:start + 5], dtype=np.float64)
    if replay.shape != (5, 7) or not np.isfinite(replay).all():
        raise ValueError("Replay action chunk must contain five finite seven-coordinate poses")
    hold = np.repeat(replay[:1], 5, axis=0)
    stats_path = ROOT / "third_party/Ctrl-World/dataset_meta_info/droid/stat.json"
    stats = json.loads(stats_path.read_text())
    low, high = np.asarray(stats["state_01"]), np.asarray(stats["state_99"])
    normalize = lambda p: np.clip(2 * (p - low) / (high - low + 1e-8) - 1, -1, 1)
    replay_n, hold_n = normalize(replay), normalize(hold)
    max_diff = float(np.abs(replay_n - hold_n).max())
    if max_diff < 1e-5:
        raise ValueError("Replay and hold collapse after normalization")
    return {"pair_id": "replay_hold", "conditioning_semantics": "recorded_measured_absolute_poses_vs_repeated_current_pose",
            "prediction_indices": list(range(start, start + 5)), "future_slots": [1, 2, 3, 4],
            "requested_replay": replay.tolist(), "requested_hold": hold.tolist(),
            "normalized_replay": replay_n.tolist(), "normalized_hold": hold_n.tolist(),
            "max_normalized_difference": max_diff,
            "replay_endpoint_xyz_displacement": (replay[-1, :3] - replay[0, :3]).tolist(),
            "gripper_state_constant": bool(np.all(replay[:, 6] == replay[0, 6])),
            "calibrated_swept_projection_available": False,
            "normalization_statistics_sha256": sha256_bytes(stats_path.read_bytes())}


def render_overlay(task, mask, path):
    """Scientific evidence sheet, preserving original source images on disk."""
    import numpy as np
    from PIL import Image, ImageDraw
    sheet = Image.new("RGB", (640, 236), "white")
    drawer = ImageDraw.Draw(sheet)
    for col, observed in enumerate(task["allowed_observed_history"]):
        rgb = np.asarray(Image.open(ROOT / observed["image_path"]).convert("RGB"))
        overlay = rgb.astype(np.float32).copy()
        overlay[mask == 1] = .65 * overlay[mask == 1] + .35 * np.asarray([0, 255, 0])
        sheet.paste(Image.fromarray(overlay.astype(np.uint8)), (320 * col, 44))
        drawer.text((320 * col + 5, 5), task["task_id"], fill="black")
        drawer.text((320 * col + 5, 20), f"Recorded frame {observed['processed_frame_index']}; fixed mask green", fill="black")
    sheet.save(path)


def import_review(source, output_dir, *, all_completed=False, approved_18599_rectangle=False):
    import numpy as np
    from PIL import Image
    source, output_dir = Path(source), Path(output_dir)
    original = source.read_bytes()
    original_sha = sha256_bytes(original)
    tasks = json.loads(original)
    normalized, changes = normalize_tasks(tasks, all_completed=all_completed,
                                         approved_18599_rectangle=approved_18599_rectangle)
    candidates = review.read_jsonl(ROOT / "manifests/candidates.jsonl")
    initial = json.loads((ROOT / "annotations/candidate_initial_frames.json").read_text())
    prefix = json.loads((ROOT / "annotations/observed_prefix_frames.json").read_text())
    frames = review.enrich_initial_frames(initial["frames"], prefix)
    validation = review.validate_tasks(normalized, candidates, frames)
    if len(normalized) != 12 or validation["human_reviewed_tasks"] != 12:
        raise ValueError("This cohort requires all 12 supplied tasks to validate as human reviewed")
    existing_cohort_path = output_dir / "cohort.json"
    existing_cohort = json.loads(existing_cohort_path.read_text()) if existing_cohort_path.exists() else None
    if existing_cohort and existing_cohort["review_sha256"] != original_sha:
        raise ValueError("Human review changed; choose a new versioned output directory")
    output_dir.mkdir(parents=True, exist_ok=True)
    backup = output_dir / ("source_reviewed_tasks_" + original_sha[:16] + ".json")
    if backup.exists() and backup.read_bytes() != original:
        raise ValueError("Source backup collision")
    backup.write_bytes(original)
    normalized_path = output_dir / "reviewed_tasks.normalized.json"
    normalized_text = review.serialize_editable_tasks(normalized)
    if normalized_path.exists() and normalized_path.read_text() != normalized_text:
        raise ValueError("Normalized review changed; choose a new versioned output directory")
    normalized_path.write_text(normalized_text)
    task_lookup = {task["task_id"]: task for task in normalized}
    candidate_lookup = {c["case_id"]: c for c in candidates}
    cases = []
    created = existing_cohort["created_at"] if existing_cohort else datetime.datetime.now(datetime.timezone.utc).isoformat()
    for selection in SELECTIONS:
        case_id, view = selection["case_id"], selection["view_index"]
        task_id = f"{case_id}__view{view}"
        task, candidate = task_lookup[task_id], candidate_lookup[case_id]
        if task["background"]["decision"] != "proposed" or task["static_camera_confirmed"] is not True or view == 2:
            raise ValueError("Pilot requires a human-proposed static external view")
        mask = conservative_mask(task["background"]["polygons_xy"], selection["polygon"], candidate["image_size_hw"])
        mask_path = output_dir / f"{task_id}__mask.npy"
        save_fixed_mask(mask_path, mask)
        png_path = mask_path.with_suffix(".png")
        Image.fromarray(mask * 255).save(png_path)
        overlay_path = output_dir / f"{task_id}__input_overlay.png"
        render_overlay(task, mask, overlay_path)
        observed = [np.asarray(Image.open(ROOT / h["image_path"]).convert("RGB"), dtype=np.float32) / 255
                    for h in task["allowed_observed_history"]]
        delta = np.abs(observed[0] - observed[1])[mask == 1]
        pair = action_pair(candidate)
        cases.append({"case_id": case_id, "episode_id": candidate["episode_id"],
                      "start_idx": candidate["observed_initial_index"], "scene_id": task["scene_id"],
                      "selected_view": view, "camera_id": task["camera_id"],
                      "mask_path": str(mask_path.relative_to(ROOT)), "mask_sha256": sha256_bytes(mask_path.read_bytes()),
                      "mask_png_path": str(png_path.relative_to(ROOT)), "mask_dtype": "uint8", "mask_values": [0, 1],
                      "mask_shape_hw": list(mask.shape), "mask_coverage": float(mask.mean()),
                      "source_task_ids": [f"{case_id}__view{v}" for v in range(3)], "selected_task_id": task_id,
                      "initial_image_path": task["source_frame"]["image_path"],
                      "initial_image_sha256": task["source_frame"]["image_sha256"],
                      "input_overlay": str(overlay_path.relative_to(ROOT)),
                      "human_polygon": task["background"]["polygons_xy"],
                      "assistant_subset_polygon": selection["polygon"], "erosion_pixels": 2,
                      "mask_review_type": "assistant_audited_subset_of_human_proposal",
                      "mask_selection_rationale": selection["rationale"],
                      "allowed_history_mask_mean_absolute_difference_rgb01": float(delta.mean()),
                      "allowed_history_mask_p95_absolute_difference_rgb01": float(np.quantile(delta, .95)),
                      "static_camera_evidence": task["static_camera_evidence"],
                      "action_pair": pair, "action_guidance_validated": False,
                      "eligibility_scope": "development_locality_only_observational_mask_assumptions",
                      "swept_region_review": {
                          "reviewer_type": "assistant", "recorded_inputs_only": True,
                          "requested_and_normalized_pair_checked": True,
                          "generated_or_future_images_used": False,
                          "scope": "Conservative image-space subset outside visible arms, objects and plausible short replay/hold activity; no calibrated geometric proof.",
                          "limitations": "Two observations cannot guarantee absence of all future shadows or occlusions; background scores apply only to this small fixed patch."}})
    cohort = {"schema_version": 1, "artifact_type": "development_locality_cohort",
              "created_at": created, "review_source": str(source.relative_to(ROOT)),
              "review_sha256": original_sha, "normalized_review": str(normalized_path.relative_to(ROOT)),
              "normalized_review_sha256": sha256_bytes(normalized_path.read_bytes()),
              "source_backup": str(backup.relative_to(ROOT)), "human_review_validation": validation,
              "cases": cases, "case_count": len(cases),
              "human_assigned_scene_label_count": len({c["scene_id"] for c in cases}),
              "physical_site_independence_verified": False,
              "scene_grouping_status": "Human-assigned setup labels with visually different work surfaces/backgrounds; hardware/site identities and statistical independence are not established.",
              "split": "dev", "held_out_test_used": False, "mask_frozen_before_new_generation": True,
              "action_guidance_validated": False,
              "excluded_cases": [{"case_id": "official_199_start8",
                                  "reason": "Native recorded orientation crosses the -pi/+pi representation boundary and the replay descends substantially; preserve for separate diagnostic rather than the initial three-case locality pilot."}],
              "limitations": ["Only small conservative patches are measured, not whole-scene background stability.",
                              "No calibrated action targets or validated gripper tracker; action adherence remains unmeasured.",
                              "Original human landmark definitions and coordinates are preserved, including unresolved precision of the center definition.",
                              "Assistant mask restrictions and visual checks are not represented as additional human review."]}
    write_json(output_dir / "cohort.json", cohort)
    write_json(output_dir / "normalization_audit.json", {
        "source_sha256": original_sha, "source_unchanged": source.read_bytes() == original,
        "source_backup": str(backup.relative_to(ROOT)), "changes": changes,
        "user_assertion": "I have done the 12 human review task and filled this file. Please continue as planned and finish all to milestone 2.",
        "user_rectangle_clarification": approved_18599_rectangle,
        "validation": validation, "created_at": created})
    if source.read_bytes() != original:
        raise RuntimeError("The source review changed during import")
    return cohort


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "annotations/reviewed_tasks.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "annotations/validated_review")
    parser.add_argument("--user-confirmed-all-complete", action="store_true")
    parser.add_argument("--user-approved-18599-rectangle", action="store_true")
    args = parser.parse_args(argv)
    cohort = import_review(args.source.resolve(), args.output_dir.resolve(),
                           all_completed=args.user_confirmed_all_complete,
                           approved_18599_rectangle=args.user_approved_18599_rectangle)
    print(json.dumps({"cohort": str(args.output_dir / "cohort.json"), "cases": cohort["case_count"],
                      "review_sha256": cohort["review_sha256"],
                      "human_reviewed_tasks": cohort["human_review_validation"]["human_reviewed_tasks"],
                      "masks": [{"case_id": c["case_id"], "selected_view": c["selected_view"],
                                 "coverage": c["mask_coverage"]} for c in cohort["cases"]]}, indent=2))


if __name__ == "__main__":
    main()
