#!/usr/bin/env python3
"""Prepare offline human-review JSON and permitted recorded observed-prefix images.

No model inference, automatic landmarks/masks, eligible-case promotion, or human
review is performed. Validation checks declared provenance, not human identity.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    """Read legacy JSONL or an indented JSON array used for manual editing."""
    text = Path(path).read_text(encoding="utf-8")
    if text.lstrip().startswith("[") or Path(path).suffix.lower() == ".json":
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or any(not isinstance(record, dict) for record in records):
        raise ValueError("Review input must be a JSON array of objects or one JSON object per line")
    return records


def serialize_editable_tasks(tasks):
    """Change presentation only; keep every value and the existing task order."""
    def ordered(record, first):
        return {key: record[key] for key in first if key in record} | {
            key: value for key, value in record.items() if key not in first}

    first = ("task_id", "case_id", "episode_id", "review_status", "scene_id",
             "scene_identity_basis", "camera_id", "static_camera_confirmed",
             "static_camera_evidence", "background", "initial_gripper_landmark",
             "reviewer", "reviewed_at", "review_notes")
    formatted = []
    for task in tasks:
        item = ordered(task, first)
        if isinstance(item.get("background"), dict):
            item["background"] = ordered(item["background"], (
                "decision", "polygons_xy", "excludes_arm_objects_reflections_shadows", "reason"))
        if isinstance(item.get("initial_gripper_landmark"), dict):
            item["initial_gripper_landmark"] = ordered(item["initial_gripper_landmark"], (
                "definition", "visibility", "xy", "notes"))
        if isinstance(item.get("reviewer"), dict):
            item["reviewer"] = ordered(item["reviewer"], ("type", "name_or_id"))
        formatted.append(item)
    return json.dumps(formatted, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_editable_tasks(tasks, output):
    output = Path(output)
    if output.suffix.lower() != ".json":
        raise ValueError("Formatted review arrays need a .json output filename, not .jsonl")
    text = serialize_editable_tasks(tasks)
    if output.exists():
        if output.read_text(encoding="utf-8") != text:
            raise ValueError("Refusing to overwrite existing annotations; choose a new output filename")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(text)


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def display_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def source_for(candidate, frame):
    view = frame["view_index"]
    videos = {v["view_index"]: v for v in candidate["videos"]}
    if candidate["case_id"] != frame["case_id"] or view not in videos:
        raise ValueError("Initial-frame metadata does not match candidate/view")
    video = videos[view]
    if frame["processed_frame_index"] != candidate["observed_initial_index"]:
        raise ValueError("Review source must be the observed initial frame, never a future frame")
    if frame["source_video_sha256"] != video["sha256"]:
        raise ValueError("Initial-frame metadata source-video hash differs from candidate")
    return {"kind": "observed_initial", "processed_frame_index": candidate["observed_initial_index"],
            "source_video_path": video["path"], "source_video_sha256": video["sha256"],
            "decoded_rgb_sha256": frame["decoded_rgb_sha256"], "image_size_hw": candidate["image_size_hw"],
            "view_index": view, "semantic_camera_name": video["semantic_camera_name"]}


def make_task_v1(candidate, frame, image_path, image_sha256):
    source = source_for(candidate, frame)
    case_id = candidate["case_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", case_id):
        raise ValueError("case_id is unsafe for a local review filename")
    return {"schema_version": 1, "task_id": f"{case_id}__view{frame['view_index']}",
            "record_type": "human_review_task_not_eligible_case", "case_id": case_id,
            "episode_id": candidate["episode_id"], "candidate_sha256": digest_json(candidate),
            "source_frame": dict(source, image_path=image_path, image_sha256=image_sha256),
            "scene_id": None, "scene_identity_basis": None,
            "camera_id": None, "static_camera_confirmed": None, "static_camera_evidence": None,
            "background": {"decision": None, "polygons_xy": None, "source_kind": "observed_initial",
                "source_frame_index": source["processed_frame_index"],
                "source_rgb_sha256": source["decoded_rgb_sha256"],
                "excludes_arm_objects_reflections_shadows": None, "reason": None,
                "usage_status": "proposal_only_requires_action_pair_swept_region_review"},
            "initial_gripper_landmark": {"definition": "visible gripper center; reviewer must clarify ambiguity",
                "visibility": None, "xy": None, "notes": None},
            "review_status": "unreviewed", "reviewer": {"type": None, "name_or_id": None},
            "reviewed_at": None, "review_notes": None,
            "eligibility": "pending", "action_guidance_validated": False,
            "calibration_id": None}


def validate_allowed_history(candidate, initial_source, history):
    """Pin exactly frame zero and initial frame for review, never conditioning."""
    initial = candidate["observed_initial_index"]
    if initial <= 0 or not isinstance(history, list) or [h.get("processed_frame_index") for h in history] != [0, initial]:
        raise ValueError("Allowed observed history must be frame zero and the initial frame")
    for index, source in enumerate(history):
        for key in ("source_video_path", "source_video_sha256", "image_size_hw", "view_index", "semantic_camera_name"):
            if source.get(key) != initial_source[key]:
                raise ValueError("Observed-prefix source differs from the initial camera/video")
        expected_kind = "observed_prefix" if index == 0 else "observed_initial"
        if source.get("kind") != expected_kind:
            raise ValueError("Observed-prefix provenance kind is invalid")
        for key in ("decoded_rgb_sha256", "image_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", str(source.get(key, ""))):
                raise ValueError("Observed-prefix image must have source and file hashes")
        if not isinstance(source.get("image_path"), str) or not source["image_path"]:
            raise ValueError("Observed-prefix image path is missing")
    if history[1] != initial_source:
        raise ValueError("Observed-history endpoint must match the pinned initial image exactly")


def make_task(candidate, frame, image_path, image_sha256):
    task = make_task_v1(candidate, frame, image_path, image_sha256)
    history = frame.get("allowed_observed_history")
    validate_allowed_history(candidate, task["source_frame"], history)
    task.update(schema_version=2, allowed_observed_history=copy.deepcopy(history),
        allowed_observed_history_sha256=digest_json(history),
        history_usage="annotation_evidence_only_not_added_to_model_conditioning",
        native_history_conditioning_indices=list(candidate.get("native_history_conditioning_indices", [])))
    return task


def _point(point, height, width):
    if not isinstance(point, list) or len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in point):
        raise ValueError("Coordinates must be finite numeric [x,y] pairs")
    if not 0 <= point[0] < width or not 0 <= point[1] < height:
        raise ValueError("Coordinate outside the native image bounds")


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return abs(_cross(a, b, p)) < 1e-9 and min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])


def _intersects(a, b, c, d):
    ab_c, ab_d, cd_a, cd_b = _cross(a, b, c), _cross(a, b, d), _cross(c, d, a), _cross(c, d, b)
    if ab_c * ab_d < 0 and cd_a * cd_b < 0:
        return True
    return any((_on_segment(a, b, c), _on_segment(a, b, d), _on_segment(c, d, a), _on_segment(c, d, b)))


def validate_polygon(polygon, image_size_hw):
    height, width = image_size_hw
    if not isinstance(polygon, list) or len(polygon) < 3:
        raise ValueError("A background polygon needs at least three vertices")
    for point in polygon:
        _point(point, height, width)
    if len({tuple(p) for p in polygon}) != len(polygon):
        raise ValueError("Polygon vertices must be unique; do not repeat the first vertex")
    n = len(polygon)
    for i in range(n):
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            if _intersects(polygon[i], polygon[(i + 1) % n], polygon[j], polygon[(j + 1) % n]):
                raise ValueError("Polygon has crossing or touching nonadjacent edges")
    area = abs(sum(polygon[i][0] * polygon[(i + 1) % n][1] - polygon[(i + 1) % n][0] * polygon[i][1] for i in range(n))) / 2
    if area <= 0:
        raise ValueError("Polygon has zero area")
    return area


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def validate_task(task, candidate, frame, check_files=True):
    expected = make_task(candidate, frame, task["source_frame"]["image_path"], task["source_frame"]["image_sha256"])
    for key in ("schema_version", "task_id", "record_type", "case_id", "episode_id", "candidate_sha256", "eligibility", "action_guidance_validated", "calibration_id", "allowed_observed_history", "allowed_observed_history_sha256", "history_usage", "native_history_conditioning_indices"):
        if task.get(key) != expected[key]:
            raise ValueError("Immutable task field changed: " + key)
    if task["source_frame"] != expected["source_frame"]:
        raise ValueError("Initial-frame source provenance was changed or is future-derived")
    source = task["source_frame"]
    if check_files:
        from PIL import Image
        import numpy as np
        for observed in task["allowed_observed_history"]:
            image_path = resolve(observed["image_path"])
            if not image_path.is_file() or file_sha256(image_path) != observed["image_sha256"]:
                raise ValueError("Review image is missing or its file hash changed")
            with Image.open(image_path) as image:
                rgb = np.asarray(image.convert("RGB"))
            if list(rgb.shape[:2]) != observed["image_size_hw"] or hashlib.sha256(rgb.tobytes()).hexdigest() != observed["decoded_rgb_sha256"]:
                raise ValueError("Review pixels differ from the pinned observed-prefix frame")
    background = task["background"]
    for key in ("source_kind", "source_frame_index", "source_rgb_sha256", "usage_status"):
        if background.get(key) != expected["background"][key]:
            raise ValueError("Background must be derived only from the pinned initial frame")
    polygons = background["polygons_xy"]
    if polygons is not None:
        if not isinstance(polygons, list):
            raise ValueError("polygons_xy must be null or a list of polygons")
        for polygon in polygons:
            validate_polygon(polygon, source["image_size_hw"])
    landmark = task["initial_gripper_landmark"]
    if landmark["visibility"] not in (None, "visible", "occluded", "absent", "ambiguous"):
        raise ValueError("Unknown landmark visibility")
    if landmark["xy"] is not None:
        _point(landmark["xy"], *source["image_size_hw"])
        if landmark["visibility"] != "visible":
            raise ValueError("Only a visible gripper may have landmark coordinates")
    if landmark["visibility"] == "visible" and landmark["xy"] is None:
        raise ValueError("Visible landmark requires measured coordinates")
    if task["static_camera_confirmed"] is not None and type(task["static_camera_confirmed"]) is not bool:
        raise ValueError("static_camera_confirmed must be boolean or null")
    static_evidence = task["static_camera_evidence"]
    if static_evidence is not None:
        if not isinstance(static_evidence, dict) or static_evidence.get("kind") not in ("camera_metadata", "observed_history") or not _text(static_evidence.get("reference")):
            raise ValueError("Static camera evidence needs a metadata/history kind and reference")
        if static_evidence["kind"] == "observed_history":
            indices = static_evidence.get("frame_indices", [])
            allowed = {h["processed_frame_index"] for h in task["allowed_observed_history"]}
            if not indices or any(type(i) is not int or i not in allowed for i in indices):
                raise ValueError("Static camera evidence includes unavailable/future frames")
            if task["static_camera_confirmed"] and len(set(indices)) < 2:
                raise ValueError("A single initial frame cannot establish static camera motion")
    if task["static_camera_confirmed"] is True:
        if source["semantic_camera_name"] == "wrist_left":
            raise ValueError("The wrist view is not eligible for a static-image background constraint")
        if static_evidence is None:
            raise ValueError("Static-camera confirmation needs explicit evidence")
    if background["decision"] not in (None, "proposed", "unusable"):
        raise ValueError("Unknown background review decision")
    if background["decision"] == "proposed":
        if not polygons or task["static_camera_confirmed"] is not True or background["excludes_arm_objects_reflections_shadows"] is not True:
            raise ValueError("Background proposal needs polygons, static-camera evidence, and conservative exclusions")
    if background["decision"] == "unusable" and (polygons or not _text(background["reason"])):
        raise ValueError("Unusable background needs no polygons and an explicit reason")
    if task["review_status"] not in ("unreviewed", "in_progress", "human_reviewed"):
        raise ValueError("Unknown review status")
    if task["review_status"] == "unreviewed":
        if task["reviewer"] != {"type": None, "name_or_id": None} or task["reviewed_at"] is not None:
            raise ValueError("Untouched tasks must not claim reviewer identity or review time")
    if task["review_status"] == "human_reviewed":
        if task["reviewer"].get("type") != "human" or not _text(task["reviewer"].get("name_or_id")):
            raise ValueError("Claimed human review needs a human reviewer and name/identifier")
        try:
            reviewed_at = datetime.datetime.fromisoformat(task["reviewed_at"].replace("Z", "+00:00"))
        except (ValueError, AttributeError, TypeError):
            raise ValueError("Claimed human review needs an ISO-8601 review time with timezone")
        if reviewed_at.tzinfo is None or reviewed_at.utcoffset() is None:
            raise ValueError("Review time must include a timezone")
        if reviewed_at > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(minutes=5):
            raise ValueError("Review time cannot claim a future human review")
        if not all(_text(task[key]) for key in ("scene_id", "scene_identity_basis", "camera_id")):
            raise ValueError("Human review must record scene/camera identity and identity evidence")
        if task["static_camera_confirmed"] is None or landmark["visibility"] is None or background["decision"] is None:
            raise ValueError("Human review has unresolved static-camera, landmark, or background decisions")
        if not _text(landmark["definition"]):
            raise ValueError("Landmark definition must be explicit")
    return True


def validate_tasks(tasks, candidates, frames, check_files=True):
    candidates = {c["case_id"]: c for c in candidates}
    frames = {(f["case_id"], f["view_index"]): f for f in frames}
    seen, scenes = set(), {}
    for task in tasks:
        if task["task_id"] in seen:
            raise ValueError("Duplicate review task")
        seen.add(task["task_id"])
        key = (task["case_id"], task["source_frame"]["view_index"])
        if key not in frames or key[0] not in candidates:
            raise ValueError("Unknown candidate/frame in review task")
        validate_task(task, candidates[key[0]], frames[key], check_files)
        if task["review_status"] == "human_reviewed":
            if key[0] in scenes and scenes[key[0]] != task["scene_id"]:
                raise ValueError("Views of one case have conflicting physical scene identifiers")
            scenes[key[0]] = task["scene_id"]
    return {"tasks": len(tasks), "human_reviewed_tasks": sum(t["review_status"] == "human_reviewed" for t in tasks),
            "unreviewed_tasks": sum(t["review_status"] == "unreviewed" for t in tasks),
            "eligible_cases_created": 0, "action_guidance_validated": False}


def save_recorded_image(rgb, image_path):
    import numpy as np
    from PIL import Image
    image_path = Path(image_path)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    if image_path.exists():
        with Image.open(image_path) as existing:
            if not np.array_equal(np.asarray(existing.convert("RGB")), rgb):
                raise ValueError("Refusing to overwrite a changed review image")
    else:
        Image.fromarray(rgb).save(image_path)
    return display_path(image_path), file_sha256(image_path)


def prefix_contact_sheet(images, indices, case_id, view, path):
    import numpy as np
    from PIL import Image, ImageDraw
    height, width = images[0].shape[:2]
    canvas = Image.new("RGB", (2 * width, height + 64), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), f"{case_id} / view {view}: UNREVIEWED observed prefix", fill="black")
    draw.text((8, 23), "Annotation evidence only; native model conditioning unchanged", fill="#8b0000")
    for column, (rgb, index) in enumerate(zip(images, indices)):
        draw.text((column * width + 8, 43), f"Recorded frame {index}", fill="black")
        canvas.paste(Image.fromarray(rgb), (column * width, 64))
    save_recorded_image(np.asarray(canvas), path)


def prepare(candidates, frames, images_dir, prefix_images_dir, prefix_sheets_dir):
    import numpy as np
    from decord import VideoReader, cpu
    by_frame = {(f["case_id"], f["view_index"]): f for f in frames}
    images_dir = Path(images_dir).resolve()
    prefix_images_dir = Path(prefix_images_dir).resolve()
    tasks, prefix_records, previous_templates, enriched_frames = [], [], [], []
    for candidate in candidates:
        for video in candidate["videos"]:
            frame = by_frame[(candidate["case_id"], video["view_index"])]
            initial_source = source_for(candidate, frame)
            path = resolve(video["path"])
            if file_sha256(path) != video["sha256"]:
                raise ValueError("Source video changed since candidate inventory")
            reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
            initial_index = candidate["observed_initial_index"]
            if initial_index <= 0:
                raise ValueError("Two distinct observed-prefix frames require an initial index above zero")
            images = [reader[index].asnumpy() for index in (0, initial_index)]
            for rgb in images:
                if list(rgb.shape) != candidate["image_size_hw"] + [3] or not np.isfinite(rgb).all():
                    raise ValueError("Observed-prefix image has unexpected size or nonfinite pixels")
            if hashlib.sha256(images[1].tobytes()).hexdigest() != frame["decoded_rgb_sha256"]:
                raise ValueError("Decoded initial frame differs from pinned review evidence")
            draft = make_task_v1(candidate, frame, "pending", "pending")
            image_path, image_hash = save_recorded_image(images[1], images_dir / (draft["task_id"] + ".png"))
            initial_source.update(image_path=image_path, image_sha256=image_hash)
            prefix_path, prefix_hash = save_recorded_image(images[0], prefix_images_dir / (draft["task_id"] + "__frame0.png"))
            earlier_source = dict(initial_source, kind="observed_prefix", processed_frame_index=0,
                decoded_rgb_sha256=hashlib.sha256(images[0].tobytes()).hexdigest(), image_path=prefix_path, image_sha256=prefix_hash)
            history = [earlier_source, initial_source]
            enriched = dict(frame, allowed_observed_history=history)
            enriched_frames.append(enriched)
            previous_templates.append(make_task_v1(candidate, frame, image_path, image_hash))
            tasks.append(make_task(candidate, enriched, image_path, image_hash))
            sheet_path = Path(prefix_sheets_dir) / (draft["task_id"] + ".png")
            prefix_contact_sheet(images, [0, initial_index], candidate["case_id"], video["view_index"], sheet_path)
            prefix_records.append({"case_id": candidate["case_id"], "view_index": video["view_index"],
                "allowed_observed_history": history, "contact_sheet_path": display_path(sheet_path),
                "contact_sheet_sha256": file_sha256(sheet_path)})
    return tasks, prefix_records, previous_templates, enriched_frames


def serialize_tasks(tasks):
    return "".join(json.dumps(t, sort_keys=True, allow_nan=False) + "\n" for t in tasks)


def write_templates(tasks, output, previous_templates=None):
    output = Path(output)
    text = serialize_tasks(tasks)
    if output.exists() and output.read_text() != text:
        original = output.read_bytes()
        if previous_templates is None or original != serialize_tasks(previous_templates).encode():
            raise ValueError("Refusing to overwrite existing annotations; use a new output filename")
        archive = output.with_name(output.stem + ".v1" + output.suffix)
        if archive.exists() and archive.read_bytes() != original:
            raise ValueError("Existing v1 archive differs; preserve both before migration")
        if not archive.exists():
            archive.write_bytes(original)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(output)


def enrich_initial_frames(frames, prefix_metadata):
    if prefix_metadata.get("artifact_type") != "recorded_observed_prefix_review_only" or prefix_metadata.get("model_conditioning_changed") is not False or prefix_metadata.get("future_frames") is not False:
        raise ValueError("Observed-prefix metadata must be annotation-only with no future frames")
    records = {(r["case_id"], r["view_index"]): r for r in prefix_metadata["records"]}
    if len(records) != len(prefix_metadata["records"]):
        raise ValueError("Duplicate observed-prefix provenance record")
    return [dict(f, allowed_observed_history=records[(f["case_id"], f["view_index"])]["allowed_observed_history"]) for f in frames]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=ROOT / "manifests/candidates.jsonl")
    parser.add_argument("--initial-frame-metadata", type=Path, default=ROOT / "annotations/candidate_initial_frames.json")
    parser.add_argument("--images-dir", type=Path, default=ROOT / "annotations/initial_views")
    parser.add_argument("--prefix-images-dir", type=Path, default=ROOT / "annotations/observed_prefix")
    parser.add_argument("--prefix-sheets-dir", type=Path, default=ROOT / "annotations/observed_prefix_sheets")
    parser.add_argument("--prefix-metadata", type=Path, default=ROOT / "annotations/observed_prefix_frames.json")
    parser.add_argument("--output", type=Path, default=ROOT / "annotations/review_tasks.jsonl")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--validate", type=Path, help="Validate a JSONL or formatted JSON-array working copy without changing files")
    action.add_argument("--format-for-editing", type=Path, metavar="INPUT",
                        help="Copy JSONL/JSON into an indented JSON array; requires --output NAME.json")
    args = parser.parse_args(argv)
    if args.format_for_editing:
        tasks = read_jsonl(args.format_for_editing)
        write_editable_tasks(tasks, args.output)
        print(json.dumps({"output": str(args.output), "tasks": len(tasks),
                          "operation": "formatting_only_values_and_review_statuses_preserved"}, indent=2))
        return
    candidates = read_jsonl(args.candidates)
    metadata = json.loads(args.initial_frame_metadata.read_text())
    if metadata.get("model_outputs") is not False or metadata.get("future_frames_displayed") is not False:
        raise ValueError("Only recorded initial-frame metadata is permitted")
    frames = metadata["frames"]
    if args.validate:
        tasks = read_jsonl(args.validate)
        frames = enrich_initial_frames(frames, json.loads(args.prefix_metadata.read_text()))
    else:
        tasks, prefix_records, previous_templates, frames = prepare(candidates, frames, args.images_dir,
            args.prefix_images_dir, args.prefix_sheets_dir)
        validate_tasks(tasks, candidates, frames)
        write_templates(tasks, args.output, previous_templates=previous_templates)
        prefix_metadata = {"artifact_type": "recorded_observed_prefix_review_only", "schema_version": 2,
            "model_conditioning_changed": False, "future_frames": False, "review_status": "unreviewed", "records": prefix_records}
        text = json.dumps(prefix_metadata, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.prefix_metadata.exists() and args.prefix_metadata.read_text() != text:
            raise ValueError("Observed-prefix provenance already exists with different content")
        args.prefix_metadata.parent.mkdir(parents=True, exist_ok=True)
        args.prefix_metadata.write_text(text)
    print(json.dumps(validate_tasks(tasks, candidates, frames), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
