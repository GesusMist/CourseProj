#!/usr/bin/env python3
"""Inventory official examples as pending candidates; never promote eligibility.

This command does not edit dev_cases.jsonl or test_cases.jsonl. The optional
contact sheet contains recorded initial frames only, with no inferred landmarks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PINNED_REVISION = "99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d"
START_INDICES = {"899": 8, "18599": 14, "199": 8, "1799": 23}
CAMERA_ORDER = ["exterior_1_left", "exterior_2_left", "wrist_left"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def display_path(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(Path(path).resolve())


def inventory(upstream_root):
    upstream_root = Path(upstream_root).resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(upstream_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != PINNED_REVISION:
        raise ValueError("Candidate inventory requires the audited upstream revision")
    dataset = upstream_root / "dataset_example/droid_subset"
    candidates = []
    for episode, start in sorted(START_INDICES.items(), key=lambda item: int(item[0])):
        annotation_path = dataset / "annotation/val" / (episode + ".json")
        annotation = json.loads(annotation_path.read_text())
        states = annotation["states"]
        if start + 4 >= len(states):
            raise ValueError("Candidate requires padded future frames: " + episode)
        expected = [p + [g] for p, g in zip(
            annotation["observation.state.cartesian_position"][::3],
            annotation["observation.state.gripper_position"][::3],
        )]
        if states != expected:
            raise ValueError("Processed states do not match source stride3: " + episode)
        if len(annotation["videos"]) != 3:
            raise ValueError("Expected exactly three views")
        videos = []
        for index, entry in enumerate(annotation["videos"]):
            path = (dataset / entry["video_path"]).resolve()
            if dataset not in path.parents or not path.is_file():
                raise ValueError("Missing or invalid video path")
            videos.append({"view_index": index, "semantic_camera_name": CAMERA_ORDER[index],
                "camera_serial": None, "path": display_path(path),
                "bytes": path.stat().st_size, "sha256": digest(path)})
        candidates.append({
            "record_type": "candidate_only_not_eligible_case",
            "case_id": f"official_{episode}_start{start}",
            "scene_id": None, "scene_identity_review": "pending",
            "episode_id": episode,
            "dataset_version": "official_Ctrl-World_droid_subset@" + revision,
            "source_dataset_family": "DROID",
            "annotation_path": display_path(annotation_path),
            "annotation_sha256": digest(annotation_path),
            "observed_initial_index": start,
            "observed_history_indices": [start],
            "native_history_conditioning_indices": [start] * 6,
            "native_history_policy": "official_initial_frame_repeated_six_times",
            "prediction_indices": list(range(start, start + 5)),
            "future_indices": list(range(start + 1, start + 5)),
            "future_slots": [1, 2, 3, 4],
            "source_raw_observation_indices": [3 * i for i in range(start, start + 5)],
            "acquisition_timestamps": None,
            "nominal_relative_prediction_seconds": [0.0, 0.2, 0.4, 0.6, 0.8],
            "sampling_interval_seconds": 0.2,
            "sampling_interval_evidence": "extract_latent.py:98,103; container audit in docs/environment/example_metadata_audit.json",
            "processed_video_fps": 5.0,
            "model_conditioning_fps": 7,
            "native_mosaic_export_fps": 4,
            "camera_ids": None,
            "semantic_view_order": CAMERA_ORDER,
            "camera_order_evidence": "dataset_example/extract_latent.py:68-71",
            "static_external_camera_verified": None,
            "videos": videos,
            "image_size_hw": [192, 320],
            "image_transforms": {"resize": "bilinear_align_corners_false", "output_size_hw": [192, 320],
                "original_image_size_hw": None, "evidence": "dataset_example/extract_latent.py:93-103"},
            "initial_state": states[start],
            "state_semantics": "measured Cartesian position/orientation plus gripper position; not raw action commands",
            "instruction": annotation["texts"][0],
            "action_pairs": [],
            "calibration_id": None, "mask_ids": None,
            "initial_gripper_landmark": None,
            "split": None, "proposed_split": "dev",
            "eligibility": "pending", "review_status": "unreviewed",
            "review_evidence": None,
            "pending_checks": ["physical_scene_identity", "static_external_camera", "visible_gripper",
                "noncontact_motion", "action_pair_validity", "conservative_mask", "calibration_or_locality_fallback"],
            "metadata_checks": {"states_match_stride3_observations": True,
                "future_padding_required": False, "annotation_frame_count": len(states)},
        })
    return candidates


def write_candidates(candidates, output):
    output = Path(output).resolve()
    if output.name in {"dev_cases.jsonl", "test_cases.jsonl"}:
        raise ValueError("Candidate inventory must not overwrite eligible manifests")
    output.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(c, sort_keys=True, allow_nan=False) + "\n" for c in candidates)
    temp = output.with_suffix(output.suffix + ".tmp")
    temp.write_text(text)
    temp.replace(output)


def contact_sheet(candidates, output):
    """Decode only observed initial frames. No model, future-frame or tracker input."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from decord import VideoReader, cpu

    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    width, tile_height, header = 960, 236, 78
    canvas = Image.new("RGB", (width, header + tile_height * len(candidates)), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=16)
        small = ImageFont.load_default(size=13)
    except TypeError:
        font = small = ImageFont.load_default()
    draw.text((12, 9), "Recorded initial observations - pending development candidates", fill="black", font=font)
    draw.text((12, 32), "UNREVIEWED: no eligibility, mask, landmark or calibration annotations", fill="#a71919", font=font)
    draw.text((12, 55), "Only each case's initial frame is displayed. These are recorded inputs, not generated outputs.", fill="#333333", font=small)
    evidence = []
    for row, case in enumerate(candidates):
        y = header + row * tile_height
        draw.text((10, y), case["case_id"] + " | physical scene unknown | unreviewed", fill="black", font=font)
        for column, video in enumerate(case["videos"]):
            path = Path(video["path"])
            if not path.is_absolute(): path = ROOT / path
            reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
            frame = reader[case["observed_initial_index"]].asnumpy()
            if frame.shape != (192, 320, 3) or not np.isfinite(frame).all():
                raise ValueError("Unexpected decoded initial frame")
            canvas.paste(Image.fromarray(frame), (column * 320, y + 42))
            draw.text((column * 320 + 8, y + 23), video["semantic_camera_name"] + " | index " + str(case["observed_initial_index"]), fill="#333333", font=small)
            evidence.append({"case_id": case["case_id"], "view_index": column,
                "processed_frame_index": case["observed_initial_index"],
                "source_video_sha256": video["sha256"], "decoded_rgb_sha256": hashlib.sha256(frame.tobytes()).hexdigest()})
    canvas.save(output)
    output.with_suffix(".json").write_text(json.dumps({"artifact_type": "recorded_initial_frame_review_sheet",
        "review_status": "unreviewed", "model_outputs": False, "future_frames_displayed": False,
        "frames": evidence, "sheet_sha256": digest(output)}, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, default=ROOT / "third_party/Ctrl-World")
    parser.add_argument("--output", type=Path, default=ROOT / "manifests/candidates.jsonl")
    parser.add_argument("--contact-sheet", type=Path)
    args = parser.parse_args(argv)
    candidates = inventory(args.upstream_root)
    write_candidates(candidates, args.output)
    if args.contact_sheet:
        contact_sheet(candidates, args.contact_sheet)
    print(json.dumps({"candidate_records": len(candidates), "eligible_records_created": 0,
        "verified_physical_scenes": 0, "output": display_path(args.output),
        "contact_sheet": display_path(args.contact_sheet) if args.contact_sheet else None}))


if __name__ == "__main__":
    main()
