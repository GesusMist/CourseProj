#!/usr/bin/env python3
"""Render a validated native run and its identical-latent decoder diagnostic.

No ranking, guidance improvement or human-review status is inferred. The first
slot is current time and excluded from the decoder-difference table.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CAMERAS = ["exterior_1_left", "exterior_2_left", "wrist_left"]


def decoder_rows(legacy_raw, safe_raw, frame_indices):
    import numpy as np
    if legacy_raw.shape != safe_raw.shape or legacy_raw.ndim != 5 or legacy_raw.shape[:3] != (3, 5, 3):
        raise ValueError("Expected matching [3 views,5 slots,3 channels,H,W] arrays")
    if not np.isfinite(legacy_raw).all() or not np.isfinite(safe_raw).all():
        raise ValueError("Nonfinite decoder inputs")
    legacy = np.clip(legacy_raw.astype(np.float32) / 2 + .5, 0, 1)
    safe = np.clip(safe_raw.astype(np.float32) / 2 + .5, 0, 1)
    rows = []
    for view, camera in enumerate(CAMERAS):
        for slot in range(1, 5):
            rows.append({"view_index": view, "camera": camera, "slot": slot,
                "processed_frame_index": int(frame_indices[slot]), "relative_seconds": slot / 5,
                "mae_raw_vae": float(np.abs(safe_raw[view, slot].astype(np.float32) - legacy_raw[view, slot].astype(np.float32)).mean()),
                "mae_clamped_float01": float(np.abs(safe[view, slot] - legacy[view, slot]).mean()),
                "comparison": "same_unguided_latents_sequence_safe_vs_legacy_decoder",
                "review_status": "unreviewed"})
    return rows, legacy, safe


def render(run_dir, output, repeat=0):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from causal_guidance.backbone.ctrl_world_adapter import validate_native_artifacts
    from causal_guidance.utils.provenance import atomic_json
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    if output == run_dir or run_dir in output.parents:
        raise ValueError("Review artifacts must be outside the immutable run directory")
    record = json.loads((run_dir / "run.json").read_text())
    if record.get("status") != "completed" or record.get("evidence_type") != "model_native_smoke":
        raise ValueError("Review requires a completed native application run, not scheduler status alone")
    metrics = validate_native_artifacts(run_dir)
    if repeat < 0 or repeat >= metrics["repeats"]:
        raise ValueError("Repeat index outside saved repetitions")
    output.mkdir(parents=True, exist_ok=True)
    source = run_dir / f"repeat_{repeat:02d}"
    with np.load(source / "native_arrays.npz", allow_pickle=False) as arrays:
        original = arrays["reference_original_uint8"]
        reconstructed = arrays["reference_vae_uint8"]
        indices = arrays["frame_indices"]
    with np.load(source / "decoder_diagnostic.npz", allow_pickle=False) as arrays:
        rows, legacy, safe = decoder_rows(arrays["legacy_raw_vae"], arrays["sequence_safe_raw_vae"], indices)
    csv_path = output / "decoder_future_slot_mae.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    tile_w, tile_h, label_w = 192, 115, 180
    header, group_title, row_gap = 98, 30, 5
    group_height = group_title + 4 * (tile_h + row_gap)
    canvas = Image.new("RGB", (label_w + 5 * tile_w, header + 3 * group_height), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default(size=15); small = ImageFont.load_default(size=12)
    except TypeError:
        font = small = ImageFont.load_default()
    draw.text((10, 8), f"Native replay {metrics['episode_id']} start{metrics['start_idx']} | repeat {repeat} | seed {metrics['seeds'][0]}", fill="black", font=font)
    draw.text((10, 30), "UNREVIEWED | Decoder-only diagnostic: both generated rows use identical unguided latents.", fill="#a71919", font=font)
    draw.text((10, 52), "Recorded original and VAE-reconstructed references are separate rows. No paired-action/guidance experiment.", fill="#333333", font=small)
    for slot in range(5):
        label = "slot 0 CURRENT" if slot == 0 else f"slot {slot} FUTURE +{slot/5:.1f}s"
        draw.text((label_w + tile_w * slot + 4, 76), label, fill="#a71919" if slot == 0 else "black", font=small)
    legacy_display = (legacy.transpose(0,1,3,4,2) * 255).astype(np.uint8)
    safe_display = (safe.transpose(0,1,3,4,2) * 255).astype(np.uint8)
    row_types = [("Recorded original", original), ("VAE ref / legacy", reconstructed),
                 ("Generated / legacy", legacy_display), ("Same latent / safe", safe_display)]
    for view, camera in enumerate(CAMERAS):
        group_y = header + view * group_height
        draw.text((10, group_y + 5), f"View {view}: {camera}", fill="black", font=font)
        for row, (label, data) in enumerate(row_types):
            y = group_y + group_title + row * (tile_h + row_gap)
            draw.text((10, y + 42), label, fill="black", font=font)
            for slot in range(5):
                image = Image.fromarray(data[view, slot]).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
                canvas.paste(image, (label_w + tile_w * slot, y))
    sheet_path = output / "native_decoder_contact_sheet.png"
    canvas.save(sheet_path)
    view_means = [{"view_index": view, "camera": camera,
        "future_slot_count": 4, "mean_mae_clamped_float01": sum(r["mae_clamped_float01"] for r in rows if r["view_index"] == view) / 4,
        "mean_mae_raw_vae": sum(r["mae_raw_vae"] for r in rows if r["view_index"] == view) / 4}
        for view, camera in enumerate(CAMERAS)]
    summary = {"artifact_type": "native_decoder_only_review", "source_run": str(run_dir),
        "repeat": repeat, "seed": metrics["seeds"][0], "episode_id": metrics["episode_id"],
        "review_status": "unreviewed", "gate_g0": metrics["gate_g0"],
        "excluded_current_slot": 0, "included_future_slots": [1,2,3,4],
        "view_means": view_means,
        "interpretation": "Absolute difference between two decoding policies applied to identical unguided latents. It measures decoding sensitivity, not guidance gains, predictive accuracy or visual superiority.",
        "rendering": "Generated rows use identical FP32 (raw VAE/2+.5), clamp[0,1], uint8 truncation. This may differ slightly from native BF16 display rounding. Original reference rows are kept separate.",
        "source_files": {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in ("native_arrays.npz", "decoder_diagnostic.npz")},
        "outputs": {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in (csv_path.name, sheet_path.name)}}
    atomic_json(output / "summary.json", summary)
    (output / "README.txt").write_text(summary["interpretation"] + "\n\n" + summary["rendering"] + "\n\nUNREVIEWED: rendering is not human quality or eligibility review.\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/environment/native_review")
    parser.add_argument("--repeat", type=int, default=0)
    args = parser.parse_args(argv)
    summary = render(args.run, args.output, args.repeat)
    print(json.dumps({"output": str(args.output), "review_status": summary["review_status"],
        "decoder_comparison_rows": 12, "human_review_completed": False}))


if __name__ == "__main__":
    main()
