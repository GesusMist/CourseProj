#!/usr/bin/env python3
"""Build an offline, provenance-labelled case atlas from saved development runs.

This renders existing arrays/videos; it performs no model inference and creates no
human review labels. Every campaign retains its own setting/case/seed identities.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import shutil
import sys
import tarfile
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_pilot import file_hash, load_pair, source_contract

METHOD_LABELS = {"M0": "Unguided", "B_anchor": "Independent anchor", "M2": "Paired locality"}
SHORT_LABELS = {"M0": "M0", "B_anchor": "Anchor", "M2": "M2"}
METHOD_ORDER = {key: i for i, key in enumerate(METHOD_LABELS)}
IDENTITY_FIELDS = ("campaign_id", "setting_signature", "case_id", "seed", "method")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def resolve(path):
    path = Path(path)
    return (path if path.is_absolute() else ROOT / path).resolve()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def pair_identity(campaign_id, metadata):
    if not isinstance(campaign_id, str) or not campaign_id:
        raise ValueError("A nonempty campaign identity is required")
    identity = dict(campaign_id=campaign_id,
                    setting_signature=digest(metadata.get("settings", {})),
                    case_id=metadata["case_id"], seed=metadata["seed"], method=metadata["method"])
    return identity


def group_identity(identity):
    return {key: value for key, value in identity.items() if key != "method"}


def review_and_source(case, defaults, metadata):
    """Require an explicit factual flag; FPS or a reference array cannot imply it."""
    merged = {**defaults, **case}
    factual = merged.get("factual_reference_validated") is True
    labels = merged.get("branch_labels") or metadata.get("branch_labels")
    if labels is None:
        labels = {"a": "Branch A", "b": "Branch B"}
    if not isinstance(labels, dict) or any(not isinstance(labels.get(k), str) for k in ("a", "b")):
        raise ValueError("branch_labels must contain text labels a and b")
    fps = merged.get("nominal_source_fps", merged.get("source_video_fps"))
    if fps is not None and (type(fps) not in (float, int) or not np.isfinite(fps) or fps <= 0):
        raise ValueError("Source FPS must be a positive finite number or unknown")
    indices = merged.get("prediction_indices", merged.get("frame_indices"))
    if indices is None and factual and type(merged.get("start_idx")) is int:
        indices = list(range(merged["start_idx"], merged["start_idx"] + 5))
    if indices is not None and (len(indices) != 5 or any(type(i) is not int for i in indices)):
        raise ValueError("Source prediction indices must contain five integers")
    return dict(
        factual_reference_validated=factual,
        source_role=merged.get("source_role", "source_provenance_unspecified"),
        nominal_source_fps=fps,
        physical_timing_verified=merged.get("physical_timing_verified") is True,
        prediction_indices=indices,
        input_review_type=merged.get("input_review_type", "not_recorded_in_atlas_metadata"),
        mask_review_type=merged.get("mask_review_type", "not_recorded_in_atlas_metadata"),
        physical_scene_independence_verified=merged.get("physical_scene_independence_verified") is True,
        branch_labels=labels,
        action_family=merged.get("action_family", "not_recorded_in_atlas_metadata"),
        translation_magnitude_m=merged.get("translation_magnitude_m"),
        source_task_ids=merged.get("source_task_ids", []),
        max_normalized_action_difference=merged.get("action_pair", {}).get("max_normalized_difference"),
        source_notes=merged.get("source_notes", []),
    )


def checked_artifact(folder, metadata, name):
    folder = Path(folder).resolve()
    artifact = (folder / name).resolve()
    if folder not in artifact.parents:
        raise ValueError("Artifact path escapes its immutable pair directory")
    entries = {item["path"]: item for item in metadata.get("artifacts", [])}
    if name not in entries or file_hash(artifact) != entries[name].get("sha256"):
        raise ValueError("Missing or mismatched saved artifact: " + name)
    return artifact


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for path in (Path("/usr/share/fonts/truetype/dejavu") / name,
                 Path("/usr/share/fonts/dejavu") / name):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:
            return ImageFont.load_default()


def rgb_image(chw):
    array = np.asarray(chw)
    if array.ndim != 3 or array.shape[0] != 3 or not np.isfinite(array).all():
        raise ValueError("Images must be finite channel-first RGB")
    if array.min() < 0 or array.max() > 1:
        raise ValueError("Display image is outside saved float01 bounds")
    return Image.fromarray((array.transpose(1, 2, 0) * 255).astype(np.uint8))


def input_with_contour(initial, mask):
    """Return a display copy: only the provided input receives an ROI contour."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != initial.shape[-2:]:
        raise ValueError("Mask and input dimensions differ")
    interior = mask.copy()
    interior[1:] &= mask[:-1]
    interior[:-1] &= mask[1:]
    interior[:, 1:] &= mask[:, :-1]
    interior[:, :-1] &= mask[:, 1:]
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    edge = mask & ~interior
    display = np.asarray(initial).copy()
    display[:, edge] = np.array([0., 1., 0.])[:, None]
    return rgb_image(display)


def source_rows(arrays, view, policy):
    rows = [("Initial\n(repeated)", np.repeat(arrays["initial"][view][None], 5, axis=0), "input")]
    if policy["factual_reference_validated"]:
        if "factual_reference" not in arrays:
            raise ValueError("Validated factual policy requires saved original reference arrays")
        if not np.array_equal(arrays["factual_reference"][view, 0], arrays["initial"][view]):
            raise ValueError("Factual current frame differs from the recorded initial input")
        rows.append(("Factual\nreplay", arrays["factual_reference"][view], "factual"))
    return rows


def contact_sheet(group, entries, view):
    first = entries[0][1]
    policy = group["source"]
    rows = source_rows(first, view, policy)
    for metadata, arrays in entries:
        label = SHORT_LABELS[metadata["method"]]
        rows.extend([(label + " / A", arrays["generated_a"][view], "generated"),
                     (label + " / B", arrays["generated_b"][view], "generated")])
    width, height = 1530, 1980  # Letter at 180 dpi; one unit per page.
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((38, 25), f"{group['case_id']} | seed {group['seed']} | view {view}", fill="#14263d", font=font(31, True))
    action_labels = f"A: {policy['branch_labels']['a']}    B: {policy['branch_labels']['b']}"
    if policy.get("translation_magnitude_m") is not None:
        action_labels += f" | requested magnitude {policy['translation_magnitude_m']:g} m"
    lines = [f"{group['campaign_label']} | setting {group['setting_signature'][:12]}",
             f"Setup label: {group['scene_id']} (physical independence unverified)",
             action_labels]
    for line, y in zip(lines, (72, 102, 132)):
        draw.text((38, y), textwrap.shorten(line, width=116, placeholder="…"), fill="#263747", font=font(22))
    start_x, tile_w, tile_h, row_h, top = 210, 256, 154, 188, 224
    indices = policy["prediction_indices"]
    for slot in range(5):
        title = "CURRENT 0" if slot == 0 else f"FUTURE {slot}"
        if policy["factual_reference_validated"] and indices:
            title += f" | src {indices[slot]}"
        draw.text((start_x + slot * tile_w + 3, 184), title, fill="#273849", font=font(21, True))
    for index, (label, sequence, role) in enumerate(rows):
        y = top + index * row_h
        draw.multiline_text((38, y + 45), label, fill="#14263d", font=font(24, True), spacing=7)
        for slot in range(5):
            picture = input_with_contour(sequence[slot], first["mask"]) if (
                role == "input" and slot == 0 and view == group["selected_view"]) else rgb_image(sequence[slot])
            picture = picture.resize((tile_w - 4, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(picture, (start_x + slot * tile_w, y))
    footer_y = top + len(rows) * row_h + 5
    fps = policy["nominal_source_fps"]
    notes = [
        "Input repeated only as a display reference. Green contour appears only on the selected-view input.",
        "Generated images are unmarked. The atlas does not create human ratings or calibrated action judgments.",
        ("Factual replay uses original saved frames; the modified branch has no recorded counterfactual reference."
         if policy["factual_reference_validated"] else
         "Initial-snapshot stratum: no verified factual future; no factual row, PSNR, or SSIM is shown."),
        f"Source container FPS: {fps if fps else 'unknown'}; physical action/observation timing is " +
        ("documented in source metadata." if policy["physical_timing_verified"] else "unverified."),
        "Input review: " + policy["input_review_type"].replace("_", " "),
        "Mask review: " + policy["mask_review_type"].replace("_", " "),
    ]
    for line in notes:
        for wrapped in textwrap.wrap(line, width=137):
            draw.text((38, footer_y), wrapped, fill="#435363", font=font(19))
            footer_y += 25
    if footer_y > height - 12:
        raise ValueError("Casebook text exceeds its printable page; shorten campaign/provenance labels")
    return canvas



def presentation_pages(data, selection, output):
    """Render an explicit outcome-aware selection; never call it aggregate evidence."""
    items = selection.get("selections", [])
    if not 5 <= len(items) <= 7:
        raise ValueError("A short presentation requires 5--7 explicitly selected case pages")
    groups = {group["id"]: group for group in data["groups"]}
    seen, rows, paths = set(), [], []
    for number, item in enumerate(items, 2):
        unit, view = item.get("unit_id"), item.get("view")
        if unit not in groups or type(view) is not int or view not in range(3):
            raise ValueError("Presentation selection must identify an existing composite unit and view")
        if (unit, view) in seen or not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
            raise ValueError("Presentation selections need distinct unit/view identities and explicit rationales")
        seen.add((unit, view)); group = groups[unit]
        contact = output / group["views"][str(view)]["contact_sheet"]
        paths.append(contact)
        rows.append({"page": number, "unit_id": unit, "view": view,
                     "campaign_id": group["campaign_id"], "campaign_kind": group["campaign_kind"],
                     "setting_signature": group["setting_signature"], "case_id": group["case_id"],
                     "seed": group["seed"], "scene_id": group["scene_id"],
                     "rationale": item["rationale"], "selection_criterion": item.get("selection_criterion"),
                     "factual_reference_validated": group["source"]["factual_reference_validated"],
                     "contact_sheet": str(contact.relative_to(output)), "contact_sha256": file_hash(contact),
                     "viewer": f"index.html#unit={unit}&view={view}",
                     "pair_ids": [m["pair_id"] for m in group["methods"]]})
    disclaimer = ("Illustrative, outcome-aware selection for a talk; not aggregate evidence or a human quality ranking. "
                  "The complete campaign table and atlas retain every valid unit. New windows, seeds, and settings "
                  "are not independent physical scenes. Factual references appear only for validated recorded replay.")
    cover = Image.new("RGB", (1530, 1980), "white"); draw = ImageDraw.Draw(cover)
    draw.text((60, 50), "Milestone 2: selected case walkthrough", fill="#14263d", font=font(41, True))
    y = 125
    def paragraph(text, size=25, color="#263747", width=105):
        nonlocal y
        for line in textwrap.wrap(text, width=width):
            draw.text((60, y), line, fill=color, font=font(size)); y += size + 10
        y += 13
    paragraph(disclaimer, 26, width=99)
    for row in rows:
        paragraph(f"Page {row['page']}: {row['case_id']} | seed {row['seed']} | view {row['view']}", 28, width=96)
        paragraph(f"{row['campaign_id']}: {row['rationale']}", 24, width=108)
    paragraph("Open the local index.html for playable saved videos and every camera view. The accompanying walkthrough.md links directly to these composite case identities. Input review provenance is distinct from generated-output review; this artifact adds no human ratings.", 24, width=108)
    if y > 1930:
        raise ValueError("Presentation cover overflow; shorten selection rationales")
    cover_path = output / "presentation_cover.png"; cover.save(cover_path)
    write_json(output / "presentation_index.json", {"schema_version": 1, "selection_type": "illustrative_outcome_aware_not_aggregate", "disclaimer": disclaimer, "selections": rows})
    text = ["# Presentation walkthrough", "", disclaimer, "", "Use the selected casebook for a short talk, then the complete atlas for checking every unit.", ""]
    for row in rows:
        text += [f"{row['page'] - 1}. **{row['case_id']}, seed {row['seed']}, view {row['view']}** — {row['rationale']}",
                 f"   Campaign: `{row['campaign_id']}`; setting: `{row['setting_signature']}`. [Open videos]({row['viewer']}) · [Contact sheet]({row['contact_sheet']}).", ""]
    text += ["Selection rationale is disclosed in presentation_index.json. It is separate from aggregate comparison and does not establish action correctness or visual preference.", ""]
    (output / "walkthrough.md").write_text("\n".join(text))
    return [cover_path] + paths


def video_metadata(path):
    try:
        from decord import VideoReader, cpu
        video = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        frames, fps = len(video), float(video.get_avg_fps())
        if frames != 5 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Saved display video must have five frames and valid FPS")
        return {"frames": frames, "fps": fps, "verified_by": "decord_container_metadata"}
    except ImportError:
        return {"frames": None, "fps": None, "verified_by": "unavailable_no_timing_assumption"}


def copy_verified(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if file_hash(source) != file_hash(destination):
        raise ValueError("Copied display asset differs from its immutable source")


def archived_cohort(run, record):
    """Read only the executed cohort bytes; never upgrade labels from live files."""
    snapshot = run / "source_snapshot.tar.gz"
    name = record["config"]["cohort"]
    with tarfile.open(snapshot, "r:gz") as archive:
        matches = [member for member in archive.getmembers() if member.name == name and member.isfile()]
        if len(matches) != 1:
            raise ValueError("Source snapshot must contain one exact cohort file")
        content = archive.extractfile(matches[0]).read()
    if hashlib.sha256(content).hexdigest() != record.get("cohort_sha256"):
        raise ValueError("Archived cohort hash differs from executed run")
    cohort = json.loads(content)
    cases = cohort["cases"] if isinstance(cohort, dict) else cohort
    by_id = {case["case_id"]: case for case in cases}
    if len(by_id) != len(cases):
        raise ValueError("Archived cohort repeats case identities")
    return by_id, {"path": str(snapshot), "sha256": file_hash(snapshot),
                   "cohort_member": name, "cohort_sha256": record["cohort_sha256"]}


def load_case(run, case_id, seed, campaign, frozen_cases):
    provenance_path = run / "inputs" / f"{case_id}_seed{seed}" / "provenance.json"
    if provenance_path.exists():
        provenance = read_json(provenance_path)
        case = provenance.get("case", {})
        if case.get("case_id") != case_id or canonical(case) != canonical(frozen_cases.get(case_id)):
            raise ValueError("Input provenance differs from the executed archived cohort")
        return case, {"path": str(provenance_path), "sha256": file_hash(provenance_path),
                      "archived_case_sha256": digest(case)}
    raise ValueError("Missing input provenance for " + case_id)


def metric_lookup(campaign, run):
    if not campaign.get("analysis_summary"):
        return {}, {}, None
    path = resolve(campaign["analysis_summary"])
    summary = read_json(path)
    source_run = summary.get("source_runs")
    if not isinstance(source_run, str) or resolve(source_run) != run:
        raise ValueError("Metric summary belongs to a different campaign source run")
    if summary.get("evidence_type") == "synthetic_test_only":
        raise ValueError("Synthetic metric summaries cannot enter the atlas")
    verified = {}
    for entry in summary.get("provenance", []):
        key = str(resolve(entry["metadata_path"]))
        if key in verified:
            raise ValueError("Metric summary repeats pair provenance")
        verified[key] = entry["metadata_sha256"]
    rows = {}
    for row in summary.get("rows", []):
        if row.get("analysis_status") != "valid":
            continue
        key = (row["case_id"], row["seed"], row["method"])
        if key in rows:
            raise ValueError("Metric summary repeats a valid case/seed/method identity")
        rows[key] = row
    return rows, verified, {"kind": "analysis_summary", "path": str(path),
                            "sha256": file_hash(path), "source_runs": str(run)}


def build(manifest_path, output):
    manifest_path, output = resolve(manifest_path), resolve(output)
    specification = read_json(manifest_path)
    campaigns = specification.get("campaigns", [])
    ids = [c["campaign_id"] for c in campaigns]
    if not campaigns or len(set(ids)) != len(ids):
        raise ValueError("Atlas needs distinct campaign IDs")
    groups, statuses, campaign_data, provenance = {}, [], [], []
    identities = set()
    for order, campaign in enumerate(campaigns):
        run = resolve(campaign["run_path"])
        if output == run or run in output.parents:
            raise ValueError("Atlas output must stay outside immutable run artifacts")
        record = read_json(run / "run.json")
        if record.get("evidence_type") == "synthetic_test_only" or record.get("holdout_consumed") is True:
            raise ValueError("Atlas refuses synthetic fixtures or consumed holdout campaigns")
        if record.get("config", {}).get("split") != "dev":
            raise ValueError("Atlas accepts development runs only")
        campaign_data.append({"campaign_id": campaign["campaign_id"], "label": campaign.get("label", campaign["campaign_id"]),
                              "kind": campaign.get("kind", "unspecified"), "notes": campaign.get("notes", []),
                              "run_id": record.get("run_id"), "run_status": record.get("status")})
        provenance.append({"path": str(run / "run.json"), "sha256": file_hash(run / "run.json")})
        frozen_cases, snapshot_provenance = archived_cohort(run, record)
        provenance.append(snapshot_provenance)
        lookup, verified_metrics, analysis_provenance = metric_lookup(campaign, run)
        if analysis_provenance:
            analysis_provenance["atlas_copy"] = "analysis/" + digest(campaign["campaign_id"])[:24] + ".json"
            provenance.append(analysis_provenance)
            campaign_data[-1]["analysis_summary_path"] = analysis_provenance["atlas_copy"]
            campaign_data[-1]["analysis_summary_sha256"] = analysis_provenance["sha256"]
        for path in sorted(run.glob("*/pair.json")):
            metadata = read_json(path)
            if metadata.get("stage") == "equivalence" and not campaign.get("include_equivalence", False):
                statuses.append({"campaign_id": campaign["campaign_id"], "pair": str(path), "status": "equivalence_excluded"})
                continue
            if campaign.get("case_ids") and metadata.get("case_id") not in campaign["case_ids"]:
                continue
            if campaign.get("seeds") is not None and metadata.get("seed") not in campaign["seeds"]:
                continue
            identity = pair_identity(campaign["campaign_id"], metadata)
            full_key = canonical(identity)
            if full_key in identities:
                raise ValueError("Duplicate composite pair identity; do not pool repeated campaign settings")
            identities.add(full_key)
            statuses.append({**identity, "pair": str(path), "status": metadata.get("status", "unknown")})
            if metadata.get("status") != "completed":
                continue
            gid = digest(group_identity(identity))[:24]
            case, input_provenance = load_case(run, metadata["case_id"], metadata["seed"], campaign, frozen_cases)
            if source_contract(metadata) != source_contract(case):
                raise ValueError("Pair source/action contract differs from the executed archived cohort")
            policy = review_and_source(case, campaign.get("defaults", {}), metadata)
            if case.get("mask_sha256") != metadata.get("matched_inputs", {}).get("mask_sha256"):
                raise ValueError("Pair mask identity differs from the executed cohort")
            if case.get("scene_id") != metadata.get("scene_id") or case.get("selected_view") != metadata.get("selected_view"):
                raise ValueError("Case provenance and generated pair view/setup differ")
            if gid not in groups:
                groups[gid] = {**group_identity(identity), "id": gid, "campaign_label": campaign_data[-1]["label"],
                               "campaign_kind": campaign_data[-1]["kind"], "scene_id": metadata["scene_id"],
                               "selected_view": metadata["selected_view"], "source": policy,
                               "input_provenance": input_provenance, "settings": metadata.get("settings", {}),
                               "order": order, "records": [], "matched_inputs": metadata.get("matched_inputs")}
            group = groups[gid]
            if group["matched_inputs"] != metadata.get("matched_inputs") or group["source"] != policy:
                raise ValueError("Compared methods do not share identical input/action/mask provenance")
            metrics = lookup.get((metadata["case_id"], metadata["seed"], metadata["method"]))
            if metrics is not None and verified_metrics.get(str(path)) != file_hash(path):
                raise ValueError("Metric summary does not match immutable pair metadata")
            group["records"].append({"path": path, "identity": identity, "metrics": metrics})
    if not groups:
        raise ValueError("No completed development pairs are available to display")
    output.mkdir(parents=True, exist_ok=True)
    for source in provenance:
        if source.get("kind") == "analysis_summary":
            if file_hash(Path(source["path"])) != source["sha256"]:
                raise ValueError("Analysis summary changed during atlas preparation")
            copy_verified(Path(source["path"]), output / source["atlas_copy"])
    rendered, pdf_pages, baseline_pages = [], [], []
    for group in sorted(groups.values(), key=lambda g: (g["order"], g["case_id"], g["seed"], g["setting_signature"])):
        asset_dir = output / "assets" / group["id"]
        asset_dir.mkdir(parents=True, exist_ok=True)
        entries, methods = [], []
        for item in sorted(group.pop("records"), key=lambda item: METHOD_ORDER.get(item["identity"]["method"], 99)):
            path = item["path"]
            metadata, all_arrays = load_pair(path)
            arrays = {key: all_arrays[key] for key in ("generated_a", "generated_b", "initial", "mask")}
            if group["source"]["factual_reference_validated"]:
                arrays["factual_reference"] = all_arrays["factual_reference"]
            del all_arrays
            entries.append((metadata, arrays))
            method = metadata["method"]
            method_dir = asset_dir / method
            method_dir.mkdir(exist_ok=True)
            copy_verified(path, method_dir / "source_pair.json")
            diagnostic_path = checked_artifact(path.parent, metadata, "guidance_diagnostics.json")
            diagnostics = read_json(diagnostic_path)
            entry = {**item["identity"], "pair_id": digest(item["identity"]), "label": METHOD_LABELS[method],
                     "metadata_path": str((method_dir / "source_pair.json").relative_to(output)),
                     "source_metadata_path": str(path), "source_metadata_sha256": file_hash(path),
                     "arrays_sha256": metadata["arrays_sha256"], "views": {},
                     "effective_settings": {k: diagnostics.get(k) for k in ("anchor_weight", "pair_weight", "guidance_steps", "gradient_mode", "step_size", "trust_ratio")},
                     "human_output_review": metadata.get("human_output_review", "unreviewed")}
            if item["metrics"]:
                names = ["background_drift_mean", "pair_background_difference", "outside_mask_change_mean"]
                if group["source"]["factual_reference_validated"]:
                    names += ["factual_replay_psnr_db", "factual_replay_ssim"]
                entry["metrics"] = {key: item["metrics"].get(key) for key in names}
            for view in range(3):
                video = {}
                for branch in ("a", "b"):
                    name = f"{branch}_view{view}.mp4"
                    source = checked_artifact(path.parent, metadata, name)
                    destination = method_dir / name
                    copy_verified(source, destination)
                    poster = method_dir / f"{branch}_view{view}_initial.png"
                    rgb_image(arrays["generated_" + branch][view, 0]).save(poster)
                    video[branch] = {"path": str(destination.relative_to(output)), "poster": str(poster.relative_to(output)),
                                     "sha256": file_hash(destination), **video_metadata(destination)}
                entry["views"][str(view)] = video
            methods.append(entry)
            provenance.append({"path": str(path), "sha256": file_hash(path), "arrays_sha256": metadata["arrays_sha256"]})
        first = entries[0][1]
        for _, arrays in entries[1:]:
            for key in ("initial", "mask"):
                if not np.array_equal(first[key], arrays[key]):
                    raise ValueError("Compared methods have different saved initial frames or masks")
            if group["source"]["factual_reference_validated"] and not np.array_equal(first["factual_reference"], arrays["factual_reference"]):
                raise ValueError("Compared methods have different factual references")
        views = {}
        for view in range(3):
            initial_path = asset_dir / f"input_view{view}.png"
            (input_with_contour(first["initial"][view], first["mask"]) if view == group["selected_view"] else rgb_image(first["initial"][view])).save(initial_path)
            page = contact_sheet(group, entries, view)
            contact_path = asset_dir / f"contact_view{view}.png"
            page.save(contact_path)
            page.close()
            if view == group["selected_view"]:
                pdf_pages.append(contact_path)
                if group["campaign_kind"] == "prespecified_baseline":
                    baseline_pages.append(contact_path)
            views[str(view)] = {"initial": str(initial_path.relative_to(output)), "contact_sheet": str(contact_path.relative_to(output))}
            if group["source"]["factual_reference_validated"]:
                strip = Image.new("RGB", (320 * 5, 192), "white")
                for slot in range(5):
                    strip.paste(rgb_image(first["factual_reference"][view, slot]), (320 * slot, 0))
                reference_path = asset_dir / f"factual_view{view}.png"
                strip.save(reference_path)
                views[str(view)]["factual_strip"] = str(reference_path.relative_to(output))
        group.pop("order")
        group["methods"], group["views"] = methods, views
        rendered.append(group)
        del entries, first
    # Stream one rendered letter page at a time; never retain all campaigns' arrays.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    def write_casebook(paths, target):
        pdf_temp = target.with_suffix(".tmp.pdf")
        with PdfPages(pdf_temp, metadata={"Title": "Development case atlas", "Author": "Shi Gu; prepared with Codex assistance"}) as pdf:
            for path in paths:
                with Image.open(path) as page:
                    figure = plt.figure(figsize=(8.5, 11), dpi=180)
                    axis = figure.add_axes([0, 0, 1, 1])
                    axis.imshow(page)
                    axis.set_axis_off()
                    pdf.savefig(figure, dpi=180)
                    plt.close(figure)
        pdf_temp.replace(target)
    write_casebook(pdf_pages, output / "casebook.pdf")
    baseline_pdf = output / "casebook_baseline_18.pdf"
    if baseline_pages and not baseline_pdf.exists():
        write_casebook(baseline_pages, baseline_pdf)
    data = {"schema_version": 1, "baseline_casebook": baseline_pdf.name if baseline_pdf.exists() else None, "title": specification.get("title", "Development case atlas"),
            "campaigns": campaign_data, "groups": rendered, "records": statuses,
            "counts": {"campaigns": len(campaigns), "comparison_units": len(rendered),
                       "completed_pairs": sum(len(g["methods"]) for g in rendered),
                       "case_windows": len({g["case_id"] for g in rendered}),
                       "declared_setup_labels": len({g["scene_id"] for g in rendered}),
                       "selected_view_pdf_pages": len(pdf_pages)},
            "scope": "Development only. Case windows, repeated seeds, and sensitivity variants are not independent physical scenes.",
            "output_review": "This atlas creates no human or assistant quality ratings."}
    if specification.get("presentation_selection"):
        selection_path = resolve(specification["presentation_selection"])
        selected_pages = presentation_pages(data, read_json(selection_path), output)
        write_casebook(selected_pages, output / "presentation_cases.pdf")
        data["presentation_casebook"] = "presentation_cases.pdf"
        data["presentation_pages"] = len(selected_pages)
        data["presentation_selection_sha256"] = file_hash(selection_path)
    write_json(output / "atlas_data.json", data)
    (output / "index.html").write_text(html_page(data))
    write_json(output / "atlas_manifest.json", {
        "artifact_type": "offline_development_case_atlas_not_new_model_evidence", "created_utc": datetime.now(timezone.utc).isoformat(),
        "specification_path": str(manifest_path), "specification_sha256": file_hash(manifest_path),
        "builder_sha256": file_hash(Path(__file__)), "identity_fields": list(IDENTITY_FIELDS), "counts": data["counts"],
        "sources": provenance,
        "files": [{"path": str(p.relative_to(output)), "sha256": file_hash(p), "bytes": p.stat().st_size}
                  for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("atlas_manifest.json", "campaigns.json")],
        "human_review": "unreviewed", "generated_pixels": "saved float01 arrays quantized for display; no annotations on generated images"})
    return data


def html_page(data):
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    baseline_link = '<a href="casebook_baseline_18.pdf">Frozen baseline casebook</a> · ' if data.get("baseline_casebook") else ""
    presentation_link = '<a href="presentation_cases.pdf">Short presentation casebook</a> · <a href="walkthrough.md">Walkthrough</a> · ' if data.get("presentation_casebook") else ""
    return HTML_TEMPLATE.replace("__TITLE__", html.escape(data["title"])).replace("__DATA__", payload).replace("__BASELINE_LINK__", baseline_link + presentation_link)


HTML_TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title><style>
:root{font-family:system-ui,sans-serif;color:#172b42;background:#edf2f6}body{margin:0}header,main{max-width:1300px;margin:auto;padding:22px}h1{font-size:1.9rem;margin:0 0 8px}h2{font-size:1.2rem}p{line-height:1.5}a{color:#125b91}button,select{font:inherit;padding:8px;border:1px solid #a7b7c6;border-radius:5px;background:white;color:#172b42}button{cursor:pointer}label{display:grid;gap:4px;font-size:.9rem}.filters{display:grid;grid-template-columns:2fr 2fr 1fr;gap:12px}.panel,.method{background:white;border:1px solid #d7e0e8;border-radius:8px;padding:18px;margin:16px 0}.note{color:#4b5b6e;font-size:.91rem}.tag{display:inline-block;background:#eaf0f6;padding:4px 8px;border-radius:5px;margin-right:6px;font-size:.85rem}.warning{border-left:4px solid #a86417;padding-left:14px}.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap}.branches{display:grid;grid-template-columns:1fr 1fr;gap:18px}video{display:block;width:100%;max-height:350px;background:#111}img{max-width:100%}.initial{width:320px}.strip{width:100%;height:auto}.metrics{display:flex;gap:20px;flex-wrap:wrap;font-size:.9rem}.methods{display:grid;gap:12px}.method{margin:0}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.78rem}.print-image{display:none}.footer{border-top:1px solid #ccd7e0;margin-top:24px;padding-top:15px}@media(max-width:700px){.filters,.branches{grid-template-columns:1fr}header,main{padding:14px}}@media print{header,.filters,.screen-only,.method,.input-panel,.footer{display:none!important}main{padding:0;max-width:none}#detail>.panel>:not(.print-image){display:none!important}body{background:white}.panel{border:0;padding:0;margin:0}.print-image{display:block;width:100%}.print-hide{display:none}@page{size:letter;margin:.25in}}
</style></head><body><header><h1>__TITLE__</h1><p id="overview"></p><p class="note">Saved development outputs, viewed locally. Additional windows and sensitivity variants do not add independent physical scenes. No hosting or upload is used.</p><p><a href="casebook.pdf">Printable casebook: every unit, selected view</a> · __BASELINE_LINK__<a href="atlas_manifest.json">Artifact hashes</a> · <a href="atlas_data.json">Machine-readable index</a></p></header>
<main><section class="filters screen-only"><label>Campaign<select id="campaign"></select></label><label>Case / seed / setting<select id="unit"></select></label><label>Camera view<select id="view"></select></label></section><div id="detail"></div><p class="footer note">Human input review, assistant input-mask review, and generated-output ratings are separate. This viewer creates no new reviews. Nominal source FPS and saved-video playback FPS are distinct; neither alone validates action timing.</p></main>
<script type="application/json" id="atlas-data">__DATA__</script><script>
const data=JSON.parse(document.getElementById('atlas-data').textContent);const $=id=>document.getElementById(id);
function node(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e}
function option(select,value,label){const e=node('option',label);e.value=value;select.append(e)}
$('overview').textContent=`${data.counts.completed_pairs} completed pairs · ${data.counts.case_windows} development inputs · ${data.counts.declared_setup_labels} declared setup labels · ${data.counts.campaigns} campaigns. Setup independence is unverified.`;
for(const c of data.campaigns)option($('campaign'),c.campaign_id,c.label);
let current=null;function fillUnits(){const cid=$('campaign').value;$('unit').replaceChildren();for(const g of data.groups.filter(x=>x.campaign_id===cid))option($('unit'),g.id,`${g.case_id} · seed ${g.seed} · setting ${g.setting_signature.slice(0,8)}`);chooseUnit()}
function chooseUnit(){current=data.groups.find(g=>g.id===$('unit').value);$('view').replaceChildren();for(let v=0;v<3;v++)option($('view'),String(v),`View ${v}${v===current.selected_view?' — selected external':v===2?' — wrist':' — external'}`);$('view').value=String(current.selected_view);render()}
function link(text,path){const a=node('a',text);a.href=path;return a}function info(text){return node('p',text,'note')}
function render(){document.querySelectorAll('video').forEach(x=>x.pause());const g=current,v=$('view').value,s=g.source,c=data.campaigns.find(x=>x.campaign_id===g.campaign_id);const root=$('detail');root.replaceChildren();const intro=node('section',undefined,'panel');intro.append(node('h2',`${g.case_id} · seed ${g.seed}`));const meta=node('div',undefined,'screen-only');meta.append(node('span',c.kind,'tag'),node('span',g.scene_id,'tag'),node('span',`Setting ${g.setting_signature.slice(0,12)}`,'tag'));intro.append(meta);for(const note of c.notes||[])intro.append(info(note));if(c.analysis_summary_path)intro.append(link('Copied campaign analysis and metrics',c.analysis_summary_path));intro.append(info(`A: ${s.branch_labels.a}. B: ${s.branch_labels.b}.`));if(s.translation_magnitude_m!==null&&s.translation_magnitude_m!==undefined)intro.append(info(`Requested native-x magnitude: ${s.translation_magnitude_m} m. This is an input control, not a calibrated image-motion measurement.`));intro.append(info(`Input review: ${s.input_review_type.replaceAll('_',' ')}. Mask review: ${s.mask_review_type.replaceAll('_',' ')}.`));intro.append(info(`Source role: ${s.source_role.replaceAll('_',' ')}. Container FPS: ${s.nominal_source_fps??'unknown'}. Physical timing: ${s.physical_timing_verified?'documented in source metadata':'unverified'}.`));if(!s.factual_reference_validated)intro.append(node('p','Initial-snapshot stratum: no validated factual future is displayed; PSNR and SSIM are unavailable.','warning screen-only'));if(Number(v)!==g.selected_view)intro.append(info(`This view is unconstrained by the fixed mask. All displayed metrics refer to reviewed external view ${g.selected_view}, including factual PSNR/SSIM where available.`));const prints=node('p',undefined,'screen-only');prints.append(link('Full-resolution contact sheet',g.views[v].contact_sheet),document.createTextNode(' · '),link('Direct link to this case and view',`index.html#unit=${encodeURIComponent(g.id)}&view=${v}`));const printButton=node('button','Print selected case');printButton.onclick=()=>window.print();prints.append(document.createTextNode(' · '),printButton);intro.append(prints);const pi=node('img',undefined,'print-image');pi.src=g.views[v].contact_sheet;pi.alt='Printable comparison page';intro.append(pi);root.append(intro);
const source=node('section',undefined,'panel input-panel');source.append(node('h2',s.factual_reference_validated?'Recorded input and factual replay':'Provided initial snapshot'));const initial=node('img',undefined,'initial');initial.src=g.views[v].initial;initial.alt='Initial input; selected-view mask contour only';source.append(initial);source.append(info('Green contour appears only on the selected-view provided input. Generated images remain unmarked.'));if(s.factual_reference_validated){source.append(node('h3','Original factual replay: current slot 0, then future slots 1–4'));const reference=node('img',undefined,'strip');reference.src=g.views[v].factual_strip;reference.alt='Original factual current and future frames';source.append(reference);source.append(info('This is the original recorded-action reference, not ground truth for the modified branch.'))}root.append(source);
const controls=node('section',undefined,'panel controls screen-only');for(const [label,fn]of [['Play visible videos',()=>document.querySelectorAll('video').forEach(x=>x.play().catch(()=>{}))],['Pause',()=>document.querySelectorAll('video').forEach(x=>x.pause())],['Restart',()=>{document.querySelectorAll('video').forEach(x=>{x.pause();x.currentTime=0});frame.value='0';frameLabel.textContent='Slot 0'}]]){const b=node('button',label);b.onclick=fn;controls.append(b)}const speed=node('select');for(const rate of [.25,.5,1,2])option(speed,rate,`${rate}× playback`);speed.value='1';speed.onchange=()=>document.querySelectorAll('video').forEach(x=>x.playbackRate=Number(speed.value));controls.append(speed);const frame=node('input');frame.type='range';frame.min=0;frame.max=4;frame.step=1;frame.value=0;const frameLabel=node('span','Slot 0');frame.oninput=()=>{frameLabel.textContent=`Slot ${frame.value}`;document.querySelectorAll('video').forEach(x=>{x.pause();if(x.dataset.fps)x.currentTime=(Number(frame.value)+.05)/Number(x.dataset.fps)})};controls.append(node('span','Compare frame:'),frame,frameLabel);root.append(controls);
const methods=node('section',undefined,'methods');for(const m of g.methods){const card=node('article',undefined,'method');card.append(node('h2',m.label));const es=m.effective_settings;card.append(info(m.method==='M0'?'Unguided: correction strength is inactive.':`Step size ${g.settings.step_size??'unknown'}; trust ratio ${g.settings.trust_ratio??'unknown'}; steps ${(es.guidance_steps||g.settings.guidance_steps||[]).join(', ')}; effective anchor/pair weights ${es.anchor_weight??'unknown'}/${es.pair_weight??'unknown'}.`));if(m.metrics){card.append(info(`Metrics for reviewed external view ${g.selected_view}`));const scores=node('div',undefined,'metrics');for(const [key,label]of [['background_drift_mean','Mask drift'],['pair_background_difference','Mask pair gap'],['outside_mask_change_mean','Outside-mask change from input'],['factual_replay_psnr_db','Factual PSNR'],['factual_replay_ssim','Factual SSIM']])if(m.metrics[key]!==undefined&&m.metrics[key]!==null)scores.append(node('span',`${label}: ${m.metrics[key].toPrecision(5)}`));card.append(scores)}const branches=node('div',undefined,'branches');for(const b of ['a','b']){const part=node('div');part.append(node('h3',`${b.toUpperCase()}: ${s.branch_labels[b]}`));const asset=m.views[v][b],video=node('video');video.controls=true;video.preload='metadata';video.playsInline=true;video.muted=true;video.src=asset.path;video.poster=asset.poster;if(asset.fps)video.dataset.fps=asset.fps;part.append(video);part.append(info(`Saved playback: ${asset.fps??'unknown'} FPS, ${asset.frames??'unknown'} frames; not a physical timing claim.`));branches.append(part)}card.append(branches);const provenance=node('details');provenance.append(node('summary','Source identity and hashes'),node('pre',JSON.stringify({campaign:g.campaign_id,setting:g.setting_signature,case:g.case_id,seed:g.seed,method:m.method,pair_id:m.pair_id,metadata_sha256:m.source_metadata_sha256,arrays_sha256:m.arrays_sha256,matched_inputs:g.matched_inputs},null,2)),link('Copied source pair metadata',m.metadata_path));card.append(provenance);methods.append(card)}root.append(methods)}
$('campaign').onchange=fillUnits;$('unit').onchange=chooseUnit;$('view').onchange=render;fillUnits();
// Fragments select a composite unit without contacting any service.
function restoreUnitFragment(){const params=new URLSearchParams(window.location.hash.slice(1));const target=data.groups.find(g=>g.id===params.get('unit'));if(!target)return;$('campaign').value=target.campaign_id;fillUnits();$('unit').value=target.id;chooseUnit();const view=params.get('view');if(['0','1','2'].includes(view)){$('view').value=view;render()}}
restoreUnitFragment();window.addEventListener('hashchange',restoreUnitFragment);
</script></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Campaign specification JSON; paths relative to repository root")
    parser.add_argument("--output", default="reports/milestone2/case_atlas")
    args = parser.parse_args()
    result = build(args.manifest, args.output)
    print(json.dumps(result["counts"], indent=2))


if __name__ == "__main__":
    main()
