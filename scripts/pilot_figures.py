#!/usr/bin/env python3
"""Reproduce pilot figures from evaluated lossless pair artifacts, never inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from evaluate_pilot import file_hash, load_pair, METHODS, source_contract
from causal_guidance.utils.provenance import atomic_json

COLORS = {"M0": "#555555", "B_anchor": "#1565c0", "M2": "#d95f02"}
LABELS = {"M0": "Unguided", "B_anchor": "Independent anchor", "M2": "Paired locality"}


def comparison_table(data):
    """Booktabs fragment, suitable for a report table* or resizebox wrapper."""
    def number(value, digits=3):
        return "--" if value is None else f"{value:.{digits}f}"
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
        r"Method & Valid/attempted & BG drift $\downarrow$ & Pair gap $\downarrow$ & PSNR $\uparrow$ & SSIM $\uparrow$ & Pair s & Peak GiB \\",
        r"\midrule"]
    for method in METHODS:
        item = data["methods"][method]
        if item["attempted"]==0:
            continue
        metrics = item["scene_equal_weight_metrics"]
        values = [metrics[key]["mean"] for key in (
            "background_drift_mean", "pair_background_difference", "factual_replay_psnr_db",
            "factual_replay_ssim", "pair_seconds")]
        memories = [r["peak_allocated_bytes"] for r in data["rows"]
                    if r["method"] == method and r["analysis_status"] == "valid" and r.get("peak_allocated_bytes") is not None]
        peak = max(memories)/2**30 if memories else None
        row = [LABELS[method], f"{item['valid_completed']}/{item['attempted']}",
               number(values[0],4), number(values[1],4), number(values[2],2), number(values[3],4),
               number(values[4],1), number(peak,2)]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
        "% Metrics are equal-weight means over user-declared scene labels; their physical independence is unverified.",
        "% BG drift and pair gap: RGB float01 L1, selected fixed mask, future slots1--4 only.",
        "% PSNR/SSIM require validated recorded-action branch A factual frames; snapshot-only and counterfactual targets are unavailable.",
        "% Pair seconds include branch preparation, sampling, final decoding and CPU copies; exclude model loading and exports.",
        "% Peak GiB is maximum allocated GPU memory across valid runs of that method (not host RSS).",
        "% No calibrated action error, LPIPS, or completed human output rating is implied."]
    return "\n".join(lines) + "\n"


def stability_figure(data, output):
    """Refresh only this plot; never rewrite locked review tasks or images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":9, "axes.spines.top":False, "axes.spines.right":False})
    valid = [r for r in data["rows"] if r["analysis_status"] == "valid"]
    fig, ax = plt.subplots(figsize=(4.8, 3.4), constrained_layout=True)
    for method in METHODS:
        rows = [r for r in valid if r["method"] == method]
        if not rows:
            continue
        ax.scatter([r["background_drift_mean"] for r in rows], [r["outside_mask_change_mean"] for r in rows],
                   label=LABELS[method], color=COLORS[method], s=30, alpha=.8)
    ax.scatter([0], [0], marker="X", color="#6a3d9a", s=70, label="Repeated initial frame control")
    ax.set_xlabel("Background drift (mean absolute RGB difference)")
    ax.set_ylabel("Image change outside mask\n(not action accuracy)")
    ax.set_title("Stability and image-change diagnostic")
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    for extension in ("png", "pdf"):
        fig.savefig(Path(output) / ("pilot_stability_change." + extension), dpi=200)
    plt.close(fig)


def render(summary_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw, ImageFont

    summary_path, output = Path(summary_path).resolve(), Path(output).resolve()
    data = json.loads(summary_path.read_text())
    if data.get("evidence_type") == "synthetic_test_only":
        raise ValueError("Synthetic analysis must not be rendered as a model-result gallery")
    if data.get("split") != "dev" or data.get("future_slots") != [1, 2, 3, 4]:
        raise ValueError("Figures require the development pilot future-only analysis")
    valid = [r for r in data["rows"] if r["analysis_status"] == "valid"]
    if not valid:
        raise ValueError("No validated model output exists to plot")
    runs = Path(data["source_runs"]).resolve()
    if output == runs or runs in output.parents:
        raise ValueError("Figures must stay outside immutable model-run artifacts")
    output.mkdir(parents=True, exist_ok=True)
    (output/"pilot_comparison.tex").write_text(comparison_table(data))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    scenes = sorted({r["scene_id"] for r in data["scene_rows"]})
    available_methods=[m for m in METHODS if data["methods"][m]["attempted"]]
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.15), constrained_layout=True)
    for ax, key, title in zip(axes, ["background_drift_mean", "pair_background_difference", "outside_mask_change_mean"],
            ["Background drift", "Between-branch background difference", "Change outside background mask"]):
        for scene in scenes:
            rows = {r["method"]: r for r in data["scene_rows"] if r["scene_id"] == scene}
            available = [m for m in available_methods if m in rows and rows[m].get(key) is not None]
            ax.plot([available_methods.index(m) for m in available], [rows[m][key] for m in available],
                    color="#aaaaaa", lw=.8, alpha=.8)
        for i, method in enumerate(available_methods):
            ys = [r[key] for r in data["scene_rows"] if r["method"] == method and r.get(key) is not None]
            ax.scatter([i] * len(ys), ys, color=COLORS[method], s=25, zorder=3)
            if ys:
                ax.plot([i-.14, i+.14], [np.mean(ys)]*2, color="black", lw=2, zorder=4)
        ax.set_xticks(range(len(available_methods)), [{"M0":"M0","B_anchor":"Anchor","M2":"Paired"}[m] for m in available_methods])
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Mean absolute RGB difference [0,1]")
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Development pilot: dots are declared-scene means; black bars are equal-weight means", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(output / ("pilot_metrics." + extension), dpi=200)
    plt.close(fig)

    stability_figure(data, output)

    # Prespecified deterministic gallery: lowest seed in every available case,
    # including each method, so selection does not depend on metric rankings.
    by_identity = {(r["case_id"], r["seed"], r["method"]): r for r in valid}
    source_paths = {}
    for p in data["provenance"]:
        path = Path(p["metadata_path"])
        if file_hash(path) != p["metadata_sha256"]:
            raise ValueError("Source pair metadata changed after evaluation")
        meta = json.loads(path.read_text())
        if meta.get("stage") != "equivalence" and meta.get("status") == "completed":
            source_paths[(meta["case_id"], meta["seed"], meta["method"])] = path
    # Compact main-paper example is fixed by case/seed before viewing rankings.
    compact_case, compact_seed = "official_899_start8", 0
    compact_keys = [(compact_case, compact_seed, method) for method in METHODS]
    compact_selection = None
    if all(key in by_identity for key in compact_keys):
        from scipy.ndimage import binary_erosion
        compact = [(method, *load_pair(source_paths[(compact_case, compact_seed, method)])) for method in METHODS]
        view = compact[0][1]["selected_view"]
        first = compact[0][2]
        if "factual_reference" in first:
            try:
                cfont = ImageFont.load_default(size=20)
                csmall = ImageFont.load_default(size=18)
            except TypeError:
                cfont = csmall = ImageFont.load_default()
            tw, th, label_w, top, row_h = 256, 154, 135, 47, 182
            canvas = Image.new("RGB", (label_w+2*tw, top+4*row_h), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text((8,8), f"Case 899 | Seed 0 | View {view} | Slot 4", fill="black", font=cfont)
            initial = first["initial"][view].transpose(1,2,0).copy()
            mask = first["mask"].astype(bool)
            edge = mask & ~binary_erosion(mask)
            initial[edge] = np.array([0.,1.,0.])
            reference = first["factual_reference"][view,4].transpose(1,2,0)
            visual_rows = [("Recorded", initial, reference, "Initial + mask", "Factual endpoint")]
            for method, _, arrays in compact:
                visual_rows.append(({"M0":"M0", "B_anchor":"Anchor", "M2":"M2"}[method], arrays["generated_a"][view,4].transpose(1,2,0),
                    arrays["generated_b"][view,4].transpose(1,2,0), "Replay A", "Hold B"))
            for row,(label,left,right,left_title,right_title) in enumerate(visual_rows):
                y = top+row*row_h
                draw.text((6,y+77),label,fill="black",font=csmall)
                for column,(rgb,title) in enumerate(((left,left_title),(right,right_title))):
                    x = label_w+column*tw
                    draw.text((x+3,y+2),title,fill="black",font=csmall)
                    pic=Image.fromarray((np.clip(rgb,0,1)*255).astype(np.uint8))
                    canvas.paste(pic.resize((tw,th),Image.Resampling.BILINEAR),(x,y+24))
            canvas.save(output/"pilot_contact_sheet.png")
            compact_selection={"case_id":compact_case,"seed":compact_seed,"selected_view":view,
                "future_slot":4,"selection_rule":"Prespecified case899 seed0; no metric-rank selection",
                "mask_overlay":"Contour on initial image only; generated images unmarked"}
        del compact
    selected = []
    review_entries = []
    gallery_paths = []
    try:
        font = ImageFont.load_default(size=14)
        small = ImageFont.load_default(size=12)
    except TypeError:
        font = small = ImageFont.load_default()
    for case in sorted({r["case_id"] for r in valid}):
        seed = min(r["seed"] for r in valid if r["case_id"] == case)
        entries = []
        for method in METHODS:
            key = (case, seed, method)
            if key in by_identity:
                meta, arrays = load_pair(source_paths[key])
                entries.append((method, meta, arrays))
                review_entries.append((method, source_paths[key]))
        if not entries:
            continue
        view = entries[0][1]["selected_view"]
        arrays = entries[0][2]
        mask = arrays["mask"].astype(bool)
        selected.append({"case_id": case, "seed": seed, "selected_view": view,
                         "selection_rule": "Every case, lowest available seed; no outcome-based selection"})
        tile_w, tile_h, label_w, header = 192, 115, 140, 85
        row_items = [("Recorded replay", arrays["factual_reference"][view])] if "factual_reference" in arrays else [
            ("Initial repeated", np.broadcast_to(arrays["initial"][view], arrays["generated_a"][view].shape))]
        for method, _, entry_arrays in entries:
            row_items.extend([(LABELS[method]+" / A", entry_arrays["generated_a"][view]),
                              (LABELS[method]+" / B", entry_arrays["generated_b"][view])])
        canvas = Image.new("RGB", (label_w + 5*tile_w, header + len(row_items)*(tile_h+5)), "white")
        draw = ImageDraw.Draw(canvas)
        labels=source_contract(entries[0][1])["branch_labels"]
        draw.text((8,8), f"{case} | seed {seed} | view {view} | A: {labels['a']}; B: {labels['b']}", fill="black", font=font)
        reference_note="Recorded replay is not hold ground truth." if "factual_reference" in arrays else "Initial snapshot only; neither branch has recorded future ground truth."
        draw.text((8,29), "Green tint: fixed proposed background. "+reference_note+" Human output review pending.", fill="#7c1e1e", font=small)
        for slot in range(5):
            draw.text((label_w+slot*tile_w+5, 61), "CURRENT" if slot == 0 else f"FUTURE slot {slot}", fill="black", font=small)
        for row_idx, (label, video) in enumerate(row_items):
            y = header + row_idx*(tile_h+5)
            draw.text((6, y+43), label, fill="black", font=small)
            for slot in range(5):
                rgb = np.asarray(video[slot]).transpose(1,2,0).copy()
                rgb[mask] = .80*rgb[mask] + .20*np.array([.1,1.,.1])
                pic = Image.fromarray((np.clip(rgb,0,1)*255).astype(np.uint8)).resize((tile_w,tile_h), Image.Resampling.BILINEAR)
                canvas.paste(pic, (label_w+slot*tile_w,y))
        name = f"{case}__seed{seed}.png"
        canvas.save(output/name)
        gallery_paths.append(name)
    # Blinded display aliases are assigned before visual scoring, independent of
    # quantitative rankings. The answer key is a separate file. These are review
    # tasks, never completed human ratings or evidence of action correctness.
    review_folder = output / "blinded_review"
    review_folder.mkdir(exist_ok=True)
    order = np.random.default_rng(689).permutation(len(review_entries))
    review_tasks, review_key = [], []
    for number, index in enumerate(order, 1):
        method, metadata_path = review_entries[index]
        meta, arrays = load_pair(metadata_path)
        review_id = f"review_{number:03d}"
        view = meta["selected_view"]
        w, h, label_w, header = 192, 115, 110, 90
        initial = np.broadcast_to(arrays["initial"][view], arrays["generated_a"][view].shape)
        initial_label = "Recorded initial" if source_contract(meta)["factual_reference_validated"] else "Provided initial"
        videos = [(initial_label, initial), ("Branch A", arrays["generated_a"][view]),
                  ("Branch B", arrays["generated_b"][view])]
        canvas = Image.new("RGB",(label_w+5*w,header+3*(h+5)),"white")
        draw=ImageDraw.Draw(canvas)
        draw.text((8,8),f"{review_id} | {meta['case_id']} | view {view}",fill="black",font=font)
        labels=source_contract(meta)["branch_labels"]
        draw.text((8,30),f"A: {labels['a']}. B: {labels['b']}. Initial row repeated only as a visual reference.",fill="black",font=small)
        draw.text((8,49),"Assess visible structure/artifacts; no calibrated action target is available. Method identity withheld.",fill="#7c1e1e",font=small)
        for slot in range(5):
            draw.text((label_w+slot*w+4,72),"CURRENT" if slot==0 else f"FUTURE {slot}",fill="black",font=small)
        for row,(label,video) in enumerate(videos):
            y=header+row*(h+5)
            draw.text((5,y+44),label,fill="black",font=small)
            for slot in range(5):
                picture=Image.fromarray((np.clip(video[slot].transpose(1,2,0),0,1)*255).astype(np.uint8))
                canvas.paste(picture.resize((w,h),Image.Resampling.BILINEAR),(label_w+slot*w,y))
        filename=review_id+".png"
        canvas.save(review_folder/filename)
        review_tasks.append({"review_id":review_id,"image":filename,"case_id":meta["case_id"],**source_contract(meta),
            "selected_view":view,"review_status":"unreviewed","reviewer_type":None,
            "reviewer_name_or_id":None,"reviewed_at":None,
            "branch_a":{"missing_gripper":None,"duplicated_gripper":None,"deformed_arm_or_gripper":None,
                        "apparent_flicker":None,"apparent_motion":None,"notes":None},
            "branch_b":{"missing_gripper":None,"duplicated_gripper":None,"deformed_arm_or_gripper":None,
                        "apparent_flicker":None,"apparent_motion":None,"notes":None},
            "calibrated_action_correctness":None,
            "action_uncertainty":"No independently validated target trajectory or generated landmarks",
            "review_notes":None})
        review_key.append({"review_id":review_id,"run_id":meta["run_id"],"case_id":meta["case_id"],
            "seed":meta["seed"],"method":method,"metadata_sha256":meta["metadata_sha256"]})
    atomic_json(review_folder/"review_tasks.json",review_tasks)
    atomic_json(review_folder/"identity_key.json",review_key)
    result = {"artifact_type": "development_locality_pilot_figures", "source_summary": str(summary_path),
              "source_summary_sha256": file_hash(summary_path), "gallery_selection": selected,
              "gallery_files": gallery_paths, "independent_human_output_review": "pending",
              "compact_contact_sheet_selection":compact_selection,
              "blinded_review_tasks":str(review_folder/"review_tasks.json"),
              "blinded_review_identity_key":str(review_folder/"identity_key.json"),
              "blinding_seed":689,
              "interpretation": "Image-change diagnostics are not action adherence; declared scenes are not established independent physical setups",
              "outputs": {str(p.relative_to(output)): file_hash(p) for p in sorted(output.rglob("*"))
                          if p.is_file() and p.suffix in (".png", ".pdf", ".json", ".tex") and p.name!="figure_manifest.json"}}
    atomic_json(output / "figure_manifest.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = render(args.summary, args.output)
    print(json.dumps({"output": str(args.output), "gallery_cases": len(result["gallery_selection"])}))


if __name__ == "__main__":
    main()
