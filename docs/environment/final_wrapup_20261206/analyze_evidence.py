#!/usr/bin/env python3
"""Independent CPU analysis of frozen evidence; never imports a model runner.

Run with the project environment's Python. Existing outputs are read only.
The frozen analysis_plan.json specifies metrics before the new calculations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
METRICS = ("Dobs", "pair_gap", "R0", "Dself")
PLAN = json.loads((HERE / "analysis_plan.json").read_text())


def evidence_path(value):
    """Relocate known execution prefixes without editing immutable records."""
    path = Path(value)
    if not path.is_absolute():
        return ROOT / path
    for prefix in (Path("/home/shig/CS689Zhengzhong"), Path("/scratch/user/shig/cs689_causal_guidance")):
        try:
            relative = path.relative_to(prefix)
        except ValueError:
            continue
        if prefix.name == "cs689_causal_guidance" and relative.parts[0] != "results":
            raise ValueError("Only evidence results may be relocated from project storage: " + str(path))
        return ROOT / relative
    return path


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0
        self.inputs = {}
        self.max_error = 0.0

    def check(self, condition, label):
        self.checks += 1
        if not bool(condition):
            raise AssertionError(label)

    def near(self, x, y, label, tolerance=2e-12):
        error = abs(float(x) - float(y))
        self.max_error = max(self.max_error, error)
        self.check(np.isfinite(x) and np.isfinite(y) and error <= tolerance, label)

    def pin(self, path, expected=None):
        path = Path(path)
        value = sha(path)
        self.inputs[str(path)] = value
        if expected is not None:
            self.check(value == expected, "SHA256 " + str(path))
        return value

    def read(self, path):
        self.pin(path)
        return json.loads(Path(path).read_text())

    def unchanged(self):
        for path, digest in self.inputs.items():
            self.check(sha(path) == digest, "Input unchanged " + path)


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_csv(name, rows):
    if not rows:
        raise ValueError("No rows for " + name)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with (HERE / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(audit, path):
    audit.pin(path)
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def masks_from_original(audit):
    """Reconstruct returned RLE independently, then check stored exact rasters."""
    raw_path = ROOT / "artifacts/CS689_marked_background_regions.json"
    manifest_path = ROOT / PLAN["mask_manifest"]
    audit.pin(raw_path, PLAN["raw_mask_return_sha256"])
    audit.pin(manifest_path, PLAN["mask_manifest_sha256"])
    raw = json.loads(raw_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    original = {}
    for row in raw["tasks"]:
        counts = row["mask_rle"]["counts"]
        audit.check(row["mask_rle"]["order"] == "row-major-yx", "Row-major original RLE")
        audit.check(row["mask_rle"]["start_value"] == 0, "Zero-start original RLE")
        audit.check(sum(counts) == 192 * 320 and all(type(n) is int and n >= 0 for n in counts), "Valid original RLE counts")
        raster = np.empty(192 * 320, dtype=np.uint8)
        cursor = 0
        for index, count in enumerate(counts):
            raster[cursor:cursor + count] = index % 2
            cursor += count
        raster = raster.reshape(192, 320)
        audit.check(int(raster.sum()) == row["selected_pixels"], "Original selected pixels")
        original[row["task_id"]] = raster
    masks = {}
    for row in manifest["tasks"]:
        value = original[row["source_task_id"]]
        path = ROOT / row["mask_path"]
        audit.pin(path, row["mask_sha256"])
        stored = np.load(path, allow_pickle=False)
        audit.check(stored.dtype == np.uint8 and np.array_equal(stored, value), "Exact unaltered user mask")
        audit.check(int(value.sum()) > 0, "Nonempty authorized mask")
        audit.check(row["erosion_pixels"] == 0 and not row["registration_performed"] and not row["subset_selection_performed"], "No mask geometry edits")
        masks[(row["case_id"], row["view_index"])] = value.astype(bool)
    audit.check(len(masks) == 30, "Thirty exact user masks")
    return masks


def native_arrays(audit, path, expected=None):
    audit.pin(path, expected)
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def frame_metrics(audit, arrays, case_id, masks):
    """Independent FP64 masked arithmetic, without producer metric helpers."""
    a, b, initial = (arrays[k] for k in ("generated_a", "generated_b", "initial"))
    audit.check(a.shape == b.shape and a.ndim == 5 and a.shape[0] == 3 and a.shape[2:] == (3, 192, 320), "Native video layout")
    audit.check(initial.shape == (3, 3, 192, 320), "Native initial layout")
    audit.check(a.dtype == b.dtype == np.float32, "Native clamped FP32 storage")
    audit.check(np.isfinite(a).all() and np.isfinite(b).all(), "Finite native generated RGB")
    audit.check(float(a.min()) >= 0 and float(b.min()) >= 0 and float(a.max()) <= 1 and float(b.max()) <= 1, "Native RGB range")
    rows = []
    for view in (0, 1):
        mask = masks[(case_id, view)]
        if "mask" + str(view) in arrays:
            audit.check(np.array_equal(arrays["mask" + str(view)], mask), "Native exact user mask")
        index = np.flatnonzero(mask)
        x = np.take(a[view].reshape(a.shape[1], 3, -1), index, axis=2).astype(np.float64)
        y = np.take(b[view].reshape(b.shape[1], 3, -1), index, axis=2).astype(np.float64)
        observed = np.take(initial[view].reshape(3, -1), index, axis=1).astype(np.float64)
        da = np.abs(x - observed).mean(axis=(1, 2), dtype=np.float64)
        db = np.abs(y - observed).mean(axis=(1, 2), dtype=np.float64)
        gap = np.abs(x - y).mean(axis=(1, 2), dtype=np.float64)
        self_a = np.abs(x - x[0]).mean(axis=(1, 2), dtype=np.float64)
        self_b = np.abs(y - y[0]).mean(axis=(1, 2), dtype=np.float64)
        r0 = float((da[0] + db[0]) / 2)
        for slot in range(a.shape[1]):
            rows.append({"view_scope": "external_" + str(view), "slot": slot,
                         "Dobs": float((da[slot] + db[slot]) / 2), "pair_gap": float(gap[slot]),
                         "R0": r0, "Dself": float((self_a[slot] + self_b[slot]) / 2),
                         "Dobs_a": float(da[slot]), "Dobs_b": float(db[slot]),
                         "Dself_a": float(self_a[slot]), "Dself_b": float(self_b[slot]),
                         "static_generated_frame0_Dobs": r0, "static_generated_frame0_Dself": 0.0})
    by_slot = defaultdict(list)
    for row in rows:
        by_slot[row["slot"]].append(row)
    numeric = [k for k in rows[0] if k not in ("view_scope", "slot")]
    rows += [{"view_scope": "both_external_equal", "slot": slot,
              **{key: float(np.mean([r[key] for r in block])) for key in numeric}}
             for slot, block in sorted(by_slot.items())]
    return rows


def group_mean(rows, keys, metrics):
    """Equal means; caller supplies one row per intended sampling unit."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return [{**dict(zip(keys, key)), "n_rows": len(block),
             **{metric: float(np.mean([float(row[metric]) for row in block])) for metric in metrics}}
            for key, block in sorted(groups.items())]


def relative_delta(value, reference):
    return 100 * (value - reference) / reference if reference != 0 else None


def existing_short_tables(audit):
    source = ROOT / "results/analysis/user_background_new_generation_20261130"
    summary = audit.read(source / "summary.json")
    audit.check(summary["status"] == "passed" and summary["unique_case_seed_units"] == 6, "Prior current-study audit passed")
    source_quality = ROOT / "results/analysis/current_score_export_20261130/image_quality"
    quality_summary = audit.read(source_quality / "summary.json")
    audit.check(quality_summary["status"] == "passed", "Prior factual/background quality audit passed")
    quality = {r["method"]: r for r in read_csv(audit, source_quality / "aggregates.csv") if r["view_scope"] == "both_external_equal"}
    rows = []
    for row in summary["aggregates"]:
        if row["generation"] not in ("new", "reused_M0") or row["view_scope"] != "both_external_equal":
            continue
        q = quality[row["method"]]
        rows.append({"study": "strict_user_mask_two_camera_short", "method": row["method"], "generation": row["generation"],
                     "inputs": 3, "case_seed_units": 6, "seeds_per_input": 2, "future_slots_per_clip": 4,
                     **{k: row[k] for k in METRICS},
                     **{k: float(q[k]) for k in ("bg_mse", "bg_psnr_db", "bg_ssim", "factual_mse", "factual_psnr_db", "factual_ssim")},
                     "metrics_source": str(source.relative_to(ROOT) / "summary.json"),
                     "quality_source": str(source_quality.relative_to(ROOT) / "aggregates.csv")})
    audit.check(len(rows) == 4, "Four current scientific methods")
    write_csv("existing_main_results.csv", rows)
    units = [r for r in read_csv(audit, source / "per_unit.csv")
             if r["generation"] in ("new", "reused_M0") and r["view_scope"] == "both_external_equal"]
    anchors = {(r["case_id"], r["seed"]): r for r in units if r["method"] == "B_anchor"}
    deltas = []
    for row in units:
        baseline = anchors[(row["case_id"], row["seed"])]
        deltas.append({"case_id": row["case_id"], "seed": int(row["seed"]), "method": row["method"],
                       "reference": "B_anchor", "view_scope": row["view_scope"],
                       **{m: float(row[m]) for m in METRICS},
                       **{m + "_minus_anchor": float(row[m]) - float(baseline[m]) for m in METRICS},
                       **{m + "_relative_percent": relative_delta(float(row[m]), float(baseline[m])) for m in METRICS}})
    write_csv("existing_case_seed_deltas.csv", deltas)
    cost_rows = []
    records = audit.read(source / "records.json")
    for record in records:
        if record["generation"] not in ("new", "reused_M0"):
            continue
        path = ROOT / "results/milestone2" / record["record_id"] / "pair.json"
        native = audit.read(path)
        audit.check(native["status"] == "completed", "Completed cost source")
        cost_rows.append({"case_id": record["case_id"], "seed": record["seed"], "method": record["method"],
                          "generation": record["generation"], **native["timing"],
                          "source": str(path.relative_to(ROOT))})
    write_csv("existing_pair_costs.csv", cost_rows)
    means = group_mean(cost_rows, ("method", "generation"), ("sampling_seconds", "pair_seconds", "peak_allocated_bytes", "peak_reserved_bytes"))
    for row in means:
        row["mean_peak_allocated_GiB"] = row["peak_allocated_bytes"] / 2**30
        row["mean_peak_reserved_GiB"] = row["peak_reserved_bytes"] / 2**30
        row["scope"] = "Per-pair measured costs; excludes model loading and scheduler allocation overhead."
    write_csv("existing_method_costs.csv", means)
    return rows


def analyze_long(audit, masks):
    spec = PLAN["long_rollouts"]
    root = ROOT / "results/milestone2" / spec["source_run"]
    run = audit.read(root / "run.json")
    audit.check(run["status"] == "completed" and run["holdout_consumed"] is False, "Completed development long run")
    native_audit = audit.read(ROOT / "docs/environment/user_mask_long_video_20261130/independent_verification.json")
    audit.check(native_audit["status"] == "passed", "Prior long generation independent audit passed")
    short_units = read_csv(audit, ROOT / "results/analysis/user_background_new_generation_20261130/per_unit.csv")
    short_bridge = {(row["method"], row["view_scope"]): row for row in short_units
                    if row["case_id"] == "official_18599_start14" and row["seed"] == "0"
                    and row["generation"] in ("new", "reused_M0")}
    frames, intervals, costs = [], [], []
    for case in spec["cases"]:
        for method in spec["methods"]:
            key = case + "/" + method
            ref = run["rollouts"][key]
            path = root / ref["path"]
            audit.pin(path, ref["record_sha256"])
            metadata = json.loads(path.read_text())
            audit.check(metadata["status"] == "completed" and metadata["frames"] == 25 and metadata["seed"] == 0, "Completed 25-slot long identity")
            native = next(x for x in metadata["artifacts"] if x["path"] == "rollout.npz")
            arrays = native_arrays(audit, path.parent / "rollout.npz", native["sha256"])
            audit.check(arrays["generated_a"].shape[1] == 25, "Long native slots")
            audit.check(np.array_equal(arrays["nominal_seconds"], np.arange(25) / 5), "Declared nominal seconds")
            unit = frame_metrics(audit, arrays, case, masks)
            for row in unit:
                if row["slot"] == 0:
                    audit.near(row["Dobs"], row["R0"], "Initial-frame observed-error identity")
                    audit.near(row["Dself"], 0, "Initial-frame self-change identity")
            for row in unit:
                row.update(case_id=case, seed=0, method=method, nominal_seconds=row["slot"] / 5,
                           run_id=spec["source_run"])
            frames += unit
            for interval, (start, stop) in spec["intervals"].items():
                subset = [r for r in unit if start <= r["slot"] < stop]
                means = group_mean(subset, ("view_scope",), METRICS)
                if case == "official_18599_start14" and interval == "first_four_future":
                    for row in means:
                        prior = short_bridge[(method, row["view_scope"])]
                        for metric in METRICS:
                            audit.near(row[metric], float(prior[metric]), "Independent 18599 first-chunk metric bridge " + method + row["view_scope"] + metric)
                intervals += [{"case_id": case, "seed": 0, "method": method, "interval": interval,
                               "future_slots": stop - start, **{k: v for k, v in row.items() if k != "n_rows"}}
                              for row in means]
            chunks = sorted(path.parent.glob("chunk_*/chunk.json"))
            if not chunks:
                chunks = sorted(path.parent.glob("chunk_*/pair.json"))
            for chunk in chunks:
                record = audit.read(chunk)
                costs.append({"case_id": case, "method": method, "chunk": chunk.parent.name,
                              **{k: record[k] for k in ("elapsed_seconds", "peak_allocated_bytes", "peak_reserved_bytes") if k in record}})
            del arrays
    write_csv("long_frame_metrics.csv", frames)
    write_csv("long_interval_metrics.csv", intervals)
    means = group_mean(intervals, ("method", "interval", "view_scope"), METRICS)
    for row in means:
        row["case_count"] = row.pop("n_rows")
        audit.check(row["case_count"] == 2, "Two long trajectories per mean")
        row["seeds_per_case"] = 1
    write_csv("long_method_means.csv", means)
    index = {(r["case_id"], r["interval"], r["view_scope"], r["method"]): r for r in intervals}
    contrasts = []
    for row in intervals:
        if row["method"] == "B_anchor":
            continue
        anchor = index[(row["case_id"], row["interval"], row["view_scope"], "B_anchor")]
        contrasts.append({k: row[k] for k in ("case_id", "method", "interval", "view_scope")})
        contrasts[-1].update({m + "_minus_anchor": row[m] - anchor[m] for m in METRICS})
        contrasts[-1].update({m + "_relative_percent": relative_delta(row[m], anchor[m]) for m in METRICS})
    write_csv("long_case_contrasts.csv", contrasts)
    if costs:
        write_csv("long_chunk_costs.csv", costs)
    return frames, intervals, means


def figures(main_rows, long_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"M0": "#747474", "B_anchor": "#2878B5", "M2_full": "#C64630", "M2_quarter": "#A57318"}
    labels = {"M0": "Unguided", "B_anchor": "Anchoring", "M2_full": "Full pairing", "M2_quarter": "Quarter pairing"}
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.8), sharex=True)
    for col, case in enumerate(PLAN["long_rollouts"]["cases"]):
        for method in PLAN["long_rollouts"]["methods"]:
            rows = sorted([r for r in long_rows if r["case_id"] == case and r["method"] == method and r["view_scope"] == "both_external_equal" and r["slot"] > 0], key=lambda r: r["slot"])
            for row_index, metric in enumerate(("Dobs", "pair_gap")):
                axes[row_index, col].plot([r["nominal_seconds"] for r in rows], [r[metric] for r in rows], color=colors[method], label=labels[method], linewidth=1.5)
        axes[0, col].set_title(case.replace("official_", "").replace("_start", " / start "))
        axes[1, col].set_xlabel("Nominal prediction time (s)")
    axes[0, 0].set_ylabel("Background error (RGB L1)")
    axes[1, 0].set_ylabel("Branch disagreement (RGB L1)")
    for ax in axes.flat:
        ax.grid(alpha=.2)
    handles, legend = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Fixed user masks; two development trajectories, one seed each", fontsize=11)
    fig.tight_layout(rect=(0, .06, 1, .96))
    for suffix in ("pdf", "png"):
        fig.savefig(HERE / ("long_background_curves." + suffix), dpi=200)
    plt.close(fig)
    order = ["M0", "B_anchor", "M2_full", "M2_quarter"]
    by_method = {r["method"]: r for r in main_rows}
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for method in order:
        row = by_method[method]
        ax.scatter(row["Dobs"], row["pair_gap"], color=colors[method], s=50)
        ax.annotate(labels[method], (row["Dobs"], row["pair_gap"]), xytext=((-5 if method == "M0" else 5), 4), textcoords="offset points", fontsize=8, ha="right" if method == "M0" else "left")
    ax.set_xlabel("Background error (RGB L1; lower is better)")
    ax.set_ylabel("Branch disagreement (RGB L1)")
    ax.set_title("One-second strict study: 3 inputs × 2 seeds", fontsize=11)
    ax.margins(x=.22, y=.18)
    ax.grid(alpha=.2)
    fig.tight_layout()
    for suffix in ("pdf", "png"):
        fig.savefig(HERE / ("short_background_tradeoff." + suffix), dpi=200)
    plt.close(fig)


def mask_figure(audit, masks):
    import matplotlib.pyplot as plt
    cohort = audit.read(ROOT / "annotations/validated_review/cohort.json")
    cases = {row["case_id"]: row for row in cohort["cases"]}
    fig, axes = plt.subplots(3, 3, figsize=(9.2, 5.8))
    records = []
    for index, case in enumerate(PLAN["short_cases"]):
        selected = PLAN["selected_views"][case]
        row = cases[case]
        audit.check(row["selected_view"] == selected, "Fixed original guided camera")
        old_path = ROOT / row["mask_path"]
        audit.pin(old_path)
        old = np.load(old_path, allow_pickle=False).astype(bool)
        new = masks[(case, selected)]
        pair = ROOT / "results/milestone2" / PLAN["bridge"]["old_small_mask_one_view_run"] / (case + "_seed0_M0")
        native = audit.read(pair / "pair.json")
        arrays = native_arrays(audit, pair / "arrays.npz", native["arrays_sha256"])
        observed = arrays["initial"][selected].transpose(1, 2, 0)
        for column, region in enumerate((None, old, new)):
            ax = axes[index, column]
            ax.imshow(observed, vmin=0, vmax=1)
            if region is not None:
                overlay = np.zeros((*region.shape, 4), dtype=np.float32)
                overlay[region] = (0.1, 0.55, 0.95, 0.42)
                ax.imshow(overlay)
                ax.contour(region.astype(float), levels=[.5], colors=["#26B4FF"], linewidths=.5)
                ax.text(.99, .02, f"{100 * region.mean():.2f}% selected", ha="right", va="bottom", color="white", fontsize=8, transform=ax.transAxes, bbox={"facecolor": "black", "alpha": .65, "pad": 2, "edgecolor": "none"})
            ax.set_xticks([])
            ax.set_yticks([])
            if index == 0:
                ax.set_title(("Observed initial image", "Historical small mask", "Exact user mask")[column], fontsize=10)
        axes[index, 0].set_ylabel(case.replace("official_", "").replace("_start", " / start ") + f"\nview {selected}", fontsize=8)
        records.append({"case_id": case, "view": selected, "old_selected_pixels": int(old.sum()), "user_selected_pixels": int(new.sum()), "old_coverage": float(old.mean()), "user_coverage": float(new.mean()), "initial_source": str((pair / "arrays.npz").relative_to(ROOT)), "old_mask_source": row["mask_path"], "user_mask_manifest": PLAN["mask_manifest"]})
    fig.suptitle("Mask geometry comparison on the same observed images", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .97), h_pad=.4, w_pad=.5)
    for suffix in ("pdf", "png"):
        fig.savefig(HERE / ("mask_support_comparison." + suffix), dpi=200)
    plt.close(fig)
    write_csv("mask_figure_sources.csv", records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    audit = Audit()
    audit.pin(HERE / "analysis_plan.json")
    masks = masks_from_original(audit)
    short = existing_short_tables(audit)
    frames, intervals, means = analyze_long(audit, masks)
    if not args.no_figures:
        figures(short, frames)
        mask_figure(audit, masks)
    audit.unchanged()
    inventory = {
        "current_main_study": {"source": "user_background_20261130_b02a3f53072aa9706699", "scientific_pairs": 18, "reused_M0_pairs": 6, "technical_pairs_excluded": 2, "inputs": 3, "seeds": 2, "strict_backend": True},
        "old_strict_comparator": {"source": "strict_pilot_e345fbd3e50a20b3d9c4", "quarter_source": "strict_pilot_d50b0002ee26201b1656", "inputs": 3, "seeds": 2, "scope": "Old small masks and one guided camera; distinct from revised user-mask generation."},
        "historical_default_backend": {"source": "docs/environment/user_background_20261130/historical_case_summary.csv", "inputs": 15, "case_seed_units": 25, "primary_pairs": 75, "scope": "Retrospective descriptive rescoring; not pooled with strict six-unit study; physical-site independence unverified."},
        "old_single_long_pilot": {"source": "long_rollout_20261130_4bafd92baebb9851a5e6", "inputs": 1, "seed": 0, "methods": 3, "scope": "Old small-mask guidance; not pooled with latest user-mask long rollouts."},
        "current_long_rollouts": {"source": PLAN["long_rollouts"]["source_run"], "inputs": 2, "seeds": 1, "methods": 4, "stitched_rollouts": 8, "scientific_chunk_pairs": 48, "technical_chunk_pairs_excluded": 2, "future_frames_per_rollout": 24, "new_inference": False},
        "heldout": {"protocol": "protocols/final.yaml", "status": "not_frozen_do_not_run", "test_manifest_empty": (ROOT / "manifests/test_cases.jsonl").stat().st_size == 0},
        "unavailable_claims": ["Calibrated physical action accuracy", "M1/M3 full action guidance", "Independent physical-scene generalization", "Held-out performance", "Validated LPIPS", "Human-rated generated quality for current cohorts"],
        "notes": "Methods are locality-only; full pairing means lambda_pair=1, not the full action-guidance method M3. No independent scene sample size is asserted."
    }
    write_json("evidence_inventory.json", inventory)
    write_json("existing_analysis_verification.json", {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(), "checks": audit.checks, "max_numeric_error": audit.max_error, "analysis_plan_sha256": sha(HERE / "analysis_plan.json"), "script_sha256": sha(__file__), "source_inputs_sha256": audit.inputs, "long_frame_rows": len(frames), "long_interval_rows": len(intervals), "new_gpu_calls": 0, "inputs_unchanged": True})
    print(json.dumps({"status": "passed", "checks": audit.checks, "short_methods": len(short), "long_frame_rows": len(frames), "long_intervals": len(intervals), "long_both_view_all_future": [r for r in means if r["interval"] == "all_twenty_four_future" and r["view_scope"] == "both_external_equal"]}, indent=2))


if __name__ == "__main__":
    main()
