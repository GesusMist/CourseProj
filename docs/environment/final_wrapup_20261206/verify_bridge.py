#!/usr/bin/env python3
"""Independent native-output audit and matched final mask/camera analysis.

No imports from the generation runner or its evaluator. Controls are excluded
from scientific means. All camera scopes use the original exact user masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from analyze_evidence import (Audit, HERE, ROOT, PLAN, METRICS, frame_metrics,
                              group_mean, masks_from_original, native_arrays,
                              relative_delta, sha, write_csv, write_json, evidence_path)

PROTOCOL = ROOT / "docs/environment/final_mask_bridge_20261206/protocol.json"
PROTOCOL_SHA = "f6f54a81915b394b772e881c0cc55ede926955ef246d55c2492847345da92d1e"
CONFIG = ROOT / "configs/final/wrapup_mask_bridge_20261206.yaml"
ARRAY_KEYS = {"generated_a", "generated_b", "raw_vae_a", "raw_vae_b", "latents_a", "latents_b", "initial", "factual_reference", "mask0", "mask1"}
MODEL_FILES = ["src/causal_guidance/sampling/guided.py", "src/causal_guidance/sampling/paired.py", "src/causal_guidance/sampling/scheduler_adapter.py", "src/causal_guidance/backbone/ctrl_world_adapter.py"]


def exact(audit, x, y, label):
    audit.check(x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y), label)


def scientific(diagnostics):
    return {key: value for key, value in diagnostics.items() if key not in ("method", "denoising_seconds")}


def means_for_pair(audit, arrays, case, seed, method, generation):
    frames = frame_metrics(audit, arrays, case, masks_for_analysis)
    means = group_mean([r for r in frames if 1 <= r["slot"] <= 4], ("view_scope",), METRICS)
    selected = PLAN["selected_views"][case]
    scopes = {"external_" + str(selected): "selected_camera", "external_" + str(1 - selected): "other_camera", "both_external_equal": "both_external_equal"}
    rows = [{"case_id": case, "seed": seed, "method": method, "generation": generation,
             "selected_view": selected, "view_scope": scopes[row["view_scope"]],
             **{metric: row[metric] for metric in METRICS}} for row in means]
    return frames, rows


def source_checks(audit, folder, run, expected_source, expected_config_sha, protocol):
    audit.check(run["status"] == "completed", "Run completed")
    audit.check(run["source_digest"] == run["launch_source_digest"] == expected_source, "Approved launch source")
    audit.check(run["launch_config_sha256"] == expected_config_sha, "Approved launch config")
    audit.pin(CONFIG, expected_config_sha)
    audit.check(run["config"] == yaml.safe_load(CONFIG.read_text()), "Complete launch configuration")
    audit.check(run["config"]["protocol_sha256"] == PROTOCOL_SHA, "Frozen protocol reference")
    audit.check(run["config"]["mask_manifest_sha256"] == PLAN["mask_manifest_sha256"], "Fixed user mask manifest")
    audit.check(run["holdout_consumed"] is False and run["observation_encodings"] == run["noise_draws"] == 0, "No holdout/re-encoding/noise resampling")
    audit.check(run["sources_unchanged"] is True and run["frozen_state_unchanged"] is True, "Producer final source/model gates")
    audit.check(run["frozen_state_sha256"] == run["frozen_state_after_sha256"] == protocol["reference_frozen_state_sha256"], "Frozen model before/after/reference")
    audit.check(run["numerical_backend"] == protocol["reference_numerical_backend"], "Strict backend identity")
    audit.check(run["torch"] == protocol["reference_torch"] and run["gpu"] == protocol["reference_gpu"], "Reference PyTorch/GPU environment")
    sources = run["source_manifest"]
    audit.check(audit.read(folder / "source_manifest.json") == sources, "Source manifest duplicate")
    current_digest = hashlib.sha256()
    inventory = []
    for prefix in ("src", "scripts"):
        for path in sorted((ROOT / prefix).rglob("*.py")):
            name = str(path.relative_to(ROOT))
            inventory.append(name)
            current_digest.update(name.encode())
            current_digest.update(path.read_bytes())
    audit.check(current_digest.hexdigest() == expected_source, "Independent current source digest")
    audit.check(set(inventory) == {name for name in sources if Path(name).parts[0] in ("src", "scripts") and name.endswith(".py")}, "Complete source inventory")
    for name, digest in sources.items():
        audit.pin(evidence_path(name), digest)
    snapshot = folder / "source_snapshot.tar.gz"
    audit.pin(snapshot)
    with tarfile.open(snapshot, "r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        audit.check(len(names) == len(set(names)), "Unique source snapshot members")
        audit.check(all(m.isfile() and not Path(m.name).is_absolute() and ".." not in Path(m.name).parts for m in members), "Regular safe source snapshot members")
        audit.check("configs/local.yaml" not in names, "Private configuration excluded")
        for name, digest in sources.items():
            audit.check(name in names and hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest, "Snapshot bytes " + name)
    old = audit.read(ROOT / protocol["reference_runs"]["user_mask_two_view"]["path"])
    for name in MODEL_FILES:
        audit.check(sources[name] == old["source_manifest"][name], "Unchanged model/sampler implementation " + name)


def audit_pair(audit, folder, name, case, seed, label, run, cached):
    sub = folder / name
    pair = audit.read(sub / "pair.json")
    audit.check((pair["status"], pair["case_id"], pair["seed"], pair["method"]) == ("completed", case, seed, label), "Completed pair identity " + name)
    selected = PLAN["selected_views"][case]
    audit.check(pair["guidance_views"] == [selected] and pair["evaluation_views"] == [0, 1] and pair["historical_selected_view"] == selected, "Selected-only guidance, both-camera evaluation " + name)
    method = "M0" if label == "M0_control" else "B_anchor" if label == "B_anchor" else "M2"
    weight = 0.0 if label == "M2_zero_control" else 1.0
    effective = 1.0 if label == "M2_full" else 0.0
    audit.check(pair["sampling_method"] == method, "Sampler method " + name)
    audit.check(pair["technical_control"] == (label in ("M0_control", "M2_zero_control")), "Technical control disclosure")
    audit.check(pair["settings"] == {**run["config"]["guidance"], "pair_weight": weight}, "Fixed full sampling settings " + name)
    audit.check(pair["source_digest"] == run["source_digest"] and pair["mask_manifest_sha256"] == PLAN["mask_manifest_sha256"], "Pair provenance")
    arrays = native_arrays(audit, sub / "arrays.npz", pair["arrays_sha256"])
    audit.check(set(arrays) == ARRAY_KEYS, "Complete native array inventory")
    for key in ("initial", "factual_reference"):
        exact(audit, arrays[key], cached[key], "Exact cached observation/reference " + key + name)
    for view in (0, 1):
        exact(audit, arrays["mask" + str(view)], masks_for_analysis[(case, view)].astype(np.uint8), "Unchanged user mask " + name + str(view))
    for branch in ("a", "b"):
        for prefix, shape in (("generated_", (3, 5, 3, 192, 320)), ("raw_vae_", (3, 5, 3, 192, 320)), ("latents_", (3, 5, 4, 24, 40))):
            value = arrays[prefix + branch]
            audit.check(value.dtype == np.float32 and value.shape == shape and np.isfinite(value).all(), "Finite correct native shape/dtype " + prefix + branch + name)
        exact(audit, arrays["generated_" + branch], np.clip(arrays["raw_vae_" + branch] / np.float32(2) + np.float32(.5), 0, 1), "Exact raw/clamped decode relationship")
    declared = {row["path"]: row for row in pair["artifacts"]}
    wanted = {"arrays.npz", "guidance_diagnostics.json", "metrics.json"} | {f"{b}_view{v}.mp4" for b in ("a", "b") for v in range(3)}
    if method != "M0":
        wanted.add("gradient_evidence.npz")
    audit.check(set(declared) == wanted and len(declared) == len(pair["artifacts"]), "Full unique artifact inventory")
    for rel, record in declared.items():
        audit.check(Path(rel).name == rel and (sub / rel).stat().st_size == record["bytes"], "Artifact path/size")
        audit.pin(sub / rel, record["sha256"])
    d = audit.read(sub / "guidance_diagnostics.json")
    audit.check(d["method"] == method and d["pair_weight"] == effective and d["anchor_weight"] == (0 if method == "M0" else 1), "Effective loss weights")
    audit.check(d["guidance_steps"] == [30, 40, 45] and d["future_slots"] == [1, 2, 3, 4], "Guidance/frame schedule")
    audit.check(d["step_size"] == d["trust_ratio"] == .001 and d["scale_floor"] == .1 and d["gradient_mode"] == "exact_current_step" and d["staged_vjp"] is True, "Frozen correction mechanism")
    audit.check(d["solver_advances"] == [50, 50] and d["scheduler_step_trace"] == [[{"before": i, "after": i + 1} for i in range(50)]] * 2, "Exactly one solver step each time")
    expected = {"denoiser_forwards": 100 if method == "M0" else 112, "solver_advances": 100,
                "decoder_vjps": 0 if method == "M0" else 6, "denoiser_vjps": 0 if method == "M0" else 6,
                "guidance_per_view_decodes": 0 if method == "M0" else 18}
    audit.check(pair["counters"] == expected, "Independent one-view call counts")
    audit.check(d["denoiser_evaluations"] == [expected["denoiser_forwards"] // 2] * 2 and d["guidance_decoder_evaluations"] == expected["guidance_per_view_decodes"], "Diagnostic call counts")
    for branch, key in (("a", "replay_effective_poses"), ("b", "hold_effective_poses")):
        audit.check(np.array_equal(np.asarray(d["effective_poses_" + branch]), cached[key]), "Exact effective action conditioning")
    audit.check([r["step"] for r in d["guidance_records"]] == ([] if method == "M0" else [30, 40, 45]), "All intended guidance records")
    for correction in d["guidance_records"]:
        audit.check(len(correction["branches"]) == 2, "Both gradient branches")
        for when in ("loss_before", "loss_after"):
            values = correction[when]
            audit.check(all(math.isfinite(float(v)) and v >= 0 for v in values.values()), "Finite recorded local losses")
            audit.near(values["anchor"], .5 * (values["anchor_a"] + values["anchor_b"]), "Recorded branch reduction", 2e-7)
            audit.near(values["total"], values["anchor"] + effective * values["pair"], "Recorded weighted objective", 2e-7)
        for branch in correction["branches"]:
            audit.check(branch["status"] in ("applied", "skipped"), "Explicit correction status")
            if branch["status"] == "applied":
                audit.check(branch["gradient_nonzero"] is True and branch["realized_delta_rms"] > 0, "Applied nonzero correction")
            else:
                audit.check(branch.get("reason") in ("nonfinite_gradient", "zero_gradient_or_strength", "quantized_to_zero", "quantized_trust_region_failed") and branch["realized_delta_rms"] == 0, "Explicit retained skipped-correction reason")
            if label == "M2_zero_control":
                audit.check(branch["status"] == "applied", "Active zero-pair recovery requires an active correction")
            for key in ("gradient_rms", "clean_gradient_rms", "latent_rms", "realized_delta_rms", "requested_delta_rms", "trust_bound"):
                if branch[key] is None:
                    audit.check(key in ("gradient_rms", "clean_gradient_rms") and branch.get("reason") == "nonfinite_gradient", "Missing numeric diagnostic explicitly explained")
                else:
                    audit.check(math.isfinite(branch[key]) and branch[key] >= 0, "Finite correction diagnostic " + key)
            if branch.get("reason") != "nonfinite_gradient":
                audit.near(branch["trust_bound"], .001 * max(branch["latent_rms"], .1), "Trust-bound formula", 2e-9)
            audit.check(branch["realized_delta_rms"] <= branch["trust_bound"] * (1 + 2e-6), "Realized update within trust bound")
    gradients = None
    if method != "M0":
        gradients = native_arrays(audit, sub / "gradient_evidence.npz")
        audit.check(set(gradients) == {f"branch{b}_{key}" for b in (0, 1) for key in ("step", "latent_gradient", "clean_gradient")}, "Complete first gradient evidence")
        for branch in (0, 1):
            audit.check(float(gradients[f"branch{branch}_step"]) == 30, "First saved correction step")
            for key in ("latent_gradient", "clean_gradient"):
                value = gradients[f"branch{branch}_{key}"]
                audit.check(value.dtype == np.float32 and value.shape == (1, 5, 4, 72, 40), "Native saved gradient shape/dtype")
                first = d["guidance_records"][0]["branches"][branch]
                if not np.isfinite(value).all():
                    audit.check(first["status"] == "skipped" and first.get("reason") == "nonfinite_gradient", "Nonfinite saved gradient must be explicitly skipped")
                if first["status"] == "applied":
                    audit.check(np.isfinite(value).all() and np.any(value != 0), "Applied first correction has finite nonzero saved gradients")
    frames, rows = means_for_pair(audit, arrays, case, seed, label, "user_mask_single_view")
    metrics = audit.read(sub / "metrics.json")
    audit.check(metrics == pair["metrics"], "Metrics duplicate")
    for view in (0, 1):
        row = next(r for r in rows if r["view_scope"] == ("selected_camera" if view == selected else "other_camera"))
        producer = metrics["per_view"][view]["future_mean"]
        audit.near(row["Dobs"], producer["drift"], "Independent per-camera Dobs")
        audit.near(row["pair_gap"], producer["pair_gap"], "Independent per-camera branch disagreement")
    combined = next(r for r in rows if r["view_scope"] == "both_external_equal")
    audit.near(combined["Dobs"], metrics["equal_view_mean"]["future_mean"]["drift"], "Independent equal-camera Dobs")
    audit.near(combined["pair_gap"], metrics["equal_view_mean"]["future_mean"]["pair_gap"], "Independent equal-camera disagreement")
    from decord import VideoReader, cpu
    for branch in ("a", "b"):
        for view in range(3):
            video = VideoReader(str(sub / f"{branch}_view{view}.mp4"), ctx=cpu(0), num_threads=1)
            audit.check(len(video) == 5 and video.get_batch(list(range(5))).shape == (5, 192, 320, 3), "All decoded display frames")
            audit.near(video.get_avg_fps(), 5, "Display FPS")
    return arrays, d, gradients, rows, pair, expected


def comparisons(audit, protocol, cached_by_unit):
    rows, costs = [], []
    for record in protocol["comparison_artifacts"]:
        directory = ROOT / record["directory"]
        for name, digest in record["files"].items():
            audit.pin(directory / name, digest)
        pair = json.loads((directory / "pair.json").read_text())
        audit.check((pair["case_id"], pair["seed"], pair["method"], pair["status"]) == (record["case_id"], record["seed"], record["recorded_method"], "completed"), "Pinned comparison identity")
        arrays = native_arrays(audit, directory / "arrays.npz", pair["arrays_sha256"])
        cached = cached_by_unit[(record["case_id"], record["seed"])]
        for key in ("initial", "factual_reference"):
            exact(audit, arrays[key], cached[key], "Matched comparison observation/reference")
        _, means = means_for_pair(audit, arrays, record["case_id"], record["seed"], record["method"], record["reference_role"])
        rows += means
        costs.append({"case_id": record["case_id"], "seed": record["seed"], "method": record["method"], "generation": record["reference_role"], **pair["timing"]})
    return rows, costs


def analyze_comparisons(rows):
    aggregates = group_mean(rows, ("generation", "method", "view_scope"), METRICS)
    for row in aggregates:
        if row["n_rows"] != 6:
            raise AssertionError("Every mean must contain exactly six matched units")
        row["case_seed_units"] = row.pop("n_rows")
        row["inputs"] = 3
        row["seeds_per_input"] = 2
    index = {(r["generation"], r["method"], r["view_scope"], r["case_id"], r["seed"]): r for r in rows}
    contrasts = []
    for case in PLAN["short_cases"]:
        for seed in PLAN["seeds"]:
            for scope in ("selected_camera", "other_camera", "both_external_equal"):
                for method in PLAN["bridge"]["new_methods"]:
                    for contrast, test, reference in (("mask_support", "user_mask_single_view", "old_mask_single_view"), ("second_camera", "user_mask_two_view", "user_mask_single_view")):
                        x = index[(test, method, scope, case, seed)]
                        y = index[(reference, method, scope, case, seed)]
                        contrasts.append({"contrast": contrast, "case_id": case, "seed": seed, "method": method, "view_scope": scope, "test_generation": test, "reference_generation": reference,
                                          **{m + "_difference": x[m] - y[m] for m in METRICS},
                                          **{m + "_relative_percent": relative_delta(x[m], y[m]) for m in METRICS}})
                for generation in ("old_mask_single_view", "user_mask_single_view", "user_mask_two_view"):
                    x = index[(generation, "M2_full", scope, case, seed)]
                    y = index[(generation, "B_anchor", scope, case, seed)]
                    contrasts.append({"contrast": "pairing", "case_id": case, "seed": seed, "method": "M2_full_minus_B_anchor", "view_scope": scope, "test_generation": generation, "reference_generation": generation,
                                      **{m + "_difference": x[m] - y[m] for m in METRICS},
                                      **{m + "_relative_percent": relative_delta(x[m], y[m]) for m in METRICS}})
    aggregate_index = {(r["generation"], r["method"], r["view_scope"]): r for r in aggregates}
    contrast_means = group_mean(contrasts, ("contrast", "method", "view_scope", "test_generation", "reference_generation"), tuple(m + "_difference" for m in METRICS))
    for row in contrast_means:
        test_method = "M2_full" if row["contrast"] == "pairing" else row["method"]
        ref_method = "B_anchor" if row["contrast"] == "pairing" else row["method"]
        x = aggregate_index[(row["test_generation"], test_method, row["view_scope"])]
        y = aggregate_index[(row["reference_generation"], ref_method, row["view_scope"])]
        for metric in METRICS:
            row[metric + "_test_mean"] = x[metric]
            row[metric + "_reference_mean"] = y[metric]
            row[metric + "_relative_percent_of_means"] = relative_delta(x[metric], y[metric])
        subset = [c for c in contrasts if all(c[key] == row[key] for key in ("contrast", "method", "view_scope", "test_generation", "reference_generation"))]
        for metric in METRICS:
            row[metric + "_units_lower"] = sum(c[metric + "_difference"] < 0 for c in subset)
            row[metric + "_units_higher"] = sum(c[metric + "_difference"] > 0 for c in subset)
        row["both_primary_units_lower"] = sum(c["Dobs_difference"] < 0 and c["pair_gap_difference"] < 0 for c in subset)
    return aggregates, contrasts, contrast_means


def plot_bridge(contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    studies = [("mask_support", "user_mask_single_view", "Mask support: user minus small"),
               ("second_camera", "user_mask_two_view", "Second camera: two minus one"),
               ("pairing", "user_mask_single_view", "Single-camera pairing minus anchor")]
    cases = {case: index for index, case in enumerate(PLAN["short_cases"])}
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 5.6))
    for column, (contrast, generation, title) in enumerate(studies):
        for row_index, metric in enumerate(("Dobs", "pair_gap")):
            ax = axes[row_index, column]
            rows = [r for r in contrasts if r["contrast"] == contrast and r["test_generation"] == generation and r["view_scope"] == "both_external_equal"]
            for method, color, offset in (("B_anchor", "#2878B5", -.12), ("M2_full", "#C64630", .12), ("M2_full_minus_B_anchor", "#C64630", 0)):
                subset = [r for r in rows if r["method"] == method]
                if not subset:
                    continue
                for seed, marker in ((0, "o"), (1, "x")):
                    group = [r for r in subset if r["seed"] == seed]
                    ax.scatter([cases[r["case_id"]] + offset + (-.04 if seed == 0 else .04) for r in group], [r[metric + "_difference"] for r in group], color=color, marker=marker, s=35, linewidths=1.2,
                               label=("Anchor" if method == "B_anchor" else "Full pairing") + f", seed {seed}")
            ax.axhline(0, color="black", linewidth=.8)
            ax.grid(axis="y", alpha=.2)
            ax.set_xticks(range(3), ["899", "1799", "18599"])
            ax.set_xlabel("Development input episode")
            if row_index == 0:
                ax.set_title(title, fontsize=9)
            if column == 0:
                ax.set_ylabel(("Background error" if metric == "Dobs" else "Branch disagreement") + " difference")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("All six matched units; both exact user-camera masks; lower differences are better", fontsize=10)
    fig.tight_layout(rect=(0, .06, 1, .96))
    for suffix in ("pdf", "png"):
        fig.savefig(HERE / ("bridge_individual_differences." + suffix), dpi=200)
    plt.close(fig)


def publish_derived_manifest():
    audits = {}
    for name in ("existing_analysis_verification.json", "bridge_independent_verification.json"):
        path = HERE / name
        record = json.loads(path.read_text())
        if record["status"] != "passed":
            raise AssertionError("Cannot publish output pins before audit passes: " + name)
        audits[name] = sha(path)
    outputs = {}
    for pattern in ("*.csv", "*.pdf", "*.png"):
        for path in sorted(HERE.glob(pattern)):
            outputs[path.name] = sha(path)
    if not outputs:
        raise AssertionError("No derived scientific outputs")
    value = {"status": "passed", "outputs": outputs, "audits": audits}
    temporary = HERE / "derived_outputs_manifest.json.tmp"
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(HERE / "derived_outputs_manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--expected-source", required=True)
    parser.add_argument("--expected-config-sha", required=True)
    args = parser.parse_args()
    audit = Audit()
    audit.pin(HERE / "analysis_plan.json")
    audit.pin(PROTOCOL, PROTOCOL_SHA)
    protocol = json.loads(PROTOCOL.read_text())
    global masks_for_analysis
    masks_for_analysis = masks_from_original(audit)
    folder = evidence_path(args.run).absolute()
    run = audit.read(folder / "run.json")
    source_checks(audit, folder, run, args.expected_source, args.expected_config_sha, protocol)
    audit.check(run["specification"]["comparison_artifacts"] == protocol["comparison_artifacts"], "All pinned historical comparisons")
    cached = {}
    for unit in run["specification"]["units"]:
        directory = folder / "inputs" / f"{unit['case_id']}_seed{unit['seed']}"
        original_directory = evidence_path(unit["inputs"])
        audit.pin(original_directory / "inputs.npz", unit["inputs_sha256"])
        cached[(unit["case_id"], unit["seed"])] = native_arrays(audit, directory / "inputs.npz", unit["inputs_sha256"])
        audit.pin(original_directory / "provenance.json", unit["reference_provenance_sha256"])
        original = json.loads((original_directory / "provenance.json").read_text())
        copied = audit.read(directory / "provenance.json")
        audit.check(copied["case"] == original["case"] and copied["observation_reencoded"] is False and copied["noise_resampled"] is False, "Untouched cached input provenance")
    audit.check(set(cached) == {(case, seed) for case in PLAN["short_cases"] for seed in PLAN["seeds"]}, "Six exact intended units")
    schedule = []
    for case in PLAN["short_cases"]:
        for seed in PLAN["seeds"]:
            labels = ["M0_control", "B_anchor", "M2_zero_control", "M2_full"] if case == PLAN["short_cases"][0] and seed == 0 else ["B_anchor", "M2_full"]
            schedule += [(case, seed, label, f"{case}_seed{seed}_{label}") for label in labels]
    audit.check(run["pairs"] == [r[3] for r in schedule], "All fourteen outputs in gated execution order")
    rows, costs = [], []
    controls = {}
    counts = Counter()
    correction_statuses = Counter()
    skipped_corrections = []
    for case, seed, label, name in schedule:
        arrays, diagnostics, gradients, means, pair, counted = audit_pair(audit, folder, name, case, seed, label, run, cached[(case, seed)])
        counts.update(counted)
        for correction in diagnostics["guidance_records"]:
            for branch, record in enumerate(correction["branches"]):
                correction_statuses[record["status"]] += 1
                if record["status"] == "skipped":
                    skipped_corrections.append({"pair_id": name, "step": correction["step"], "branch": branch, "reason": record["reason"]})
        if case == PLAN["short_cases"][0] and seed == 0 and label in ("M0_control", "B_anchor", "M2_zero_control"):
            controls[label] = (arrays, diagnostics, gradients)
        if label not in ("M0_control", "M2_zero_control"):
            rows += means
            costs.append({"case_id": case, "seed": seed, "method": label, "generation": "user_mask_single_view", **pair["timing"]})
    audit.check(dict(counts) == protocol["expected_counts"] == run["counts"], "Complete independently reconstructed model-call counts")
    reference = protocol["m0_reference"]
    for filename, digest in reference["files"].items():
        audit.pin(ROOT / reference["directory"] / filename, digest)
    old_m0 = native_arrays(audit, ROOT / reference["directory"] / "arrays.npz")
    for key in ARRAY_KEYS - {"mask0", "mask1"}:
        exact(audit, controls["M0_control"][0][key], old_m0[key], "Exact native unguided bridge " + key)
    old_diagnostics = audit.read(ROOT / reference["directory"] / "guidance_diagnostics.json")
    audit.check(scientific(controls["M0_control"][1]) == scientific(old_diagnostics), "Exact unguided scientific records")
    for key in ARRAY_KEYS:
        exact(audit, controls["B_anchor"][0][key], controls["M2_zero_control"][0][key], "Active-zero native recovery " + key)
    audit.check(scientific(controls["B_anchor"][1]) == scientific(controls["M2_zero_control"][1]), "Active-zero scientific records")
    for key in controls["B_anchor"][2]:
        exact(audit, controls["B_anchor"][2][key], controls["M2_zero_control"][2][key], "Active-zero first gradients " + key)
    old_rows, old_costs = comparisons(audit, protocol, cached)
    rows += old_rows
    costs += old_costs
    aggregates, contrasts, contrast_means = analyze_comparisons(rows)
    audit.check(len(rows) == 108 and len(aggregates) == 18 and len(contrasts) == 126, "Full comparison analysis dimensions")
    write_csv("bridge_per_unit.csv", rows)
    write_csv("bridge_aggregates.csv", aggregates)
    write_csv("bridge_method_means.csv", aggregates)
    write_csv("bridge_case_seed_contrasts.csv", contrasts)
    write_csv("bridge_contrast_means.csv", contrast_means)
    write_csv("bridge_contrasts.csv", contrast_means)
    write_csv("bridge_pair_costs.csv", costs)
    write_csv("bridge_method_costs.csv", group_mean(costs, ("generation", "method"), ("sampling_seconds", "pair_seconds", "peak_allocated_bytes", "peak_reserved_bytes")))
    plot_bridge(contrasts)
    audit.unchanged()
    report = {"status": "passed", "created_utc": datetime.now(timezone.utc).isoformat(), "checks": audit.checks,
              "max_numeric_error": audit.max_error, "run_id": folder.name, "run_json_sha256": sha(folder / "run.json"),
              "source_digest": args.expected_source, "config_sha256": args.expected_config_sha, "protocol_sha256": PROTOCOL_SHA,
              "analysis_plan_sha256": sha(HERE / "analysis_plan.json"), "script_sha256": sha(__file__),
              "analysis_helper_sha256": sha(HERE / "analyze_evidence.py"), "new_scientific_pairs": 12, "technical_pairs_excluded": 2,
              "native_videos_checked": 84, "historical_comparison_pairs": 24, "new_native_control_array_equalities": 24,
              "correction_status_counts": dict(correction_statuses), "skipped_corrections": skipped_corrections,
              "source_inputs_sha256": audit.inputs, "all_inputs_unchanged": True,
              "conclusion_scope": "Descriptive development locality comparisons only; no held-out, physical independence or action-accuracy claim."}
    write_json("bridge_independent_verification.json", report)
    publish_derived_manifest()
    print(json.dumps({"status": "passed", "checks": audit.checks, "run": folder.name, "main_both_camera_results": [r for r in aggregates if r["view_scope"] == "both_external_equal"], "both_camera_contrasts": [r for r in contrast_means if r["view_scope"] == "both_external_equal"]}, indent=2))


if __name__ == "__main__":
    main()
