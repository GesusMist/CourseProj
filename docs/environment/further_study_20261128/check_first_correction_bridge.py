"""Offline bridge from diagnostic clones to the first real sampler correction."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/milestone2"
PRECISION = BASE / "precision_diagnostic_20261128_761e6b2ea535fa0ea477"
SENTINEL = BASE / "strict_pilot_69ffb77c1783aa0cb137"
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
p = json.loads((PRECISION / "run.json").read_text())
s = json.loads((SENTINEL / "run.json").read_text())
assert p["status"] == s["status"] == "completed"

def load(entry):
    path = PRECISION / entry["path"]
    assert sha(path) == entry["sha256"]
    return torch.load(path, map_location="cpu", weights_only=True)

with np.load(PRECISION / "observed_inputs.npz", allow_pickle=False) as x:
    initial = x["initial"][1].astype(np.float64)
    mask = x["mask"].astype(bool)

def losses(videos, pair_weight):
    a, b = [v.double().numpy()[1:] for v in videos]
    anchor_a = float(np.abs(a - initial)[..., mask].mean())
    anchor_b = float(np.abs(b - initial)[..., mask].mean())
    anchor = (anchor_a + anchor_b) / 2
    pair = float(np.abs(a - b)[..., mask].mean())
    return dict(anchor_a=anchor_a, anchor_b=anchor_b, anchor=anchor, pair=pair,
                total=anchor + pair_weight * pair)

snapshot = load(p["state_snapshot"])
report = dict(status="running", model_or_gpu_calls=0, methods={},
    precision_run_sha256=sha(PRECISION / "run.json"), sentinel_run_sha256=sha(SENTINEL / "run.json"),
    script_sha256=sha(__file__),
    limitations=["The sampler saves first-step gradients and scalar losses, not the first-step decoded pixels or latent deltas.",
                 "Pixel losses reconstructed from both diagnostic clones are compared with recorded sampler losses; pixel identity is not directly tested.",
                 "This is one case, seed and correction step; it does not establish action accuracy."])
for method, objective, weight in (("B_anchor", "anchor", 0), ("M2", "combined", 1)):
    folder = SENTINEL / ("official_899_start8_seed0_" + method)
    pair_record = json.loads((folder / "pair.json").read_text())
    entry = json.loads((folder / "guidance_diagnostics.json").read_text())["guidance_records"][0]
    assert entry["step"] == 30
    comparisons = {}
    updated_videos = []
    with np.load(folder / "gradient_evidence.npz", allow_pickle=False) as arrays:
        for branch in (0, 1):
            info = p["branches"][str(branch)]
            terms = load(info["denoiser"][objective]["artifact"])
            for key in ("clean_gradient", "latent_gradient"):
                value = arrays[f"branch{branch}_{key}"]
                reference = terms[key].numpy()
                equal = value.dtype == reference.dtype and value.shape == reference.shape and value.tobytes() == reference.tobytes()
                comparisons[f"branch{branch}_{key}"] = equal
                assert equal
            assert int(arrays[f"branch{branch}_step"]) == 30
            response = info["responses"][objective]
            for key, value in response["correction"].items():
                assert entry["branches"][branch][key] == value, (method, branch, key)
            updated_videos.append(load(response["artifact"])["decoded_view1"])
    before = losses([snapshot[f"branch{branch}_decoded_view1"] for branch in (0, 1)], weight)
    after = losses(updated_videos, weight)
    for stage, independent in (("loss_before", before), ("loss_after", after)):
        for key, value in independent.items():
            assert np.isclose(value, entry[stage][key], rtol=1e-6, atol=1e-8), (method, stage, key)
    report["methods"][method] = dict(gradient_native_bytes_equal=comparisons,
        correction_statistics_exact=True, joint_losses_reconstructed_from_both_clones=True,
        recorded_before=entry["loss_before"], recorded_after=entry["loss_after"],
        reconstructed_before_fp64=before, reconstructed_after_fp64=after,
        relative_changes_percent={key: 100 * (after[key] - before[key]) / before[key] for key in before},
        guidance_diagnostics_sha256=sha(folder / "guidance_diagnostics.json"),
        gradient_evidence_sha256=sha(folder / "gradient_evidence.npz"))
report["status"] = "passed"
out = Path(__file__).parent / "first_correction_bridge.json"
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(dict(status=report["status"], methods={key: value["relative_changes_percent"] for key, value in report["methods"].items()}), indent=2))
