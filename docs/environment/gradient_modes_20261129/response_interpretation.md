# Independent interpretation of the gradient-mode responses

The simplified direct path is **not a demonstrated fix** at this state. Its actual losses vary by branch, objective and strength, and reducing the nominal strength does not reliably improve the response. These conclusions use the passed independent native audit (3,350 checks), with all four previous full-strength probes reproduced exactly. All 16 saved CPU clone latents and deltas also match the new GPU clones exactly.

This is one development case, one seed and one denoising step. The sixteen single-branch conditions and eight joint calculations are dependent measurements, not independent trials. Neither direction is higher-precision ground truth. The other original branch remains fixed in each single-branch probe; joint losses are recomputed from both corresponding updated videos.

For single-branch probes, the active objective falls in 5/8 full-computed conditions (anchor 2/4, combined 3/4) and 3/8 direct conditions (anchor 2/4, combined 1/4). The direct mode has lower active loss than its matched full-computed condition in 2/8 comparisons. These counts describe this grid only. Every computed first-order active projection is negative, yet eight actual responses increase the active objective. This does not isolate BF16, nonlinearity, quantization, or another component as the cause.

The table shows **percent change from the common original state**, using independent FP64 pixel-energy reconstruction. Negative means lower loss. The active objective is anchor for anchor-guided updates and anchor+pair for combined-guided updates.

| Objective | Direction | Step | Anchor % | Pair % | Active objective % |
|---|---|---:|---:|---:|---:|
| anchor | full computed | 0.00100 | +0.1334 | +5.8151 | +0.1334 |
| anchor | full computed | 0.00025 | -0.0353 | -7.3520 | -0.0353 |
| anchor | direct | 0.00100 | +0.8087 | -4.2240 | +0.8087 |
| anchor | direct | 0.00025 | +0.2219 | +1.9971 | +0.2219 |
| combined | full computed | 0.00100 | +0.5438 | -13.8281 | -1.5560 |
| combined | full computed | 0.00025 | +1.1128 | -0.8734 | +0.8226 |
| combined | direct | 0.00100 | -0.4431 | +5.9749 | +0.4946 |
| combined | direct | 0.00025 | +0.7443 | -7.0390 | -0.3929 |

Only the full-computed anchor update at 0.00025 lowers both joint anchor and pair energies in this grid. Its joint anchor reduction is small, and it combines a worse replay-branch anchor with a better hold-branch anchor. It should not be promoted as uniform stabilization or selected as a new default from this single retrospective state.

The full combined update at 0.001 lowers joint total energy by reducing pair disagreement while increasing anchor error. The direct combined update at 0.00025 shows the same kind of tradeoff. Conversely, the direct combined update at 0.001 reduces anchor error while increasing pair disagreement and total energy. A favorable combined loss alone therefore remains insufficient for the original background-stability claim.

The mode comparison also changes realized movement: at 0.001, hold-branch direct updates back off and realize about half the full-update RMS. Both modes remain bounded, but a bound controls displacement rather than guaranteeing improvement. Exact CPU/GPU clone agreement validates the arithmetic comparison here; it does not make nominal strengths equivalent or establish derivative accuracy.

The next scientific question is whether a prespecified correction can check actual local response and reject an unwanted increase, then retain a benefit over complete development rollouts. That would require new evidence. An independently checked action-sensitive measure is still needed before claiming preserved robot motion. The saved camera-band analysis is spatial accounting only.

All single and joint rows, exact input identities, descriptive counts and limitations are retained in [response_interpretation.json](response_interpretation.json). The raw evidence is [independently audited](independent_verification.json). The first audit attempt and its supplemental FP32-versus-FP64 percentage-basis correction are preserved; no model rerun or relaxed tolerance was used to resolve that bookkeeping error.
