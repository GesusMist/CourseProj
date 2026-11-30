# Final-day development study — November 29, 2026

The user reports one day until the final presentation. This continuation focuses
on checking the limits of the completed result and testing a simpler gradient
approximation. The user clarified that the talk is ten minutes and requested
research only; presentation preparation has stopped. Phase 2 remains active;
the deadline does not itself activate a held-out experiment.

## What the project can say

We built and tested a way to guide a frozen robot-video predictor during sampling.
The main comparison asks whether making two action-conditioned futures agree adds
value beyond keeping each background close to the starting image. In the strict
three-window/two-seed study, it did not: the weaker paired setting still averaged
0.96% more background drift and 29.54% more pair disagreement than independent
anchoring. That is a useful controlled negative result, with reproducibility and
zero-pair recovery checks, rather than a demonstrated improvement in robot control.

The offline work described below reuses saved outputs. It adds no model training,
generator calls, GPU allocation, independent scene or final holdout case.
A separate bounded gradient-mode response experiment has now completed and passed
independent verification. The current source passes 255 CPU tests; the earlier
offline analysis was conducted on the preserved November 28 source epoch.

## Completed gradient-mode experiment: the simpler direction is not a reliable fix

Job **3287175**, run `gradient_modes_20261129_c4ce4a6de443a721fcea`, completed on
`fc024`. It reused the original `official_899_start8`, seed 0, external view 1,
immediately before denoising correction 30. Both action branches, anchor and
combined objectives, and requested strengths 0.001 and 0.00025 were fixed before
execution. The model, cached inputs and BF16 precision stayed unchanged.

The full mode retains the decoder and denoiser derivative paths. The simpler mode
uses the existing `stop_gradient_denoiser` implementation: it retains the decoder
derivative and omits the denoiser derivative. The exact native multiply and BF16
cast were checked against the saved direct gradient. The word `exact_current_step`
names the full computational graph; neither computed gradient is numerical ground
truth for this study.

There were **16 separately evaluated clone updates on one saved state**, with the other
branch held fixed. These are dependent experimental conditions, not sixteen
independent cases. The experiment made two original-state prediction/decode checks
and sixteen updated prediction/decode evaluations. It reused verified derivatives,
made no new backward calls and advanced no solver. Eight secondary paired-loss rows
were recomputed from corresponding updated branch decodes, without extra model
calls; the two separate pair-loss changes were never simply added.

The simpler mode lowered its active objective in **3 of 8 single-branch probes**,
versus **5 of 8** for the full mode. It was worse in **6 of 8 matched comparisons**.
For the recombined two-branch rows, active loss decreased in one of four simpler-mode
conditions and two of four full-mode conditions. These counts describe this state
only and are not population success rates. Smaller requested steps sometimes
reverse the sign of the response; they do not guarantee a safer loss change.

| Objective | Gradient mode | Requested step | Anchoring change | Pair-disagreement change | Active-objective change |
|---|---|---:|---:|---:|---:|
| Anchor | Full | 0.001 | +0.133% | +5.815% | +0.133% |
| Anchor | Full | 0.00025 | −0.035% | −7.352% | −0.035% |
| Anchor | Skip denoiser derivative | 0.001 | +0.809% | −4.224% | +0.809% |
| Anchor | Skip denoiser derivative | 0.00025 | +0.222% | +1.997% | +0.222% |
| Combined | Full | 0.001 | +0.544% | −13.828% | −1.556% |
| Combined | Full | 0.00025 | +1.113% | −0.873% | +0.823% |
| Combined | Skip denoiser derivative | 0.001 | −0.443% | +5.975% | +0.495% |
| Combined | Skip denoiser derivative | 0.00025 | +0.744% | −7.039% | −0.393% |

This table recombines both updated branches. Positive means a loss increase;
negative means a decrease. The active objective is anchor loss for anchor probes
and anchor-plus-pair loss for combined probes. Percentages above use the recorded
FP32 loss scalars, independently checked against FP64 pixel reconstruction.
All sixteen single-branch results and controller statistics remain in the
[complete CSV](environment/gradient_modes_20261129/analysis/single_branch.csv),
with the [paired rows](environment/gradient_modes_20261129/analysis/recombined_pair.csv)
and [independent interpretation](environment/gradient_modes_20261129/response_interpretation.md).

![Actual local response, with both branches recombined](environment/gradient_modes_20261129/analysis/local_response_comparison.png)

The requested step and trust bound are matched, but realized magnitudes are not
identical. At step 0.001, the hold-branch simpler updates have only 0.526 and 0.508
times the full-mode update norm for anchor and combined objectives, after native
backoff. The smaller-step rows retain all rounding effects as well. This compares
the two implemented methods under the same controller; it does not isolate a
pure direction effect at an exactly equal realized dose.

The [saved-gradient geometry](environment/gradient_modes_20261129/saved_gradient_geometry.md)
shows direct/full cosines of 0.032–0.091 and strong cancellation between the direct
and model contributions. The [camera-band accounting](environment/gradient_modes_20261129/camera_band_shares.md)
shows that near-orthogonality remains within the selected camera's latent band.
Cross-camera energy alone does not account for it. These observations describe
computed vectors, not a located numerical bug, true derivative error or physical
causality.

The [independent audit](environment/gradient_modes_20261129/independent_verification.json)
passed **3,350 checks**, covering 19 new tensor files / 168 tensors, all sixteen
updates, all eight paired rows, four exact previous-response bridges, and all
32 CPU/GPU predicted updated-latent/delta identities. A supplemental audit check
initially compared percentages derived from FP32 scalars with an older FP64
reconstruction. That bookkeeping error was corrected by matching the calculation
basis; the failed attempt is retained, and no tolerance or model outcome changed.

This is not a complete-video comparison, an action-accuracy result, or a gradient
runtime benchmark: both modes reused stored derivatives. The simpler mode should
not be promoted as a fix on this evidence.

## New check: is the result caused by the exact mask boundary?

Before calculating new region outcomes, we fixed four regions: the original mask,
its one-pixel interior, its three-pixel interior, and its three-pixel boundary.
Every region stays inside the original initial-image background annotation.
We retained all six case/seed units and five settings, including active zero-pair
recovery. Both clamped display values and unclamped native values mapped to the
same intensity units were evaluated separately. The analysis has 240 region rows
from the same 30 matrix pairs; these are not 240 independent examples.

The mean result survives all four region definitions: quarter- and full-weight
pairing both remain worse than anchoring on drift and disagreement. Full-weight
pairing is worse on both metrics in all six units in every region. The weaker
setting has more sensitive individual rankings: its three-pixel-interior drift
wins in three units and loses in three, while its mean remains worse. Thus the
average finding survives this limited check, but small per-case differences should
not be described as universal.

| Region | Quarter minus anchor: drift | Quarter minus anchor: disagreement | Full minus anchor: drift | Full minus anchor: disagreement |
|---|---:|---:|---:|---:|
| Original | +0.00007516 | +0.00045967 | +0.00049118 | +0.00133314 |
| One-pixel interior | +0.00007583 | +0.00048010 | +0.00049346 | +0.00138363 |
| Three-pixel interior | +0.00007844 | +0.00049917 | +0.00050862 | +0.00147451 |
| Three-pixel boundary | +0.00007160 | +0.00038810 | +0.00046555 | +0.00107023 |

Values are descriptive means of RGB L1 differences across six reused units;
positive is worse. The raw and clamped masked scores match exactly in this saved
sample. That does not rule out numerical or clipping effects elsewhere in the
image or during sampling. Original-mask results exactly recover the November 28
audit, and zero-pair output arrays recover anchoring.

![All-unit region comparison](environment/presentation_study_20261129/robustness/figures/mask_robustness.png)

The masks themselves cover only **1.32–2.22% of an image**. Three-pixel interiors
retain 496–896 pixels, and boundaries retain 318–468; none falls below the frozen
64-pixel reporting threshold. This is evidence about small background regions,
not a whole-image fidelity or physical-background validation.

![Actual original-image evaluation support](environment/presentation_study_20261129/robustness/figures/mask_support.png)

## New check: where do guided outputs change?

We compared every guided output against its matched unguided output, using the
same inputs, actions and initial noise. Pixel changes are not confined to the
annotated background. For quarter-weight pairing, the mean absolute edit per
pixel is 0.001986 inside and 0.001780 outside the mask on the selected camera.
Across the six units, the mean inside-to-outside per-pixel ratio is 1.12 and the
mean fraction of total absolute edit inside is 2.10%. Both denominators matter:
the mask occupies only a small part of the image.

These are changes in generated pixel values, not measures of robot movement or
damage. Outside-mask regions contain robot, objects, other background and possible
artifacts; they are not validated robot masks. A localized loss does not guarantee
that the resulting output edits stay local. All views and both intensity domains
are retained in the [edit-locality CSV](environment/presentation_study_20261129/robustness/edit_locality.csv).

## Motion measurement and research positioning

A separate fixed-view feasibility review examines the saved initial, factual and
generated endpoint images across all six units. It retains ambiguous cases and
does not convert assistant visual judgments into human truth or calibrated action
scores. Its detailed record is in the dated evidence directory. Alternate views
help reveal coarse posture changes in case 899, while case 18599 remains ambiguous,
with little apparent recorded motion. Case 1799 is still the best candidate for careful endpoint
labeling; no method ranking in motion is established.

The [November 29 primary-source refresh](environment/presentation_study_20261129/research_refresh.md)
confirms that inference-time guidance and action-sensitive world-model evaluation
remain active topics. Our contribution should be presented as an audited baseline
comparison and a carefully scoped negative result. We should not claim the first
training-free guidance method, a new state of the art, or learned physical laws.
Recent evaluation work also distinguishes visual plausibility, action response
and background stability, and validates or abstains on unreliable measurements.

## What follows from the completed study

Keep independent anchoring as the stability reference and retain the paired
negative result. Neither changing the gradient path nor shrinking the requested
step reliably resolves local finite-update behavior at the tested state.

A useful next numerical experiment would test an explicit actual-loss acceptance
or backtracking rule. It must keep anchoring and pair agreement separate: accepting
a decrease in their sum can still worsen anchoring, as the full combined update
already demonstrates. Such a safeguard would need a new fixed protocol and a
complete-rollout comparison; it is not an implemented or proven improvement here.

Independent robot-motion measurement is still required before judging the
stability–action tradeoff or enabling M1/M3. The alternate-view feasibility study
helps identify candidates but does not close that gap. Do not spend the final
holdout or launch a broad parameter sweep to seek a favorable result.

This research round is complete. The GPU job used **420 allocated seconds / seven
minutes**, approximately **15.75 SU** at the checked 135 SU/hour rate. This is an
allocation-time estimate, not posted billing. Cumulative project allocation is
13,747 seconds / 3.818611 GPU-hours; conservative reservations are 13 of the local
14-hour cap. No project job remains active. See the
[final accounting](environment/gradient_modes_20261129/job_accounting.json).

## Reproduction and evidence

The frozen definitions are in [robustness_protocol.json](environment/presentation_study_20261129/robustness_protocol.json).
The [analysis script](environment/presentation_study_20261129/analyze_robustness.py)
reads native arrays and checks their recorded hashes. It does not change original
masks or model artifacts. Results, all per-unit rows and input hashes are in
[robustness/results.json](environment/presentation_study_20261129/robustness/results.json).
Run it with the existing project Python and a fresh `--output` directory; it refuses
to overwrite completed results. The old full project ZIP plus the latest November
28 update contain the required historical native arrays.

The earlier robustness producer and auditor pin the November 28 source digest
`9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59`.
To recheck them, use a separate workspace from the original full ZIP and November
28 further-study update, copy today's offline study scripts/evidence there, and
retain the November 28 integrity JSON. Do not overwrite the current workspace.
The new gradient-mode run uses source
`cc6f511e7fe79a84a4ac87ac4da9baeeafe5118218b4ca2120a9816d8b10d16c`,
with [255-test validation](environment/gradient_modes_20261129/cpu_validation/validation.json).
Both epochs and their executed source snapshots remain preserved.

The [November 29 research update ZIP](../artifacts/CS689Zhengzhong_research_update_20261129.zip)
contains today's research evidence, native diagnostic artifacts, source, tests and
accounting. It supplements the original project ZIP plus the November 28 further
study update. It contains no presentation deck.
