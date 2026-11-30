# Further study findings — November 28, 2026

## Plain-language result

This round is complete. The project asks whether making two action-conditioned
predicted futures agree helps more than simply keeping each background close to
the starting image. On the three development windows tested with two seeds each,
simple anchoring remains the better reference for background stability.

Reducing the pairing weight from 1 to 0.25 improves both measured background
scores in all six case/seed units. But compared with anchoring alone, the weaker
pairing still averages about **1% more background drift and 30% more disagreement
between the futures**. No unit improves both scores over anchoring. This is a
useful negative result, not evidence that the proposed paired method wins.

We also established exact repeatability for one complete rollout under strict
settings and exact recovery of anchoring when pairing is switched off in all six
units. The local numerical probes explain why we must check finished videos:
a small gradient-based change can reduce its combined objective while making
background fidelity worse. They do not isolate a single numerical cause.

Review the [six-unit video comparison](environment/further_study_20261128/video_review.html),
[metric summary](environment/further_study_20261128/results_summary.json), and
[verified study update ZIP](../artifacts/CS689Zhengzhong_further_study_20261128.zip).
Extract the update over the original project ZIP; the update contains this round
and the earlier November 28 continuation. No user action is required to complete
these experiments. The next research priority is reliable, independent measurement
of robot motion before making any action-quality claim.

## What was measured

Job **3285907**, run `precision_diagnostic_20261128_761e6b2ea535fa0ea477`, completed
on the original `official_899_start8` input, seed 0, external camera 1, immediately
before diffusion correction 30. It restored the original BF16 latent and reused
the exact saved inputs, model weights, pixel cotangents and clean-space gradients.
There was no prefix resampling, model training, scheduler advance or holdout use.

The independent audit passed **2,322 checks**, covering **31 tensor files and
192 native tensors**. All reference/repeat controls match exactly. Model weights
and executed source remained unchanged. See the
[independent verification](environment/further_study_20261128/precision_independent_verification.json)
and [prespecified protocol](further_study_protocol_20261128.md).

## Where the computed gradients differ

Let C be the combined-objective clean gradient, A the anchoring gradient, P the
pairing gradient, S the explicit native FP32 sum A+P, and F the unchanged native
denoiser VJP calculation. Separate the observed discrepancy into:

- Total: F(C) − [F(A)+F(P)].
- Incoming-gradient difference: F(C) − F(S).
- Response nonadditivity: F(S) − [F(A)+F(P)].

Saved tensors are combined in FP64 for this bookkeeping. The underlying model
and backward calculations remain in their original precision.

| Relative L2 norm, common separate-gradient-sum denominator | Replay branch | Hold branch |
|---|---:|---:|
| Total latent-gradient discrepancy | 7.8537% | 21.8329% |
| Incoming-gradient component | 4.3181% | 8.1447% |
| Native denoiser-VJP response component | 8.5114% | 24.5241% |
| Cosine between the two residual components | −0.40010 | −0.47835 |

The components partly cancel. Their percentages cannot be added or interpreted
as shares of a cause. F includes the direct path, cotangent conversion, model
backward and final addition; this experiment does not identify one faulty kernel.

At the decoder stage, the combined pixel cotangent equals the explicit native
FP32 sum exactly. The decoder's combined-versus-separately-computed gradient
discrepancy remains 0.7760% replay and 1.0301% hold. Thus changing only the final
addition cannot remove all of the observed disagreement.

No higher-precision model/derivative ground truth was measured. These values are
differences between computed quantities, not validated errors relative to a true
gradient. The existing implementation label `exact_current_step` refers to its
backpropagation path, not exact floating-point arithmetic.

## Actual local response, including the unfavorable results

Each probe updates a **clone of one branch**, using the existing step size and
trust ratio 0.001. The other branch's original decoded prediction stays fixed.
The four probes are separate; this is not a measurement of updating both branches
together. Losses are recomputed from saved unclamped decoded pixels, with future
slots 1–4 and the original background mask.

| Changed branch and update | Anchoring loss change | Pair-disagreement loss change | Joint loss change |
|---|---:|---:|---:|
| Replay, anchoring gradient | −0.1630% | +1.8167% | +0.1262% |
| Replay, combined gradient | +0.0243% | −2.8576% | −0.3968% |
| Hold, anchoring gradient | +0.2965% | −8.3482% | −0.9666% |
| Hold, combined gradient | +0.5196% | −9.9465% | −1.0096% |

Positive means the named loss increased. Anchoring loss here averages both
branches, even though only one branch changes. The initial anchoring, pair and
joint losses are approximately 0.00919344, 0.00157303 and 0.01076647.
The table reports relative changes from the recorded FP32 loss values; independent
FP64 pixel recomputation agrees within the documented numerical tolerances.

Both combined-gradient probes lower the joint loss while increasing anchoring
loss. Three of the four probes increase anchoring loss. The hold anchoring-only
probe increases anchoring loss even though its first-order prediction is negative.
The replay anchoring-only probe increases joint loss. All four findings are kept.

The trust bound limits the size of the latent change; it is not a line search
that guarantees loss reduction. Finite update size, nonlinear/nonsmooth losses,
quantization and finite-precision derivatives have not been isolated as causes of
the prediction-versus-response differences. These results concern one state and
do not measure final video quality or physical action correctness.

An additional offline check connects these probes to the real sampler. All eight
first-correction clean/latent gradient arrays (two branches for B_anchor and M2)
match the controlled diagnostic exactly. The correction statistics also match.
Reconstructing losses from both saved updated clone videos agrees with the
sampler's recorded first-step joint losses:

| Actual step-30 method update, both branches changed | Anchoring change | Pair-disagreement change | Method's active objective change |
|---|---:|---:|---:|
| B_anchor | +0.1334% | +5.8151% | +0.1334% |
| M2 | +0.5438% | −13.8281% | −1.5560% |

B_anchor's active objective excludes the pair term; M2 includes it. The real
sampler therefore exhibits the same background-versus-agreement tradeoff at this
step. B_anchor nevertheless produces a better final masked-drift score than M0
on this example, so one unfavorable step does not rank the finished videos.
The sampler did not save intermediate decoded pixels or latent deltas; this
bridge tests saved gradients, correction statistics and reconstructed scalar
losses, rather than claiming a direct intermediate-pixel identity test. See the
[offline bridge](environment/further_study_20261128/first_correction_bridge.json).

## Complete-rollout reliability controls

The first strict complete-rollout control, **3285909**, completed as
`strict_pilot_69ffb77c1783aa0cb137`. Its independent audit passed: three method
pairs, six branches, all eighteen camera videos decoded, twelve applied branch
corrections, zero skips, and unchanged source and frozen weights. Inputs are
byte-identical to the original cached case/seed.

| Method, one case/seed | Masked background drift | Pair background disagreement |
|---|---:|---:|
| M0 | 0.00942524005 | 0.00177630256 |
| B_anchor | 0.00876199946 | 0.00233457855 |
| M2, pair weight 1 | 0.00930456356 | 0.00323479253 |

Lower is better for these two metrics. M2 is worse than anchoring by 0.00054256
drift and 0.00090021 disagreement. This is one development case/seed, not an
estimate over independent scenes. See the
[artifact audit](environment/further_study_20261128/strict_sentinel_verification.json)
and [evaluation](environment/further_study_20261128/strict_sentinel_evaluation/summary.json).

Fresh-process repetition **3285911** completed as
`strict_pilot_2a197612988f373dfe65` and passed independent verification. All **39
saved native arrays** match exactly: nine M0 arrays and fifteen each for B_anchor
and M2, including six first-correction gradient-evidence arrays per guided method.
Scientific correction/loss records, scheduler traces and requested/effective
actions also match exactly after excluding declared runtime/identity fields.
Both jobs ran on `fc024`; this does not establish cross-device repeatability.
The later quarter-weight campaign has no separate fresh-process repeat of its own.
Raw scheduler metadata also matches exactly, so the documented treatment of
unordered default-name metadata was not needed for this comparison. See the
[repeat audit](environment/further_study_20261128/strict_process_repeat_verification.json).

Active zero-pair control **3285913** completed as
`strict_pilot_efb282fa943d192ae73d`. M2 with pair weight zero reproduces B_anchor
exactly across all fifteen saved arrays and scientific correction records.
Both methods remain active: twelve branch corrections, zero skips. All twelve
camera videos and provenance checks passed. This completes the prespecified
one-case reliability gates. A temporary empty billing-service response stopped the first repeat
launch before any scheduler RPC. The live query recovered, and the unchanged
submission guard then accepted the versioned repetition.

## Three-window weight study

The strict baseline, job **3285915**, completed eighteen pairs in run
`strict_pilot_e345fbd3e50a20b3d9c4`: three original development windows, seeds 0
and 1, and methods M0/B_anchor/M2. Its independent audit verified all 108 camera
videos, 72 applied branch corrections with no skips, the six pinned caches,
frozen weights and executed source. The original case/seed reproduces all 39
arrays and scientific diagnostics from the earlier strict sentinel exactly.

One scheduler bookkeeping list changed its ordering across processes. Its four
unique default-parameter names are identical as a set; every scientific scheduler
value is exact. The audit retains the raw difference and applies the previously
recorded set-order policy based on the installed library's implementation. No
numeric comparison tolerance was relaxed.

The six-unit active-zero campaign, job **3285917**, completed as
`strict_pilot_ae80e85d52b99f4c4b9d`. All **90 saved native arrays**, including 36
first-correction gradient/step arrays, match baseline anchoring exactly. Scientific
correction records and every independently calculated metric also match. Its
36 applied branch corrections have no skips. This passed the gate for the final
quarter-weight campaign, job **3285919**, run `strict_pilot_d50b0002ee26201b1656`.

The final independent audit passed across **30 matrix pairs, 60 branches and
180 camera videos**. There were 144 applied branch corrections and no skips.
Independent metric arithmetic agrees with the existing evaluator to at most
7.11×10⁻¹⁵. These are repeated uses of **six existing case/seed units from three
windows**, not thirty independent examples or verified physical scenes.

| Method, mean across six case/seed units | Background drift | Pair disagreement |
|---|---:|---:|
| M0, no guidance | 0.00848631 | 0.00132547 |
| B_anchor, independent anchoring | 0.00783959 | 0.00155588 |
| M2, pair weight 0 | 0.00783959 | 0.00155588 |
| M2, pair weight 0.25 | 0.00791474 | 0.00201555 |
| M2, pair weight 1 | 0.00833077 | 0.00288901 |

Lower is better on each column. M0 has the lowest mean pair disagreement but
higher drift than anchoring, illustrating why agreement alone is insufficient.
The full pairing weight is worse than anchoring on both metrics in all six units.
The mean penalties are 0.00049118 drift (6.27%) and 0.00133314 disagreement (85.68%).

At weight 0.25, mean penalties over anchoring shrink to **0.00007516 drift
(0.96%) and 0.00045967 disagreement (29.54%)**. Both metrics improve relative to
weight 1 in all six units. Relative to anchoring, each metric is worse in five
of six units; the exceptions are different: drift improves for
`official_1799_start23`, seed 0, and disagreement improves for
`official_899_start8`, seed 0. No unit improves both. Every window's two-seed
average remains worse than anchoring on both metrics. All six quarter-weight
drift scores remain better than M0.

![Paired guidance minus anchoring across all six units; lower is better.](environment/further_study_20261128/figures/strict_pair_weight_study.png)

The figure displays every case/seed and descriptive means, with separate vertical
scales and categorical spacing of tested weights. It does not show confidence
intervals or establish generalization. Exportable [PDF](environment/further_study_20261128/figures/strict_pair_weight_study.pdf),
[SVG](environment/further_study_20261128/figures/strict_pair_weight_study.svg), and
[plotted values](environment/further_study_20261128/figures/strict_pair_weight_study_plotted.csv)
are saved alongside it.

Anchoring and quarter-weight pairing each increase their active local objective
at 4/18 joint correction steps; full-weight pairing does so at 11/18. The active
objectives differ across weights, so these are descriptive counts. They do not
replace final-output metrics. Factual replay image-score differences remain tiny
and mixed: quarter-weight PSNR improves in four units and worsens in two, while
SSIM improves in three and worsens in three, relative to anchoring. These image
scores do not measure calibrated robot action accuracy.

The [final audit](environment/further_study_20261128/strict_weight_quarter_verification.json)
contains every metric and contrast. The [conditional study plan](environment/further_study_20261128/conditional_pair_weight_plan.md)
predates this outcome. The video page shows all six units and both action branches
for M0, anchoring, quarter-weight pairing and full-weight pairing: 48 selected
external-view videos. All 180 matrix camera videos are retained in the results.
Video presentation is not a human quality assessment.

## What to do next

Keep independent anchoring as the working stability baseline. Broad tuning of the
same pairing objective is not the best next use of compute: weakening it reduces
the disadvantage, but the tested paired settings do not beat anchoring on average.
This result does not rule out every other weight, mask, objective or dataset.

The next useful study should validate an independent image-space robot-motion
measurement on clearly visible development frames, record tracking failures and
uncertainty, and then test whether background stabilization suppresses the intended
motion. The existing 30-frame assistant review has ten approximate visible points,
twenty ambiguous frames and no eligible direction score; it is not that validation.
Only after this measurement works should we compare the stability–action tradeoff
or consider a different paired objective. M1/M3 stay disabled until their
calibration/tracker requirements are met. A separate frozen protocol and explicit
Phase 3 activation are still needed before final holdout evaluation.

## Verification and resources

The control-stage **244 CPU tests pass** (79 unit and 165 integration) on frozen source
`d352e859ba5885159bee6afd269c3f4aff6a4d68cdd4d5494c62bd2f3a36341e`.
An initial unit-test launch omitted the package import path; its setup-error logs
are retained. The corrected unit suite passes; the already-passing integration
suite uses the same source hash. See the
[validation record](environment/further_study_20261128/cpu_validation/validation.json).

After integrating the separately reviewed weight-study runner extension, the
complete suite passes **246 tests** (81 unit and 165 integration), with source
`9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59`
unchanged throughout. The historical sampler and model adapter remain unchanged.
See the [matrix-stage validation](environment/further_study_20261128/matrix_cpu_validation/validation.json).

All **seven allocations completed**, using **2,454 allocated GPU-seconds /
40.9 minutes**, approximately **92.025 SU** at the verified 135 SU/hour resource
rate. This is an elapsed-allocation estimate, not posted billing. It includes the
precision diagnostic and 38 new paired rollouts: eight reliability-control pairs
plus the 30-pair matrix, totaling 76 branches and 228 camera videos. Repeated
controls do not add independent inputs to the historical 15-input development set.

Cumulative project allocation time is 13,327 seconds / 3.701944 GPU-hours.
Conservative reservations total 12.5 hours against the authorized local 14-hour
cap. No project GPU job remains active, and no additional allocation is pending.
See the [final accounting](environment/further_study_20261128/job_accounting.json).
Including the two earlier November 28 strict diagnostics, today's allocation
estimate is 113.9625 SU; the 92.025 SU figure is this further-study round only.

The final holdout, model weights, historical sampler, milestone report and earlier
downloads are preserved. Action accuracy and calibrated tracking remain
unavailable; M1/M3 remain disabled. These are development-only experiments.
