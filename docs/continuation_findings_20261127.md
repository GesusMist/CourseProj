# Development findings — November 27, 2026

## What the project is trying to do

Ctrl-World predicts a short robot video from an observation and an action
sequence. We keep that model frozen and steer its intermediate calculation.
The aim is to let the robot respond to different actions while keeping unrelated
parts of the scene stable.

Our existing comparison has three methods: unguided denoising with the common
sequence-safe decoder (M0), a correction
that anchors a small background region to the initial image (B_anchor), and that
same correction plus agreement between the replay and hold videos (M2). Across
the original development cases, anchoring alone reduced masked background drift
more than the paired method. The expanded development study retained that primary
negative contrast. It did not establish accurate robot motion.

This continuation investigates why the paired method underperformed, before
spending more compute on another video sweep. It uses one original development
case, `official_899_start8`, seed 0, at correction step 30 of 50. One new diagnostic
completed; a stricter follow-up failed during model loading. Neither generates
new completed rollouts or changes any historical result.

## Default numerical execution

Job 3285107 completed in 544 allocated seconds. Repeating the forward calculation
produced exactly the same tensors. Repeating the backward calculation, which
chooses the correction direction, produced different gradients:

| Fixed-input calculation | Replay: largest relative L2 difference | Hold: largest relative L2 difference |
|---|---:|---:|
| Decoder backward | 0.0219% | 0.0525% |
| Full latent gradient after denoiser backward, identical incoming gradient | 4.927% | 9.574% |

Each maximum compares two additional calls with the first of three calls. These
are technical repetitions within one process, not independent examples or a
statistical variance estimate. The denoiser experiment fixes its incoming
gradient, so its variation cannot be explained solely by variation upstream in
the decoder.

The direct and model-dependent contributions to the latent gradient substantially
cancel: the norm of their sum is about 15–25% of the sum of their norms. This helps
explain sensitivity to small absolute backward differences in the summed latent
gradient. This derivative cancellation is distinct from conflict between the two
objectives below. Normalization and bounding mean that gradient discrepancies are
not the same fractional change in the final correction. The cancellation does
not identify the responsible GPU operation. An optional deterministic probe could not execute because the process
had not set the required cuBLAS workspace before startup.

## Do the two objectives cooperate?

At this same state, the anchoring and pairing gradient directions have cosine
similarity +0.7535 for replay and −0.6983 for hold. Positive means broadly aligned;
negative means opposing. The objective gradients align for replay and oppose for
hold at this state; alignment alone does not establish benefit.

For the hold branch, the pairing-only hypothetical update points toward increasing
the anchoring loss. The combined update still points toward decreasing it, but
less strongly than anchoring alone. The following values use the actual rounded,
bounded BF16 hypothetical correction and a first-order projection:

| Branch | Anchor-only projected anchor-loss change | Combined projected anchor-loss change |
|---|---:|---:|
| Replay | −0.00021486 | −0.00008297 |
| Hold | −0.00018852 | −0.00012266 |

These are local linear predictions, not measured losses after an applied update
and not final video scores. The realized correction sizes also differ because
the bounded BF16 update sometimes halves its step. Direction, normalization,
rounding, and backoff must be inspected together. A conflict at one step is a
mechanism worth testing, not a complete causal explanation of the old campaigns.
These projections use separately computed, variable gradients, so they are not a
controlled estimate of the pairing effect. Replay update RMS is 0.004610 for
anchor and 0.002246 for combined; hold update RMS is 0.002247 and 0.004608,
respectively.

## Strict numerical follow-up

A separately versioned ten-minute diagnostic restores the exact saved step-30
latents, sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization, and
enables deterministic algorithms and deterministic cuDNN. It compares newly
computed forwards with the original snapshot and repeats the same derivative
checks. Because several numerical settings change together, this checks whether
the strict setup is repeatable; it does not isolate a single historical cause.

Job 3285110 failed during loading, before any completed model stage. Its scheduled
`TERM` cleanup signal arrived 90 seconds before the ten-minute walltime and
interrupted a U-Net weight copy. PyTorch wrapped that interruption as a
`load_state_dict` error; the displayed parameter/checkpoint shapes match.
The process saved its traceback and unchanged-source record. It used 534
allocated seconds, including startup and cleanup.

The requested strict backend flags were recorded, but no fixed-state restoration,
forward comparison, gradient repetition, or post-load frozen-state check ran.
Consequently strict repeatability remains **unknown**. This is an interrupted
loading attempt, not evidence of an unsupported deterministic operation, a bad
checkpoint shape, or a reproducibility improvement. The failed attempt and its
cost remain part of the evidence. A retry needs more startup allowance and a
revised compute budget; there was no automatic retry.

## Robot-motion measurement

The user delegated the preliminary review. A separate assistant annotation file
records ten approximate visible gripper locations and twenty ambiguous frames
out of thirty. None is labeled as a human judgment. All thirty human-review
tasks in this new motion package remain unreviewed; the twelve historical human
input reviews remain completed.

With conservative localization uncertainty, none of the nine replay comparisons
has sufficiently resolved motion to support the planned direction score. Three
hold comparisons have visible endpoints, but their displacement is unresolved.
This does not show that the robot is frozen. It shows that this particular
measurement is too uncertain to rank the methods. The earlier generated-frame
inspection and these annotations also share an assistant reviewer and prior
exposure to results, so they are not an independent blinded confirmation.

An initial-frame-only check suggests camera 0 of case 899 may show the gripper
more clearly. A future motion pilot must be separately versioned and retain
ambiguous examples; the current package must not be retroactively relabeled or
have its uncertainty reduced to obtain a result. Independent manual landmarks
could support factual image-space endpoint checks without camera calibration or
a tracker. Synthetic-command/action-guidance claims still require verified
targets, geometry or a validated local mapping, and a validated measurement
provider.

## Evidence and limits

- [Prespecified diagnostic and follow-up plan](study_continuation_20261127.md).
- [First diagnostic audit](environment/continuation_20261127/default_diagnostic/independent_verification.json):
  822 artifact/arithmetic assertions, separate from software tests.
- [Strict failure audit](environment/continuation_20261127/strict_diagnostic/independent_verification.json):
  59 provenance assertions and zero completed numerical measurements.
- [Motion review and uncertainty summary](../annotations/motion_review_20261127/assistant_motion_summary.json).
- [Research update with recent primary sources](research_update_20261127.md).
- [Fresh CPU validation](environment/continuation_20261127/strict_validation/validation.json):
  218 tests passed (61 unit, 157 integration), with source unchanged during tests.

The continuation allocated 1,078 GPU-seconds across both attempts, approximately
40.425 service units at the checked resource rate. Including the preserved
historical jobs, actual allocated GPU use is 10,288 seconds / 2.857778 hours.
Conservative requested reservations are eight hours; they are intentionally
separate from actual use. No project GPU job remains active.

Phase 2 remains active. The completed diagnostic verifies unchanged frozen model
state. Historical experiments, archived report, and held-out data remain
unchanged. No new action-guidance method or final-video improvement is claimed.

## Next development experiment

Before another outcome comparison, require a repeatable fixed-state calculation
and then a repeated full rollout under the same numerical configuration. If
strict execution still varies, localize the remaining backward variation before
interpreting small differences between pair weights. Preserve the original
configuration as a separate historical condition.

Once that prerequisite is met, a small development matrix can compare M0,
B_anchor, and M2 with anchor weight 1 and pair weights 0, 0.25, and 1 on the
original three inputs and two seeds. The zero-pair M2 control must recover
B_anchor within a separately measured numerical tolerance. Reuse cached inputs,
noise, masks, action branches, correction timing, requested step size, and trust
bound. Record realized update magnitudes and backoffs, since holding the request
fixed does not guarantee identical rounded correction sizes. Check actual losses
after correction as well as final background drift, pair disagreement, factual
replay image scores, and visible failures. Repeated calls are not new cases.

This proposed matrix is exploratory, has not been run, and is not the final
holdout protocol. It needs a fresh runtime estimate and an explicit revision to
the compute budget: the two diagnostic reservations bring the existing
conservative total to eight GPU-hours. Actual allocated time is tracked
separately. A partner-sensitivity control is a subsequent question if pairing
shows useful gains; it should not be added merely to enlarge this first matrix.

In parallel, validate image-space motion measurement in a separately versioned
camera-view pilot, preserving the current ambiguous rows and their labels.
Assistant uncertainty radii and detectability rules are operational judgments,
not calibrated confidence intervals. M1/M3 remain disabled until their action
targets and measurement chain are justified.
