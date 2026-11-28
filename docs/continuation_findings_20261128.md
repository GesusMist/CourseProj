# Reproducibility findings — November 28, 2026

## Project download and authorization

The requested [project ZIP](../artifacts/CS689Zhengzhong_20261128.zip) was completed
and verified before today's study changes. Its 5,484 entries include source,
reports, annotations, all thirteen prior result folders, 135 comparison pairs,
810 comparison videos, and original execution-source snapshots. It is 3.414 GB;
model weights and the installed environment remain external. This checkpoint
will not be silently replaced with later results. Its integrity JSON records
every file's hash.

The user authorized further study with approximately 9,000 SU. Live verification
identified 9,303.45 SU on the matching allocation. The initial conservative
reservation cap increased from eight to ten GPU-hours; earlier reservations
remain counted. Each new diagnostic reserved thirty minutes, at most 67.5 SU at
the checked resource rate. Actual allocated time is reported separately below.

## Repeatability result

The November 27 default diagnostic reproduced identical predictions but variable
backward gradients. Its strict follow-up was interrupted during loading and
provided no numerical measurements. Today's versioned retry kept the same case,
seed, camera, saved pre-step-30 state, and strict numerical settings, with more
startup time and explicit timing records.

Job **3285902** completed in 441 allocated seconds (428.54 seconds inside the
diagnostic). Model loading took 352.51 seconds and the initial frozen-state hash
took 6.08 seconds. Weights and executed source remained unchanged. Native
starting latents, model outputs, clean estimates, and decoded views match the
original default snapshot byte for byte.

All three decoder and three denoiser derivative calls per branch have identical
native tensor hashes. Denoiser comparisons hold the incoming gradient fixed.
Anchor-only and zero-pair clean/latent gradients also agree exactly.

| Calculation | Default replay: maximum discrepancy | Default hold: maximum discrepancy | Strict retry: both branches |
|---|---:|---:|---:|
| Decoder gradient | 0.0219% | 0.0525% | 0% |
| Full latent gradient after denoiser backward | 4.927% | 9.574% | 0% |

Discrepancy is relative L2 difference from the first of three calls. Repetitions
are technical checks, not additional cases. The default diagnostic ran on
`fc026` and the strict retry on `fc024`; multiple backend settings changed
together. These observations do not isolate a particular operation or prove
that one setting alone caused the repeatability improvement.

The [first independent audit](environment/continuation_20261128/strict_retry/independent_verification.json)
passes 988 assertions over 27 tensor files and 82 tensors. Separately,
[224 software tests](environment/continuation_20261128/cpu_validation/validation.json)
passed with source unchanged during validation.

## Fresh-process replication

After the first strict result passed its audit, a
[recorded gate](environment/continuation_20261128/process_replication_gate.json)
authorized a fresh process with identical scientific settings and executable
source. Only four descriptive provenance fields changed in its configuration.
The parent audit verified the first completed record and hash before submission;
those extra metadata fields are not enforced by the diagnostic runner itself.

Job **3285904** completed on `fc024` in 144 allocated seconds (138.18 seconds inside
the diagnostic). All **82 native tensors across 27 files** match the first strict
process byte for byte. Losses and hypothetical correction records also match
exactly. The [second independent audit](environment/continuation_20261128/strict_process_repeat/independent_verification.json)
passes 1,491 assertions. These two fresh processes establish repeatability for
this one frozen development state on the same A100 node/environment. They do not
establish repeated full-rollout agreement or general reproducibility across
software, hardware, cases, seeds, or denoising steps.

## Objective conflict and precision

Anchor/pair gradient cosine remains **+0.7663 for replay** and **−0.5795 for hold**
at the measured state. Pairing-only points toward increasing anchoring loss on
hold. The combined correction points toward decreasing it, but less strongly
than anchoring alone:

| Hold update | Realized update RMS | Projected anchoring-loss change |
|---|---:|---:|
| Anchor only | 0.0045928 | −0.00034263 |
| Anchor plus pair | 0.0046033 | −0.00008900 |
| Pair only | 0.0046166 | +0.00020622 |

These are first-order projections of hypothetical bounded, rounded corrections,
not measured losses after applied updates or final video scores. Replay also has
weaker projected anchor descent for the combined correction, but its realized
step is smaller after backoff; update size is part of that comparison.

Repeatability does not establish accuracy. The combined gradient differs from
the sum of separately computed anchor and pair gradients by **7.85% for replay**
and **21.83% for hold** at latent level. Corresponding clean-latent residuals are
0.776% and 1.030%. The denominator is the norm of the separately summed gradient.
These reproducible discrepancies are consistent with finite-precision arithmetic
and cancellation, but are not error estimates against a known true gradient.

A CPU-only analysis reconstructs higher-precision additions of the same saved
BF16 direct/model components. Residuals remain **7.866% and 21.809%**, compared
with saved values of 7.854% and 21.833%. Changing only the final addition does not
resolve the discrepancy or recover precision lost earlier. Native FP32 output
cotangents add correctly; disagreement is already present after decoder backward.
Two independent calculations agree on their overlapping results. See the
[precision analysis](environment/continuation_20261128/precision/saved_precision.json)
and [independent decomposition](environment/continuation_20261128/precision/residual_decomposition.json).

## Cost and next step

The two allocations used **585 GPU-seconds / 9.75 minutes**, an estimated
**21.9375 SU** at the checked rate. Cumulative actual GPU use, including historical
failed attempts, is **10,873 seconds / 3.020278 hours**. Cumulative requested
reservations are nine hours against the revised ten-hour cap. These are different
accounting measures. No project GPU job remains active. See
[final accounting](environment/continuation_20261128/job_accounting.json).

Next examine derivative precision, then verify repeated full rollouts before
interpreting small pair-weight gains. Separate output-cotangent arithmetic,
decoder-backward rounding, differences in incoming clean gradients to the
denoiser, and final direct/model accumulation. A targeted next experiment compares
denoiser VJPs driven by the combined clean gradient, the explicitly summed
separate clean gradients, and each separate gradient. It has not been run;
adding saved gradients cannot replace those controlled evaluations.

The existing three-case/two-seed pair-weight matrix remains exploratory and
unrun. Phase 2 continues; the final holdout and historical report remain
unchanged. These fixed-state diagnostics applied no sampler updates and produced
no new evaluated rollouts. The assistant motion review still cannot reliably
rank action accuracy.
