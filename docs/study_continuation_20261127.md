# Development continuation — November 27, 2026

The user authorized continuing the study after the November 26 research review.
This continuation addresses the earliest unresolved scientific dependencies in
Phase 2. The final holdout remains unused; no final protocol is frozen by this
document. Historical model outputs, report archives, annotations, and negative
comparisons remain preserved.

## Questions fixed before the new model diagnostic

1. On exactly the same saved pre-correction state, does the decoder's backward
   calculation vary across repeated calls? Does the denoiser's backward
   calculation vary when its incoming gradient is also fixed?
2. Does the paired-agreement correction oppose or dilute the independent
   anchoring correction? Report separate norms, their cosine, and the component
   of the normalized combined correction along the anchoring direction.
3. Does a strict deterministic execution probe change reproducibility, or report
   an unsupported operation? An error identifies a numerical limitation; it is
   not a successful deterministic run or proof of the sole historical cause.

These are diagnostic hypotheses. No method is required to improve. Same-process
repeatability does not establish between-process or cross-hardware repeatability.
Gradient linearity comparisons in bfloat16 can include rounding error, and must
be accompanied by actual differences rather than an assumed exact identity.

## Fixed scope and evidence

- Original development case `official_899_start8`, seed 0, replay versus hold.
- Reuse the original baseline's cached condition/history/noise/poses and fixed
  background mask. Verify the cache and its provenance before model loading.
- Use the existing frozen Ctrl-World checkpoint and numerical path to reach
  the first correction at step 30 of the native 50-step schedule.
- Compare repeated fixed-state derivatives separately through the decoder and
  denoiser; save intermediate tensors/hashes and stage-level summaries.
- Test anchoring-only, pairing-only, combined, and zero-pair controls. Use the
  existing bounded correction rule for any update-direction diagnostics.
- Optional numerical probes follow the essential measurements, subject to a
  soft runtime limit. Save progress incrementally, including failures.
- Verify model weights remain frozen. Model-runtime evidence stays separate
  from synthetic CPU checks. This diagnostic does not establish final-video
  improvement or calibrated action accuracy.

The original project account currently has 49.63 service units. The live
`maxconfig` estimate for one A100, four CPUs, and 24 GiB host memory is 135 SU/hour.
A twenty-minute allocation reserves 45 SU, within that balance. Existing
conservative GPU reservations total 7.5 hours; adding one third of an hour stays
within the existing eight-hour cap. Recheck both before submission. No account
switch or budget increase is authorized by this document.

## Independent motion measurement

Prepare thirty prespecified frames from the original three development inputs,
seed 0: initial and factual observations plus generated endpoints across all
three methods and both branches. Retain occluded, ambiguous, and weak-motion
cases. Tasks remain unreviewed until a person supplies labels.

Observed and generated future frames in this package are evaluation material;
they must not become guidance targets, mask-selection inputs, or final-test
tuning data. Initial landmarks alone do not validate a multi-frame tracker.
Factual replay can support image-space trajectory checks after annotation;
hold branches support a displacement diagnostic, not factual counterfactual
video accuracy. Camera calibration and physical timestamps remain unverified.

## Subsequent decision

Use the new evidence to choose the next development experiment. If numerical
variability persists, localize it before interpreting small weight/schedule
effects. If pairing conflicts with anchoring, a relative pair-weight study and
partner-sensitivity control are more informative than uniformly scaling both
terms. Action-aware M1/M3 remain disabled until independent motion measurements
and targets are validated. Any final study requires a separately completed and
frozen protocol, identified held-out cases, and an explicit resource budget.

## Follow-up fixed after the first diagnostic

Job 3285107 completed with unchanged weights/source and exact repeated forwards,
but variable backwards. Its optional strict probes both failed before producing
repeated tensors because the process lacked `CUBLAS_WORKSPACE_CONFIG` at startup.
This error motivates a separate strict-startup diagnostic; it does not establish
that cuBLAS alone caused the original variation.

The follow-up sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization,
enables deterministic algorithms and deterministic cuDNN, and reuses the first
run's exact saved pre-step-30 latents. It restores the Euler begin/step index and
sigma without advancing the solver. Newly computed strict forwards are compared
with the original snapshot, since changing numerical algorithms can change values
even when the input state is identical. Three decoder and three fixed-incoming-
gradient denoiser repetitions per branch test same-process repeatability only.

The new configuration pins both the source run and tensor file hashes. It has a
ten-minute walltime, 500-second soft budget, and twenty-second cleanup reserve.
The first allocation used 544 seconds, approximately 20.40 SU at the verified rate.
Subtracting that even though the account balance has not yet updated leaves at
least 29.23 SU from the original 49.63 observation; the follow-up reserves at most
22.50 SU. Total historical-plus-new GPU reservations will be exactly eight hours.
No further GPU job fits that reservation policy without an explicitly revised
budget. Actual allocated time is reported separately from reservation totals.

The documented numerical prerequisites are consistent with the
[PyTorch 2.7 reproducibility guidance](https://docs.pytorch.org/docs/2.7/notes/randomness.html).
The original campaign algorithms and results remain unchanged.

## Recorded outcome

The default diagnostic completed and established same-state backward variation
plus a local anchor/pair conflict in the hold branch. The strict attempt did not
finish loading: its scheduled pre-walltime signal interrupted a U-Net weight
copy, before any strict forward or gradient measurement. The saved failure is not
evidence for or against deterministic repeatability. Allocations used 544 and
534 seconds; conservative reservations reached eight hours. No retry was made.
See [findings, audits, and the next development comparison](continuation_findings_20261127.md).
