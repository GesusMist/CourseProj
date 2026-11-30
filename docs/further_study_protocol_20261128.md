# Further development study — November 28, 2026

Prespecified before the new model measurements. The user authorized further
study and approximately 9,000 service units. Phase 2 remains active. Historical
outputs, the milestone report, both earlier downloadable ZIPs and the final
holdout are preserved.

## Controlled derivative and local response experiment

Use only `official_899_start8`, seed 0, external view 1, and the original saved
BF16 latent immediately before correction at diffusion step 30. Pin the input
archive, fixed-state archive and completed strict reference record by SHA256.
Use unchanged frozen model weights and strict deterministic execution, including
the cuBLAS workspace set before CUDA initialization.

The completed strict reference supplies three FP32 clean-space gradients:
combined objective `gC`, anchor `gA`, and pair agreement `gP`. Form `gS` by native
FP32 addition of `gA + gP`. For each action branch, evaluate the same denoiser
VJP in fixed order C, S, A, P, S again, without advancing the scheduler.
Fresh decoder controls must reproduce the reference before interpretation.
Also test repeated decoder VJPs of explicitly summed pixel cotangents.

For each saved direct, model and total component F, compute in FP64 bookkeeping:

- Total residual: `T = F(gC) - (F(gA) + F(gP))`.
- Upstream difference: `U = F(gC) - F(gS)`.
- Denoiser nonadditivity: `N = F(gS) - (F(gA) + F(gP))`.
- Check exact reconstruction to rounding tolerance: `T = U + N`.

Report raw norms, the common denominator `||F(gA)+F(gP)||`, cosines and
cancellation. These are differences between computed derivatives; none is a
measurement of error against a true higher-precision gradient. Norms do not
define additive explained fractions.

After these controls, probe actual local response at the unchanged timestep.
Apply the existing bounded correction, step size and trust ratio both 0.001,
to a clone of one branch's original latent, for anchor and combined gradients.
Keep the other branch's original decoded prediction fixed. Recompute the model,
clean prediction and unclamped decoded video, and save actual anchor, pair and
total loss changes. Retain both combined-gradient and summed-component
first-order predictions using the realized quantized update. Four probes total;
no scheduler step and no completed rollout. Report increases as well as decreases.

An independent audit will recompute tensor fingerprints, decomposition,
update bounds and pixel losses from saved native artifacts. Repetition failure,
source/weight changes or mismatched reference tensors block interpretation.

## Complete-rollout controls

After auditing the controlled experiment, keep the existing numerical formulation
fixed and generate one complete 50-step paired rollout per method M0, B_anchor,
M2, in that order, on the same original case and seed. Load the exact original
cached conditioning, history, actions, mask and noise. Corrections remain at
steps 30, 40 and 45, weights 1:1, step/trust 0.001. Repeat in a fresh process.

Compare saved numerical arrays and scientific correction records exactly across
processes, excluding timing and file-container encoding. Validate all artifacts,
frozen weights, source pins, scheduler counts and correction bounds. Then run
active anchoring with M2's pair weight zero and require recovery of B_anchor.
These are technical controls, not additional scenes or independent samples.

Only after these gates may a separate exploratory relative-pair-weight study
proceed. Any such matrix will be specified before submission and reported apart
from the historical campaigns. Reliable local arithmetic and repeatable videos
do not establish action accuracy or useful robot behavior.

## Resources and stopping rules

Each allocation requests one A100, four CPUs, 24 GiB RAM and at most 30 minutes,
with a 1,500-second soft deadline and a cleanup reserve. Live account checks and
durable submission journals remain mandatory. Increase the local reservation
cap from 10 to 14 hours under the user's existing authorization. Prior nine
reserved hours stay counted; at most five more reserved hours cost at most
675 SU at the currently verified rate of 135 SU/hour. Actual use is recorded
separately. Do not automatically retry ambiguous scheduler submissions.

No action-guidance target, calibrated tracker or human annotation is invented.
M1/M3 remain disabled; the final holdout remains unused.
