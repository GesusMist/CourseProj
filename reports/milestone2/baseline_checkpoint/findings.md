# Findings at the report evidence boundary

Status: completed locality-only development pilot. Main run
`pilot_a7a01624017344a5e44d` (Slurm 3229204) has 18 attempted, completed, and valid
pairs, zero failures/exclusions, 36 multiview branch samples, and 108 validated
display videos. The independently inspected gate, result summary, and report asset
copies are in `evidence/pilot_bundle_manifest.json`. This is a negative comparative
result, not evidence that paired guidance improved generated videos.

## Preserved historical evidence

- Native run `2bd76594ca8e5b086ea8`, Slurm 3227445: episode 899/start8, seed 20261031,
  two repeats, A100 40 GB, bfloat16, 50 steps. Final latent and uint8 arrays match
  exactly; frozen state hash unchanged. Allocation 534 s = 0.1483 GPU-hours.
- Identical unguided latents decoded with legacy and sequence-safe policies differ
  by future-slot RGB01 MAE 0.00889/0.00842/0.00636 for ext1/ext2/wrist. This measures
  decoder sensitivity, not predictive accuracy or a guidance benefit.
- Paired run `ea79c011d7c106f54e63`, Slurm 3227455: six unguided controls on the same
  case, cached conditions, neutral text. Native/adapter and branch-swap comparisons
  match exactly in latents and common-decoder pixels; frozen state unchanged.
  Shared/independent hold-noise whole-image differences on ext1 are 0.01541/0.02979,
  with one draw per condition, not a calibrated action/stability conclusion.
- Paired allocation 698 s; combined historical use 1,232 s = 0.3422 GPU-hours. These costs
  are separate from the new pilot and are not guidance overhead measurements.
- Four episode JSONs/twelve video containers verify 320×192, 5 FPS processed data,
  every-third-observation states, and one current plus four future output slots.
  Nominal future interval 0.2 s is not an acquisition-clock calibration.

## Completed input review and fixed cohort

All 12 human input reviews validate after disclosed corrections in a separate copy.
Original SHA256:
`a14b11cb8e3986351c3cc2877fb69bc1442f20f0cfc740027fefa3105d1d8429`.
The 25 old/new corrections are in
`annotations/validated_review/normalization_audit.json`; raw source bytes are intact.
All imported source records already have `human_reviewed` status. Static-camera
judgments and measured landmark coordinates were not changed.

The frozen cohort selects 899/view1, 1799/view0, 18599/view0. Small assistant-audited
subsets of the human background proposals, eroded 2 pixels, cover 1,258/814/1,364 pixels
(2.0475%/1.3249%/2.2201%). Masks derive only from allowed recorded observations and
requested/effective replay-hold conditions, never outputs or hidden future images.
These restrictions are not additional human labels. Calibration-free swept-region
and shadow exclusion remains an observational assumption; scores on tiny patches
do not establish whole-scene background stability.

Three human-assigned scene/setup labels are retained. Visibly different work
surfaces support local grouping, but physical-site/statistical independence is not
verified. Case 199 is excluded from this initial pilot because native orientation
crosses the minus-pi/plus-pi representation boundary during substantial descent.
The selected replay/hold maximum normalized differences are 0.16028/0.21187/0.02121;
18599 has limited action separation. All selected gripper states remain constant.

Initial landmarks have no calibrated action targets or independently validated
tracker. Action loss/error remains disabled/unavailable. Input review is not human
quality review of generated outputs.

## Completed comparative design and outcomes

The matrix completed 3 cases × 2 seeds × 3 methods = 18 pairs/36 multiview branch samples. M0 is native
unguided denoising under the common sequence-safe decoder. B_anchor uses anchor
weight 1, pair 0; paired locality M2 uses 1,1. Guidance uses exact staged chain-rule VJPs
at zero-based steps 30, 40, 45, with RMS-normalized 0.001 requested/trust-capped updates.
All methods share cached inputs and initial noise within a case/seed. Only future
slots 1–4 contribute. Model-dtype quantization/backoff and solver traces are logged.

Final fixed-mask drift and pair gap are optimization-related outcomes. Factual
replay PSNR/SSIM compare original recorded future frames and are independent of the
optimization objective, not independent human ratings or action correctness.
Hold has no factual counterfactual video. LPIPS is unavailable. Outside-mask change from the initial image
is descriptive and cannot establish correct motion. D_freeze exposes the
fact that a static sequence can have zero drift while ignoring an action.

Real smoke run `pilot_51a013d45ce306eb7205` (Slurm 3229193, A100 40 GB) passed the
gate in `docs/environment/guidance_gate.json`: zero-strength M2 arrays equal M0
exactly, both guided methods have finite nonzero stored step-30 input gradients,
three applied updates per branch, and fifty solver advances. Native equality and
frozen-state equality are runtime checks; update bounds are rechecked from scalar
traces, since per-step corrected states were not retained. The anchor loss rose
slightly at step 30 despite a valid bounded gradient update, then decreased at
steps 40 and 45. Local monotonicity is not assumed. The independent smoke analysis
does not establish an M2 advantage. Its diagnostic random stream is separate from
the prespecified case/seed streams used by the matrix; no settings were tuned to
the smoke outcome.

The final CPU suite passed 124 distinct tests (50 unit, 74 integration), with zero
failures, errors, or skips, as recorded in
`docs/environment/milestone2_cpu_validation.json`. These are software checks, not
additional model experiments. Pair timing includes branch preparation, sampling,
final decoding, and CPU copies; it excludes model loading and artifact export.
Allocation accounting must include those costs separately.

The main equal-weight setup means are:

| Method | Valid/attempted | Mask drift | Pair gap | Factual PSNR dB | SSIM | Pair seconds | Max allocated GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 6/6 | 0.00848631 | 0.00132547 | 24.44485 | 0.84942060 | 16.9654 | 5.09 |
| Independent anchor | 6/6 | 0.00784312 | 0.00137973 | 24.44422 | 0.84940151 | 21.6109 | 11.14 |
| Paired locality M2 | 6/6 | 0.00821346 | 0.00235982 | 24.44337 | 0.84939063 | 19.9233 | 11.14 |

M2 minus anchor is +0.00037034 drift and +0.00098010 pair gap; both worsen in all
six matched case/seed units. Outside-mask initial-image change remains near 0.03248.
The central contrast does not support pairing at this setting. Factual PSNR/SSIM
changes are small and do not establish a quality benefit. The descriptive bootstrap
over three setup labels is retained in the JSON but is not a significance claim,
because physical/statistical independence is unverified.

All 72 branch corrections were nonzero and within scalar-trace bounds. Same-step
total loss rose at 2/18 anchor and 10/18 M2 correction steps, falling at 16/18 and 8/18.
Exact gradients and bounded updates do not guarantee a finite mixed-precision step
decreases loss. Step strength, numerical precision, and subsequent denoising are
possible explanations to investigate, not proven causes of the negative result.
This tests one prespecified schedule, not an exhaustive strength/precision search.
The source includes a later-study path without running extra unplanned GPU sweeps.

Final accounting: matrix 1,018 s = 0.28277778 GPU-hours; smoke 502 s = 0.13944444;
historical native/paired 1,232 s = 0.34222222; total 2,752 s = 0.76444444 GPU-hours.
All 9 project job records are final, including CPU setup failures/cancellation;
four GPU jobs completed. Allocation cost includes cold loading and exports, unlike
the pair timer. Fixed method order and first-use overhead prevent a speedup claim
for M2 relative to anchor. The smoke's 3 scientific pairs plus zero-strength control
are separate from the 18-pair main comparison, never extra independent replications.

The locked blinded assistant review covers nine seed-0 pair sheets (18 branches),
each at its selected external view. Broad layout persists and fine details are
softened. No obvious abrupt appearance jumps were noted among the five sampled
stills, which is not a continuous-video flicker assessment. The 899 view does not
support missing/duplicated-gripper judgments; motion, fine deformation, and action
correctness remain null throughout. Reviews were locked before the method key was
joined, and they do not establish a human preference or method-quality advantage.
The source review is copied as `evidence/pilot_assistant_visual_review.json`.

The final four-page PDF builds with all citations/references resolved, no overflow,
and readable figures/table; all four rendered pages were inspected by the assistant.
The PDF text confirms the final 124-test count and actual matrix outcomes. Human
generated-output quality review remains unavailable. The final holdout remains
unused. Author content/policy review is still required.
