# Findings at the expanded evidence boundary

The original paired-locality result remains negative. Independent anchoring lowers
mean optimized-mask drift versus unguided M0 in each source cohort, while adding
pairing reduces that benefit. Additional cases demonstrate mixed pair-gap tradeoffs,
not a win on both locality metrics. These scores measure small selected regions;
they do not establish image quality, correct action response, or physical causality.

Seven validated campaigns contain 135 paired runs and 810 camera videos across
15 distinct development inputs, represented by 49 campaign/case/seed units.
Repeated strengths, seeds, and windows are kept separate, with no pooled estimate
across campaigns. Independent arithmetic checks cover all 135 saved pairs: RGB L1 discrepancies are
zero; eligible factual MSE/PSNR/SSIM are checked for 120 pairs, while 15 initial-only
pairs remain unavailable. Maximum SSIM discrepancy is 3.78e−15. This does not
validate timing, VRAM, bootstrap assumptions, or action correctness.

The final test suite passes 192 checks (50 unit, 142 integration),
with zero failures/errors/skips and stable checked source hashes. Its authoritative
record is `docs/environment/expanded_final_cpu_validation.json`; the earlier 182
and original 124 counts are historical checkpoints.

## Preserved baseline and historical controls

The original 18-pair comparison is `pilot_a7a01624017344a5e44d` (Slurm 3229204),
with three cases × two seeds × M0/anchor/M2, all valid. A separate real-model smoke
`pilot_51a013d45ce306eb7205` (3229193) checked zero-strength equality, finite
nonzero gradients, bounded updates, frozen state, and solver counts. Its diagnostic
random stream is separate, and baseline settings were retained after its negative
outcome. The smoke is not extra independent main-matrix replication.

The original report and evidence are unchanged in `baseline_checkpoint/`; the full
checkpoint archive is `artifacts/milestone2_baseline_20261101.tar.gz`, SHA256
`e55c06f686c1a24a346de5fa29fe85dc9245de4f2bb1434f1b05e11b5e38e86d`.
Historical native run `2bd76594ca8e5b086ea8` (3227445) exactly reproduces latents and
uint8 outputs across two repeats. Historical paired run `ea79c011d7c106f54e63`
(3227455) matches native/adapter and branch-swap outputs with common decoding.
Legacy flattened decoding changes the same latent's future RGB by mean absolute
0.00636–0.00889 across views; this is decoder sensitivity, not a quality gain.
Their original trace, environment, and asset records remain in `evidence/`.

## Inputs, masks, and source strata

All 12 human input-review records validate after 25 disclosed corrections in a
separate derived copy. Raw review SHA256 remains
`a14b11cb8e3986351c3cc2877fb69bc1442f20f0cfc740027fefa3105d1d8429`.
The audit retains old/new values; all original statuses already say human_reviewed.
Camera judgments, landmark coordinates, and raw bytes were not changed. One
polygon corner was corrected only after the user's explicit clarification.

The baseline selects 899/start8 (view 1), 1799/start23 (view 0), and 18599/start14 (view 0).
Assistant-restricted subsets of human background proposals, eroded two pixels,
cover 1,258/814/1,364 pixels (2.0475%/1.3249%/2.2201%). These restrictions are not
additional human labels. The cohort SHA256 is
`138f4405bf84ef4433ab5d5d1ebc18e8a119766cb193b333aca6a01edd325404`.
Allowed inputs and requested/effective action conditions informed selection;
generated outputs and hidden future images did not. Swept-region and shadow
exclusion remains an observational assumption. Episode 18599 has limited
replay/hold action separation. Initial landmarks do not establish a calibrated
tracker, and action loss/error stays disabled.

Seven added recorded windows are 199/start6; 899/start18 and start113;
1799/start6 and start14; 18599/start1 and start10. Their exact-window inputs and
masks are assistant-reviewed, with parent human records retained only as context.
The earlier valid 199/start6 does not reverse the exclusion of start8's native
Euler-angle wrap during descent. Added masks cover 1.3–2.3% of one external view.
These windows share four episode/setup labels with the baseline; multiple windows
within one episode are not independent scenes.

Five provided new-setup layouts, episodes 0001/0007/0008/0010/0012 at frame 0, share
one provisional apparent setup label. Their masks cover 4.46% and are entirely
assistant-derived. Branches request positive/negative native-x translations of
0.03 m with fixed orientation/gripper. They are not recorded replay/hold and have
no validated future/action alignment: factual rows and MSE/PSNR/SSIM remain null.
Their 4 FPS source containers do not establish physical timing or capture
provenance. Original processed trajectory containers are 5 FPS with nominal
0.2-second slot spacing; acquisition timing is not independently calibrated.
All five declared setup labels have unverified physical/statistical independence.
No reserved final evaluation case is used.

## Comparative results

`case_atlas/campaigns.json` is the canonical registry. The campaign table in
`evidence/campaign_comparison.json` uses equal means over declared setup labels,
after averaging units within labels. Positive M2-minus-anchor locality differences
are worse. All metrics use the selected external view, even when the atlas displays
another camera. Repeated settings are never pooled into an enlarged sample size.

| Campaign | Pairs | Inputs | M2−anchor mask drift | M2−anchor pair gap |
|---|---:|---:|---:|---:|
| Original step 0.001 | 18 | 3 | +0.00037034 | +0.00098010 |
| Requested step 0.0005 | 12 | same 3 | +0.00032084 | +0.00074916 |
| Requested step 0.00025 | 12 | same 3 | +0.00013899 | +0.00001140 |
| Added recorded windows | 42 | 7 | +0.00031205 | +0.00024945 |
| Provided initial layouts | 15 | 5 | +0.00029883 | +0.00002929 |
| Same-setting repeat | 18 | same 3 | +0.00038881 | +0.00063408 |
| Schedule steps 30/40 | 18 | same 3 | +0.00003690 | −0.00002187 |

The original M0/anchor/M2 drift means are 0.00848631/0.00784312/0.00821346;
pair gaps are 0.00132547/0.00137973/0.00235982. Both M2 contrasts worsen in all
six matched units. All methods round to 24.44 dB factual PSNR and 0.8494 SSIM;
outside-mask change from the initial image stays near 0.03248. The small factual
score differences do not establish a quality benefit. Descriptive three-label
bootstrap intervals are retained in source JSON, without a significance claim.

At both smaller requested strengths, M2 drift worsens in all six units and all
three case means. Half-strength gap worsens in all six units; quarter-strength
gap worsens in four units but only one of three case means. These observations
are not isolated causal effects of step strength, because first-gradient
variability is documented. The preserved baseline M0 reference was not rerun at
each strength. Outside-mask differences are around 1e−5 and are plotted from zero;
their visual spread is not evidence of a large behavioral change.

For added recorded windows, M2 drift worsens in all 14 units/all 7 case means.
Pair gap improves in 7/14 units and 2/7 case means, while worsening in 3/4 label means.
1799/start14 has a smaller drift penalty with reduced disagreement;
899/start18 has a larger gap reduction with a larger drift penalty. These are
illustrative tradeoffs, not wins on both scores. For initial layouts, drift
worsens in 5/5 cases and pair gap improves in 2/5. With one shared setup label,
there is no scene-level uncertainty interval for this stratum.

Independent anchoring lowers mean drift versus M0 in all three source cohorts:
baseline 0.008486→0.007843; added recorded 0.007875→0.007121; initial layouts
0.003566→0.003087. M2 also lowers drift versus M0, but by less. This is an
optimized-region result; the unsupported incremental claim is the benefit from
adding the pair term, not the existence of any anchoring effect.

## Guidance and numerical repeatability

M0, anchor weights (1,0), and M2 weights (1,1) share realized conditions/noise within
each case/seed. Exact staged current-step chain-rule VJPs include the denoiser;
both branch derivatives use their old states. The baseline requests RMS-normalized
0.001 corrections at zero-based steps 30/40/45 of 50, with a 0.001 realized cap,
bfloat16 backoff, same-timestep recomputation, and exactly one Euler advance.
Only future slots 1–4 enter the loss. Smaller-strength runs retain the 0.001 cap.
Saved float RGB is clamped for final measurements; differentiable decoder output
is not clamped. All frozen parameters stay unchanged.

All 72 baseline branch corrections are nonzero and within scalar-trace bounds,
but same-step total loss rises in 2/18 anchor and 10/18 M2 correction steps. A valid
bounded gradient does not certify local descent in the executed dtype. Native
and frozen-state equality are runtime checks; per-step corrected states were not
saved, so cap verification is from scalar traces, not reconstructed state arrays.

The same-setting repeat `pilot_0bf51c4b98cda6481e88` (3229428) validates 18 pairs,
108 camera videos, and 72 nonzero bounded corrections. All 12 M0 branches exactly
reproduce saved latents and generated arrays. Neither guided method reproduces
any branch exactly; future whole-selected-view RGB MAE between executions is
0.00174207 for anchor and 0.00174603 for M2. This is not a mask metric or a
between-method difference. M2-minus-anchor drift/gap remain positive in all 6 units.
Its gap contrast changes by−0.00034601 from the original despite the same settings.

Cached input arrays, scientific settings, method order, and checked numerical-core
files match. The broader runner wrapper differs, so the whole pipeline is not
claimed byte-identical. All 84 first-step scalar diagnostics match, but none of 48
retained clean/latent gradient arrays match tolerance rtol 1e−5/atol 1e−10. Full
intermediate states were not saved; equal scalars do not prove identical tensors.
One repeat does not estimate a variance distribution or establish an operator-level
cause. Precision, gradient path, and subsequent denoising remain hypotheses to
investigate, not established explanations. The compact plot and detail records
are under `docs/environment/repeat_comparison/`.

The schedule diagnostic `pilot_0663059a0dd859e13d45` (3229519) retains the
original M0/anchor/M2 order and strength/cap 0.001, but omits step 45, using 30/40.
It validates 18 pairs/108 camera videos with 48 nonzero bounded corrections, and
all 12 M0 branches again reproduce the original exactly. M2-minus-anchor drift
is +0.000036903516 and pair gap −0.000021865423; the descriptive three-label gap
interval spans zero. A slight gap reduction coexists with worse anchoring drift.
Within the late campaign, M2 drift worsens in 4/6 units/all 3 case means; pair gap
improves in 4/6 units and 2/3 case means. Relative to either original or repeat,
omitting step 45 raises drift for both methods in all 6 units while reducing M2
pair gap in all 6. M2 late-minus-reference drift is +0.000196004/+0.000160240 and
gap −0.001161412/−0.000903701 for original/repeat references. The observed tradeoff
direction agrees, but magnitudes depend on the reference execution.
The planned reference is the original baseline; a separately labeled comparison
to the same-setting repeat is exploratory. This is one schedule campaign, not two
replications. Guided variability prevents attributing small differences solely
to omitting the late step. Final direction/reference-sensitivity details are in
`docs/environment/schedule_comparison/` and `docs/environment/schedule_vs_repeat/`.

## Measurements and visual-review limits

Small-mask drift and pair gap reuse the optimized region. The triangle inequality
already bounds pair disagreement by the sum of initial-anchor distances, so pairing
may be redundant with anchoring. Factual replay PSNR/SSIM use original future frames; these metrics are not
used by guidance and remain subject to dataset/source assumptions. Hold
and opposite-x branches have no recorded counterfactual references. LPIPS is
unavailable. Outside-mask change from the initial image is descriptive, not
calibrated action adherence. A repeated image can have zero drift while ignoring
action, so low drift alone does not imply a useful video prediction.

The post-selection source-only mask audit scores 10 recorded windows across 4 episodes:
window means range 0.00093865–0.00729400 RGB01; case-weighted mean 0.00402802. All 5
snapshot references remain unavailable. Masks are unchanged. This audit gives
context for initial anchoring as an operational constraint, not proof of invariant
physical pixels or the cause of the M2 contrast. Authoritative combined summary:
`docs/environment/factual_mask_audit/combined/summary.json`, SHA256
`d004daa66999ec36c531782aa54209efe06fbc162608cf812f6da5e2a9ececa2`.

Locked blinded assistant reviews cover 45 seed 0 paired sheets/90 branches: 9 baseline,
21 recorded-expansion, 15 snapshot. Review uses selected external stills only, not
all camera videos or continuous playback. Broad layout persists with softened fine
detail; gripper visibility limits some judgments. Recorded-expansion missing/
duplicate flags are 30 false/12 unknown each; apparent motion 12 true/30 unknown;
deformation 42 unknown. Snapshot missing/duplicate/sampled-flicker flags are all
false, while motion/deformation/correctness are unknown. Baseline 899 cannot support
missing/duplicate-gripper judgments. No calibrated action correctness or human
quality preference is established. Reviews were locked before method keys were joined.

## Presentation, cost, and remaining review

The eight-page `case_atlas/presentation_cases.pdf` contains six illustrative cases
and an original-baseline locality diagnostic. All 8 pages passed assistant layout
inspection. Recorded tradeoff examples are explicitly outcome-aware; two snapshot
layouts were chosen from inputs before generated-output inspection. The diagnostic
crop comes only from the frozen mask bounding box plus margin, with one common
0–0.02 RGB01 difference scale and zero clipped pixels. The full atlas retains every
campaign/setting/case/seed identity, all 3 views, source contracts, and saved media.
It is an offline artifact; browser playback was not automated in this environment.

Final accounting covers 16 terminal project jobs, 11 attempted model runs and 10
verified completed model runs: 9210 allocated GPU-seconds /2.5583333333 GPU-hours,
with no lookup errors. It includes cold loading, exports, failed/retried jobs and
prior smoke/history. The original checkpoint's 2752 GPU-seconds/0.76444444 GPU-hours
remain historical evidence. The final schedule campaign and both declared reference comparisons are complete. Per-pair
timers cover preparation, sampling, final decoding, and CPU copies, excluding model
loading/export; fixed method order and first-use overhead prevent speedup claims.

The final report is four pages including references, with all required headings,
resolved citations, stable source/evidence hashes, and no overflow. All four final
rendered pages passed assistant layout inspection and independent scientific
review; `build/visual_review.json` and the copied root review pin the artifacts. Author review of prose, interpretation, actual assistance policy, and course
format is still required. No holdout, action-guided M1/M3, submission, commit, or
remote push is implied by the expanded package.
