# Project status

## Further study complete — November 28

Seven further-study jobs completed and passed independent audits. Read the
[plain-language findings](docs/further_study_findings_20261128.md),
[six-unit video review](docs/environment/further_study_20261128/video_review.html),
and [verified update ZIP](artifacts/CS689Zhengzhong_further_study_20261128.zip).
Extract this update over the original project ZIP; it also contains the earlier
November 28 continuation. Historical snapshots below retain their dated scope.

- The precision diagnostic passed 2,322 checks across 31 files / 192 tensors.
  Repeatable derivatives can still propose locally unfavorable updates; no single
  numerical cause or higher-precision ground truth was established.
- Strict complete-rollout replication reproduces all 39 saved arrays and scientific
  records on one case/seed. Active zero-pair guidance exactly recovers anchoring
  across all six case/seed units in the subsequent matrix (90 saved arrays).
- The three-window/two-seed matrix contains 30 pairs / 180 camera videos. Reducing
  pair weight from 1 to 0.25 improves both background metrics in all six units,
  but still averages 0.96% more drift and 29.54% more disagreement than anchoring.
  No unit improves both metrics over anchoring. Preserve this negative result.
- This round adds 38 paired rollouts / 228 camera videos including technical
  controls, reusing existing development inputs. It does not add independent scenes.
- All **246 CPU tests pass** (81 unit, 165 integration), with frozen source
  `9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59`.

This round used **2,454 allocated GPU-seconds / 40.9 minutes**, approximately
**92.025 SU**, not a posted billing claim. Project totals are 13,327 seconds /
3.701944 GPU-hours, with 12.5 reserved hours against the local 14-hour cap under
the user's approximately 9,000-SU authorization. All jobs are terminal; none is
active or pending. See the [accounting](docs/environment/further_study_20261128/job_accounting.json)
and [prespecified protocol](docs/further_study_protocol_20261128.md).

Next: use anchoring as the stability reference and validate independent robot-motion
measurements before testing the action–stability tradeoff. Further broad weight
tuning is not prioritized. Phase 2 remains active, M1/M3 remain disabled, and the
final holdout, model weights, historical report and earlier archives are unchanged.

## November 28 project ZIP and reproducibility findings

The user requested a downloadable ZIP before continuing. The verified
[project ZIP](artifacts/CS689Zhengzhong_20261128.zip) contains 5,484 entries,
including all thirteen saved run folders and the 810 comparison videos.
It captures the project before today's study changes; its
[checksum](artifacts/CS689Zhengzhong_20261128.zip.sha256) and integrity JSON are
saved alongside it.

The user authorized approximately 9,000 SU for continued study. Live account
verification found 9,303.45 SU on the matching allocation. The initial bounded
reservation-cap increase is eight to ten GPU-hours, with no reclaimed prior
reservations. Strict retry **3285902** and fresh-process replication **3285904**
both completed on `fc024`. All 82 saved native tensors match byte for byte between
processes; derivatives repeat exactly within each process, and zero-pair agrees
with anchoring. Starting latents and forwards match the original default snapshot.
Weights and source remained unchanged; independent audits passed 988 and 1,491
checks. This is one fixed case/seed/step, with no new evaluated rollouts.

Repeatable combined-versus-separate gradient residuals remain 7.85% replay and
21.83% hold. CPU reconstruction shows that higher-precision final addition alone
does not resolve them. The next controlled test concerns earlier derivative
precision, followed by a full-rollout reproducibility control before weight tuning.
Read the [new findings](docs/continuation_findings_20261128.md).

The full CPU suite passes **224 tests** (64 unit, 160 integration), with source
unchanged during validation. Today's GPU use is **585 seconds / 9.75 minutes**,
approximately **21.94 SU**; cumulative actual use is 10,873 seconds / 3.020278
GPU-hours. Conservative reservations total nine hours against the revised
ten-hour cap. No project GPU job is active. See the
[protocol](docs/study_continuation_20261128.md),
[accounting](docs/environment/continuation_20261128/job_accounting.json), and
[authorization record](docs/environment/continuation_20261128/budget_authorization.json).
Phase 2 remains active and the final holdout stays unused.

## November 27 development continuation

The user authorized continued study. Phase 2 remains active; final held-out data
remain unused. Read the [new findings and next experiment](docs/continuation_findings_20261127.md)
and [diagnostic plan](docs/study_continuation_20261127.md).

Job **3285107** completed on `fc026` in 544 allocated seconds. At identical saved
states, forward predictions repeat exactly while decoder gradients differ by up
to 0.0525% and full latent gradients after denoiser backward by up to 9.574%
(relative L2, fixed incoming gradient). Anchor/pair gradients align for replay
and oppose for hold at this one step. Frozen state and executed source stayed
unchanged; 822 independent artifact/arithmetic assertions passed. This is one
case, seed, and denoising step; no final-video improvement is claimed.

Strict follow-up **3285110** failed during model loading when its scheduled
cleanup signal interrupted a U-Net weight copy. It used 534 allocated seconds
and saved its failure/provenance record. It produced no strict forward or gradient
measurements; strict reproducibility remains unknown. No automatic retry was
submitted. See `docs/environment/continuation_20261127/` for both attempts.

Fresh CPU validation passes **218 tests** (61 unit, 157 integration), with source
unchanged during validation. Actual cumulative allocated GPU use is **10,288
seconds / 2.857778 hours**, including the failed follow-up. Conservative requested
reservations now total **eight hours**, exhausting the existing cap. Further GPU
work requires a revised budget. No project GPU job remains active.

The [research update](docs/research_update_20261127.md) adds five recent primary
sources. The [motion review package](annotations/motion_review_20261127/index.html)
contains thirty fixed development frames; every human-review task is still
unreviewed. At the user's request, a separate assistant review records ten
approximate visible landmarks and twenty ambiguous frames, with no reliable
method ranking or human-validation claim. No action-accuracy score is available. See the
[measurement plan](docs/motion_measurement_plan.md). The historical report,
comparison results, and archives below remain preserved.
The continuation supplement is
[`artifacts/continuation_20261127.tar.gz`](artifacts/continuation_20261127.tar.gz),
with a per-member integrity record in the adjacent JSON.

## Preserved November 1 milestone snapshot

Updated November 1, 2026 (America/Chicago; final model accounting November 2 UTC).
Active phase: **2**. Expanded locality-only model work and validation are complete.
**The revised four-page CVPR report and presentation pass build and visual checks.**
The report preserves the proposal's wording style and all ten references pass fresh
primary-source checks. Author review remains pending. The CVPR revision is in
[`artifacts/milestone2_cvpr_report_20261101.zip`](artifacts/milestone2_cvpr_report_20261101.zip).
The earlier full archive preserves the expanded results and pre-CVPR report.
Its integrity is recorded in
[`artifacts/milestone2_expanded_20261101.json`](artifacts/milestone2_expanded_20261101.json);
the builder publishes that sidecar only after every archived member passes verification.
Phase 3 is inactive; the final protocol is unfrozen and no final holdout was consumed.

## Completed scope

Seven comparison campaigns contain **135 paired runs, 270 multiview branches and
810 camera-video files**. They cover **15 distinct development inputs**:
ten recorded windows from four episodes, plus five provided initial layouts from
one apparent shared setup. The original three-window baseline is preserved.
There are 25 distinct case/seed identities and 49 campaign/case/seed combinations;
settings and technical repeats do not create new cases or independent scenes.

| Campaign | Pairs | M2 minus anchor drift | M2 minus anchor pair gap |
|---|---:|---:|---:|
| Original baseline | 18 | +0.00037034 | +0.00098010 |
| Half requested strength | 12 | +0.00032084 | +0.00074916 |
| Quarter requested strength | 12 | +0.00013899 | +0.00001140 |
| Added recorded windows | 42 | +0.00031205 | +0.00024945 |
| Provided initial layouts | 15 | +0.00029883 | +0.00002929 |
| Same-setting technical repeat | 18 | +0.00038881 | +0.00063408 |
| Late-step omission | 18 | +0.00003690 | -0.00002187 |

Values are mean absolute RGB differences; positive deltas are worse for M2.
Within each campaign, measurements are averaged within declared setup labels,
then labels receive equal weight. Physical/statistical independence is unverified.
Campaigns remain separate; there is no pooled confirmatory estimate. See
[the final campaign table](docs/environment/campaign_comparison/campaign_comparison.json).

## Findings

- At the original three-step schedule, M2 has higher drift than independent
  anchoring in all 6 baseline, 14 added-recorded and 5 initial-layout case/seed
  comparisons. Pair-gap effects are mixed in the added inputs. Both guided
  methods lower cohort-mean masked drift versus unguided M0; pairing contributes
  less drift reduction than the anchoring control.
- One same-setting technical repeat reproduces every saved M0 latent, raw-VAE
  and generated array exactly. Guided outputs and first-step gradients differ
  despite matching cached inputs, numerical core, settings and method order.
  The runner wrapper has newer provenance handling and is not byte-identical
  to the original wrapper. The negative primary contrast repeats in all six
  units. A cause of backward variability is unresolved; one repeat is not a
  full variance estimate.
- Omitting correction step 45 lowers M2 pair disagreement while raising drift,
  relative to both the original baseline and its technical repeat. In the
  late-step campaign, M2 minus anchoring is slightly negative for mean pair gap
  and positive for mean drift. This exploratory tradeoff is not a general gain.
  See [reference sensitivity](docs/environment/schedule_reference_sensitivity.json).
- Fixed-mask outcomes are related to the optimized objective. Factual image
  metrics are not used by guidance and apply only to the selected external
  camera of a validated recorded replay. They do not establish action accuracy.
  The five initial-only inputs have no factual future scores.

## Source and review boundaries

The 12 original human input-review tasks remain preserved byte-for-byte with SHA256
`a14b11cb8e3986351c3cc2877fb69bc1442f20f0cfc740027fefa3105d1d8429`.
The separate normalized copy records 25 disclosed repairs, including the user's
explicit rectangle clarification. Baseline masks are small assistant restrictions
of human proposals. The 12 added input/mask judgments are assistant-derived.
The earlier invalid 199/start8 window remains excluded; added 199/start6 passes
the native angle-wrap and clipping checks.

A blinded assistant inspection covers 45 seed-0 paired contact sheets / 90 branches
across the 15 inputs, one selected external view and five stills per pair. It does
not cover all videos, sensitivity/repeat/schedule outputs, or calibrated action
correctness. Human generated-output review remains pending. The post-selection
[source-mask audit](docs/environment/factual_mask_audit/combined/summary.json)
measures nonzero recorded variation in all ten eligible windows and leaves the
five initial-only units unavailable. No masks or cases were changed by that audit.

## Validation and cost

- **192 software tests passed** (50 unit, 142 integration), with no failures,
  errors or skips and unchanged source during the run. Evidence:
  [final CPU validation](docs/environment/expanded_final_cpu_validation.json).
- All seven comparison campaigns pass strict source, cached-input, output,
  scheduler, correction-bound and frozen-weight validation. All 810 camera-video
  files decode. Model weights remain unchanged.
- Independent arithmetic checks cover all 135 pairs: RGB L1 agrees exactly;
  120 eligible factual image-score checks agree to floating-point precision;
  15 initial-only pairs retain unavailable factual scores. Maximum SSIM discrepancy
  is 3.78e-15. See [crosschecks](docs/environment/all_campaign_metric_crosschecks.json).
- Final accounting covers 16 terminal project jobs and 11 attempted model
  campaigns, of which 10 completed and validated (including historical controls).
  Total allocated GPU time is **9,210 seconds / 2.558333 GPU-hours**. Conservative
  reservations total 7.5 GPU-hours, below the 8-hour cap. No project GPU job remains
  active. See [accounting](docs/environment/job_accounting.json).
- Failed setup/transfer history and the zero-pair expanded-adapter failure are
  preserved. The adapter repair passed real-input preflight before its versioned
  retry. A scheduler timeout accepted the final job despite returning no ID;
  scheduler/run evidence recovered the ID without duplicate submission. The
  submission helper now journals ambiguous attempts and blocks blind retries.

## Presentation and reproduction

Open the [four-page report](reports/milestone2/main.pdf),
[eight-page selected-case walkthrough](reports/milestone2/case_atlas/presentation_cases.pdf),
[interactive local atlas](reports/milestone2/case_atlas/index.html),
[complete casebook](reports/milestone2/case_atlas/casebook.pdf), and
[detailed findings](reports/milestone2/findings.md).
The short presentation explicitly states its illustrative selection criteria.
The four-page report has resolved citations, stable build inputs, a passing
[scientific audit](docs/environment/cvpr_report_scientific_audit.json), and
[visual inspection of every page](reports/milestone2/build/visual_review.json).
The [expanded archive](artifacts/milestone2_expanded_20261101.tar.gz) includes the
complete outputs and pre-CVPR reproduction records; its adjacent JSON contains
the checksum. The CVPR report revision has its own source ZIP and integrity JSON.

The immutable [baseline archive](artifacts/milestone2_baseline_20261101.tar.gz) and
original October 31 progress snapshot remain unchanged. See
[archive instructions](artifacts/README.md) and [runbook](docs/runbook.md).
Calibrated action guidance, M1/M3, verified physical-site generalization and human
output quality ratings remain outside the completed locality-only scope.
The author must review the report against actual course requirements before submission.
