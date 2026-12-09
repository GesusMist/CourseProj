# Project status

## December 8 report revision

The current [eight-page final report](reports/final_20261206/main.pdf) covers only
the current two-camera short study and two saved long-rollout examples. At the
author's request, the historical-mask detour and same-camera comparison have been
removed from the report, its figures, tables, claims, and build dependencies.
The five retained numerical tables and nine percentage claims are unchanged.
The [refreshed source/report delivery](docs/final_submission/report_refresh_20261208.md)
records the updated build and package checks. No experiment or runtime code changed.
Earlier dated experiment records below remain preserved provenance.

## December 6 final wrap-up: experiments complete

The final report is prepared for the December 8 submission under
[reports/final_20261206](reports/final_20261206/README.md), with a full CVPR draft
for author review and no fixed page constraint. All 307 CPU tests passed
(138 unit, 169 integration) against unchanged final experiment/package source
`2e2d19b38351085af0016afdc62400c95bc877c857a0d36b31fbd9b91f658715`.

Job 3299968 completed with exit 0:0. The prespecified same-camera bridge passed
3,784 independent checks: all 14 pairs, 84 camera videos and 24 historical
comparison pairs, exact native/active-zero controls, and all 78 corrections
applied without skips. Frozen model/source and cached input hashes passed.
Only the historical camera receives guidance (899/view 1, 1799/view 0,
18599/view 0); both external cameras are evaluated on the same exact user masks.

Replacing small masks on that same camera lowers anchoring's mean observed-image
background error by 0.5436%; adding the second user-masked camera lowers it a
further 1.2636%. Both reductions occur in all six units. At the new one-camera
setting, full pairing still has 0.3871% higher error in all six units and 2.7867%
higher mean branch disagreement than anchoring. The main two-camera short study
retains its 1.3954% error and 5.5880% disagreement penalties for full pairing.
The bridge separates both implementation changes without a new weight sweep.

The new CPU analysis of saved two-case five-second continuations passed 641
checks. Across their 24 future frames, full pairing has 1.3580% higher error and
5.8378% lower disagreement than anchoring; quarter pairing has 0.4667% higher
error and 4.4135% lower disagreement. These are two single-seed development
examples, with no new long-video inference and no action-accuracy claim.

The final job used 666 GPU-seconds (11 minutes 6 seconds), estimated 24.975 SU
at the verified rate; this is not posted billing. Cumulative actual allocation
is 18,624 GPU-seconds (5.173333 hours), with 15.5 conservative reserved hours.
No project job remains active. See [final accounting](docs/environment/final_wrapup_20261206/final_accounting.json),
[final audit](docs/environment/final_wrapup_20261206/bridge_independent_verification.json),
and [locked report evidence](docs/environment/final_wrapup_20261206/derived_outputs_manifest.json).
A plot-only audit rerun and its corrected publication references are documented
in the adjacent audit-publication/amendment records; raw experiments and numeric
CSVs did not change.

Source and native-evidence ZIPs are prepared separately according to
[delivery instructions](docs/final_submission/README.md). Report/page and clean
extraction checks are recorded with those artifacts. The held-out manifest
remains empty and the final confirmatory protocol unfrozen; M1/M3, calibrated
action accuracy, independent scene generalization and current human output
ratings remain unvalidated. The author reviews the report and course requirements;
no coursework portal submission is claimed.

## November 30 requested five-second grids: completed

The two requested unlabeled2×2videos are complete: [18599 view1](results/analysis/user_mask_long_video_20261130/videos/CS689_18599_view1_5seconds_2x2.mp4) and [199 view1](results/analysis/user_mask_long_video_20261130/videos/CS689_199_view1_5seconds_2x2.mp4). Both are genuine25-frame predictions at5FPS, with Ctrl-World/anchoring on top and full/quarter pairing below; seed0, recorded-action branch. No slowdown, interpolation or looping was used. Each method uses six autoregressive chunks under the exact user masks in both external cameras.

Job3289561 completed0:0. All288CPUtests passed before launch; the [independent native audit](docs/environment/user_mask_long_video_20261130/independent_verification.json) passed7,163checks including935exactarraycomparisons. All50chunk-pairs,8stitchedrollouts and48sourcecameraMP4s passed. Bothactive-zero controls matched anchoring exactly; all228corrections applied without skips. All four18599opening segments matched prior outputs exactly; the199historicalM0diagnostic comparison also matched exactly. Frozen model and source checks passed. The two final grids passed frame/duration/tile-content checks and assistant visual inspection of their final frames.

This allocation used2,340seconds (39minutes), estimated87.75SU at the verified rate; this is not posted billing. Cumulative actual allocation is17,958GPU-seconds (4.988333hours), with15/15conservative reservedhours. No project jobs remain active. See [accounting](docs/environment/user_mask_long_video_20261130/job_accounting.json) and [completed work record](docs/environment/user_mask_long_video_20261130/current_work.json). The PSNR/SSIM workbook below remains the separate one-second experiment; these two single-seed long rollouts are not merged into those means.

## November 30 PSNR/SSIM supplement and comparison video

The [updated score workbook](results/analysis/current_score_export_20261130/CS689Zhengzhong_new_mask_scores_with_PSNR_SSIM_20261130.xlsx) adds MSE, PSNR and SSIM from the same 18 new guided pairs and six reused Ctrl-World baselines. Background metrics compare both branches with the observed starting image on user masks; factual metrics compare replay only with recorded future frames over each full external-camera image. Background SSIM uses only complete 11×11 windows inside the unchanged masks. Equal-camera/seed/input mean PSNR is averaged in dB. Anchoring has the highest mean PSNR/SSIM in both categories, with small descriptive differences; no action-accuracy claim follows. All earlier workbook scores are retained, and the original workbook remains unchanged. CPU computation took38.45seconds; no generation or GPU job was required.

The [unlabeled 2×2 video](results/analysis/current_score_export_20261130/official_18599_start14_seed0_replay_view1_four_methods_unlabeled.mp4) shows18599/start14, seed0, replay branch, external view1: Ctrl-World/anchoring above full/quarter pairing. It contains the five native frames at5FPS (one second),640×384. Metric checks and workbook validation are in [the image-quality evidence folder](results/analysis/current_score_export_20261130/image_quality/); video validation is beside the MP4.

## November 30 consolidated current scores

The [single Excel workbook](results/analysis/current_score_export_20261130/CS689Zhengzhong_new_mask_scores_20261130.xlsx) contains only the three new user-mask guidance methods and matched unguided Ctrl-World baseline, all evaluated on the same user masks. Summary, per-input, per-seed and per-camera tables cover three inputs and two seeds; the six M0 predictions are reused. Previous-mask guided predictions and technical controls are excluded. Export checks reproduce camera/seed/input means and verify every workbook table cell against the audited sources. No new experiment was run. See the [export verification](results/analysis/current_score_export_20261130/current_scores_export_verification.json).

## November 30 user-selected background study: completed

The user's regions are imported exactly: 18 direct drawings plus 12 same-camera copies across related episode windows, giving 30 masks for all 15 existing inputs. Masks cover 33.98–80.66%; all selected pixels and original UI status are retained. The user explicitly authorized all nonempty drawings. The [new research report](docs/user_background_study_20261130.md) is the current numerical update; earlier reports remain historical snapshots.

All 15 inputs have revised historical scores. On the unchanged strict six-unit outputs, full pairing differs from anchoring by +0.0381% background error and +2.5624% disagreement across both user-marked cameras. Holding the historical camera fixed, its error penalty falls from +6.2654% under the old small mask to +0.0711% under the user mask. This is an evaluation-region sensitivity result.

**New job 3289324 completed and independently passed**: 18 scientific pairs across three inputs/two seeds and two technical controls, using both external-camera user masks during generation. New anchoring mean error is 0.0278151163, full pairing 0.0282032418, and quarter pairing 0.0279995438. Full/quarter pairing add +1.3954%/+0.6630% background error and +5.5880%/+0.1921% disagreement versus new anchoring; both have higher error in all six units. New anchoring lowers error 1.8004% versus old anchoring under identical evaluation masks but raises disagreement 3.6328%. These are development tradeoffs; mask geometry and guided camera count changed together.

The new native audit verified all 20 pairs/120 MP4 and both exact controls. All 277 CPU tests passed. Initial appearance error and change relative to the generated first frame are reported separately; they are not additive error components. Action accuracy and independent physical-scene generalization remain unmeasured. Phase 2 remains active; holdout unused.

This allocation used 993 seconds, approximately 37.2375 SU (estimate, not posted billing). Cumulative actual allocation is15,618 GPU-seconds/4.338333 hours; conservative reservations are14/14 hours. All project jobs are terminal. Source digest remains `e59d43c130cbda2e0695bb4b9f4a329279c0911439cd2e194cd9f72481203439`.

Read [all 15 input scores](docs/environment/user_background_20261130/historical_case_summary.csv), [new-generation summary](results/analysis/user_background_new_generation_20261130/summary.json), [offline figures/videos](docs/environment/user_background_20261130/report/index.html), and [final accounting](docs/environment/user_background_20261130/job_accounting.json). Next scientific questions are a same-camera mask ablation and independently measured foreground action response; neither is completed evidence.

## November 30 five-second source videos for region selection

The user clarified that the requested per-case videos are original source footage
for selecting background regions. The [downloadable video set](artifacts/CS689Zhengzhong_5second_source_videos_20261130.zip)
contains all 15 editor cases, with 15 labeled two-camera comparisons and 30 clean
single-camera clips. All are five-second, native-rate, contiguous source excerpts;
no model inference, slow playback, interpolation, or repeated-frame padding was used.

Eight recorded windows begin at the editor image. The late windows 1799/start23
and 899/start113 include earlier footage, with the editor image explicitly marked
at 1.4 and 3.4 seconds respectively. Five supplied example videos retain native
4 FPS and remain qualitative source context: their physical origin and later
state/image alignment have not been independently validated. They do not become
factual evaluation references. See the [source plan](docs/environment/all_case_long_review_20261130/source_context_plan.json)
and [scope record](docs/environment/all_case_long_review_20261130/context_scope.json).

The existing editor, masks, cohorts, results, and model inputs remain unchanged.
New mask selections may now be informed by this source-video context and must be
recorded as exploratory revisions. Next: the user reviews clips, draws regions
in the downloaded editor, and returns its JSON. No GPU job was launched.

Independent source/frame/timing verification passed 3,947 checks across all 45
clips; representative local-browser playback and decoded-frame visual checks also
passed. See [media verification](docs/environment/all_case_long_review_20261130/independent_video_verification.json).

## November 30 background-region review tool

The user identified inappropriate background regions and requested an interactive
editor. The [self-contained HTML](artifacts/CS689Zhengzhong_background_region_editor_20261130.html)
opens locally without HPRC or a server. It contains all 15 existing development
inputs and both external cameras (30 audited starting images), with the three
recent cases listed first. Rectangle/polygon/brush tools, erase, zoom, undo/redo,
review status, JSON export/import, and optional previous-mask overlays are included.

New selections start empty. No human review has been completed by building this
tool. Returned rasters will be retained exactly as post-output exploratory
proposals; they are not automatically approved for five-second guidance or used
to replace historical masks. The moving wrist camera and final holdout are absent.
See [instructions](annotations/background_review_20261130/README.txt),
[source audit](annotations/background_review_20261130/source_audit.json), and
[return validator](annotations/background_review_20261130/validate_return.py).

Next step: the user downloads the HTML, draws regions, marks reviewed views, and
returns its exported JSON. Validate that return, inspect eligibility/visibility,
and explicitly record revised-mask evaluation separately from historical results.
No new GPU job was launched for this editor; model source and old masks remain
unchanged. Existing experimental findings below retain their original masks.

Validation: 34 actual Chromium browser checks pass, including zoom-coordinate
accuracy, undo/redo, case/camera isolation, JSON round trips, and rejection of
malformed imports. The separate return validator passes 22 contract tests and
138 catalog/staging checks. Another 116 integration checks validate the actual
browser exports, exact staged rasters, and fresh-browser round trips. These are
software fixtures, not human annotations.

## November 30 five-second predictions complete

The user requested genuine longer predictions for visual drift inspection.
Job **3289237** completed and passed **3,190 independent checks**, including
360 exact array comparisons. Read the [study findings](docs/long_rollout_study_20261130.md),
watch the [five-second comparison MP4](artifacts/CS689Zhengzhong_5second_comparison_view1_20261130.mp4),
or download the [standalone review ZIP](artifacts/CS689Zhengzhong_5second_review_20261130.zip).

- One existing development case/seed, three methods, six autoregressive chunks:
  25 frames at 5 FPS, spanning nominal times 0–4.8 seconds. All 18 camera videos
  decode correctly. These are new predictions, with separate generated histories.
- All three first chunks reproduce the prior native arrays/gradients exactly.
  Active zero-pair recovery passes at the third chunk with distinct branch histories.
- Over the 24 future slots, pairing has 9.93% more masked drift than anchoring,
  but 36.68% less pair disagreement. This is a one-trajectory tradeoff; the longer
  replay includes orientation/gripper changes and the small mask is not validated
  as unaffected over that horizon. Robot-action accuracy remains unmeasured.
- **268 CPU tests pass** (103 unit, 165 integration), source
  `5a7912fa426739de9c2ca6615b6d5d40dbe44731a9ddc1bdb6c50e4b50dfa642`.

Allocated time was 878 seconds, approximately 32.925 SU. Cumulative allocation is
14,625 seconds / 4.0625 GPU-hours; reservations are 13.5/14 hours. No project job
remains active. Phase 2 stays active and the final holdout is unused. Earlier
reports, source snapshots and archives remain preserved.

## November 29 study complete

Read [today's research findings](docs/study_continuation_20261129.md) and the
[verified research update ZIP](artifacts/CS689Zhengzhong_research_update_20261129.zip).
The user clarified that work should focus on study, not presentation preparation.
No slide deck was completed. Phase 2 remains active and the final holdout is unused.

- Fixed mask interiors/boundaries preserve the mean paired-guidance disadvantage
  across all six strict case/seed units. Quarter-weight individual drift rankings
  are sensitive to region choice. The masks cover only 1.32–2.22% of the image.
  Independent native-array arithmetic verification passed.
- A separate 60-frame alternate-camera feasibility review improves coarse visibility
  in some examples but supplies no validated action score or method ranking.
- GPU job **3287175** completed on `fc024`: sixteen local clone probes compare full
  and detached-denoiser gradients at one saved case/seed/step, with two fixed
  strengths. The simpler mode decreases active loss in 3/8 single-branch probes
  versus 5/8 for full, and is worse in 6/8 matched comparisons. Smaller requested
  steps are not uniformly better. These are dependent conditions, not independent cases.
- The new audit passed **3,350 checks**, with four exact prior-response bridges,
  all sixteen CPU/GPU update matches, frozen weights/inputs/source and no solver
  advancement. No final-video, action-accuracy or derivative-speed benefit is claimed.
- All **255 CPU tests pass** (90 unit, 165 integration) on frozen source
  `cc6f511e7fe79a84a4ac87ac4da9baeeafe5118218b4ca2120a9816d8b10d16c`.

The job used **420 allocated seconds / seven minutes**, approximately **15.75 SU**.
Cumulative allocation is 13,747 seconds / 3.818611 GPU-hours; reservations are
13 of 14 hours. All project jobs are terminal; none is active or queued.
See [accounting](docs/environment/gradient_modes_20261129/job_accounting.json).
Keep anchoring as the stability reference. A future measured-loss acceptance test
would need separate rollout validation; reliable robot-motion measurement remains
necessary for the stability–action question. Historical reports and archives stay
preserved, and M1/M3 remain disabled.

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
