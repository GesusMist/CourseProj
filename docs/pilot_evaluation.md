# Locality pilot evaluation

`scripts/evaluate_pilot.py` reads saved development runs without loading a model or
running inference. `scripts/pilot_figures.py` makes quantitative figures and a
deterministically selected visual-review package from that analysis. The
implementation is tested with explicitly synthetic fixtures; those fixtures are
refused by the production loader and never constitute a model experiment.

## Commands

From the activated project environment, after a real pilot campaign has completed:

```bash
python scripts/evaluate_pilot.py --runs CAMPAIGN_DIRECTORY --output NEW_ANALYSIS_DIRECTORY
python scripts/pilot_figures.py --summary NEW_ANALYSIS_DIRECTORY/summary.json --output NEW_ANALYSIS_DIRECTORY/figures
```

The analysis output must be outside the immutable campaign directory. New
evaluation does not change generated arrays or resume sampling.

Validate a completed whole campaign before collecting its evidence:

```bash
python scripts/validate_pilot_artifacts.py --run PATH_TO_PILOT_CAMPAIGN
```

The validator reconstructs the exact case/seed/method matrix from the run config,
checks its archived source/cohort/masks, recomputes cached input hashes, verifies
all declared pair artifacts including six display videos, and checks scheduler,
gradient and trust-region evidence. Hash validation is the default; optionally
pass `--decode-videos` to independently decode every display MP4 again. Original
runner output already records its own successful five-frame shape checks.
`collect_evidence.py` uses this validator for completed pilot campaigns while
retaining failed/incomplete campaigns and their measured resource costs.
Guidance-smoke campaigns have evidence type `model_guidance_smoke`; the main
matrix has type `model_locality_pilot`. The project `evaluate --runs ... --split
dev` command accepts either a campaign directory or its parent, validates each
completed campaign, and emits a separate evaluator command for each scientific
pilot. Smoke controls are listed separately and are never merged into a method
comparison.

## Input contract

Each attempted case/seed/method pair has `pair.json`. Required identity fields are
`run_id`, `case_id`, `scene_id`, integer `seed`, `method` (`M0`, `B_anchor`, or
`M2`), `split: dev`, and terminal `status`. Failed/incomplete records retain their
status and reason in attempted-run denominators. Multiple failed attempts may
precede one completed unit; two completed versions of the same unit require
separate campaign/sensitivity analysis rather than silent selection.
Records with `stage: equivalence` remain in a separate `diagnostic_records` list;
zero-strength smoke controls do not masquerade as extra paired-locality samples.
Pass smoke and matrix campaign directories separately, since they may contain
different completed settings for the same case/seed/method.

A completed pair also has:

- `decoder_policy: sequence_safe`, `future_slots: [1,2,3,4]`, and `selected_view`
  equal to 0 or 1. The wrist view cannot supply a fixed-image background metric.
- `arrays_file: arrays.npz`, `arrays_sha256`, and the executed `source_digest`.
- `matched_inputs` with `condition_sha256`, `history_sha256`, `noise_sha256`,
  `actions_sha256`, and `mask_sha256`. They must agree across compared methods
  within each case/seed unit, along with scene label and selected camera.
- Optional `timing` values `pair_seconds`, `peak_allocated_bytes`, and
  `peak_reserved_bytes`, each finite and nonnegative. Timing definitions and
  synchronized measurement belong in the runner's provenance.

The pinned NPZ contains `generated_a` and `generated_b` (branches named by the
source contract) as float `[3 views,5 slots,3 RGB channels,H,W]`, `initial` as float
`[3 views,3 channels,H,W]`, and a binary fixed `mask` of shape `[H,W]`. The float
range is `[0,1]`; presentation MP4s and uint8 displays are never metric inputs.
Optional `factual_reference` has the generated-video shape and must contain the
original recorded replay reference, not a VAE reconstruction. No factual
reference is assigned to the counterfactual hold branch.
New sources declare `source_role`, `factual_reference_validated`, `action_family`,
`branch_labels` (`a`/`b`), `nominal_source_fps`, and `physical_timing_verified`.
Legacy artifacts without these fields retain their recorded-validation scope.
`recorded_droid_trajectory` uses validated five-frame references and replay/hold
actions. `official_new_setup_initial_snapshot` uses only frame/state zero,
`initial_original_uint8[3,H,W,3]`, and no factual-reference arrays. Its two
synthetic actions ramp native x by opposite signed `translation_magnitude_m`
over four future slots; six history slots and the current pose are fixed. The
legacy NPZ keys named `replay_*`/`hold_*` are branch-A/B storage aliases for this
family, so presentation must use the explicit branch labels. Snapshot cases have
null factual PSNR/SSIM. Their nominal source FPS is container metadata and does
not establish physical timing or velocity. Display FPS is presentation only.
The strict validator also checks archived candidate/annotation hashes and
audited initial-image bytes for these new sources.
When raw decoder arrays are supplied, they must be finite and their declared
float01 conversion must exactly match the saved measurement images. Clipping
therefore cannot conceal an infinite decoder output.

## Outcomes and their limits

Background drift is masked absolute RGB difference from the initial image,
averaged over future slots, channels and selected pixels, separately for both
branches and then averaged. Pair difference compares the two branches under the
same fixed mask. Mask coverage must be at least 1% and leave a nonbackground
region. Slot 0 is excluded from every outcome.

Image change outside the mask and consecutive-future-frame change are descriptive
checks for suppression or unexpected changes. They mix actual arm/object motion
with artifacts and do **not** measure action adherence. A repeated-initial-frame
`D_freeze` control is computed separately: its perfect background score and zero
motion demonstrate why stability alone cannot establish success.

Factual replay quality includes whole-selected-view MSE/PSNR and Gaussian SSIM.
PSNR uses peak intensity 1 and mean squared error over all selected future pixels.
Exact equality gives a null PSNR with an explicit infinite-PSNR reason. SSIM uses
an 11x11 Gaussian window with sigma 1.5, population covariance, constants
`C1=.01^2`, `C2=.03^2`, a five-pixel valid crop, and RGB-channel/frame averaging.
It uses NumPy and SciPy, with saved versions, no resizing and no luminance
conversion. It is independent of the L1 guidance objective. LPIPS is explicitly
unavailable because the local implementation and assets have not been validated;
the evaluator performs no downloads.

Calibrated endpoint error, counterfactual reference quality, and human output
ratings remain null/unperformed until genuine independent evidence exists.
Initial human landmarks alone do not validate generated-image tracking.

`guidance_step_traces.csv` preserves hash-pinned local diagnostics: loss before
and after each correction, branch gradient/update RMS, trust bounds, changed
fractions, backoffs, and application status. The summary counts decreased,
increased, and unchanged total losses and applied/skipped branch corrections.
Mixed-precision steps can increase the measured same-step loss; neither a local
decrease nor a bounded update establishes better final video outcomes.

## Aggregation and review selection

Frames aggregate into pair outcomes, then case/seed units into declared scene
labels. Method summaries equally weight those scene labels. The primary paired
contrast is `M2 - B_anchor`; raw case/seed and scene differences are saved. With
at least three labels, a seeded cluster bootstrap describes uncertainty over
those labels. It is not a significance test or proof that the labels represent
independent physical scenes. The physical-independence count remains unknown.

All cases at their lowest available seed enter the qualitative gallery, with all
available methods. Selection is independent of metric rankings. A separate
`blinded_review/` package randomizes method aliases with seed 689 and stores the
identity key separately. Every review starts `unreviewed`; assistant inspection
must identify itself as assistant inspection, and cannot be recorded as a human
rating. Full-arm appearance, missing/duplicated/deformed grippers, apparent
flicker, and visible motion may be inspected, while calibrated correctness remains
unavailable. Failure counts stay in the quantitative summary even when no image
exists to review.

After the anonymous assistant review is finalized in
`blinded_review/assistant_visual_review.json`, `scripts/summarize_pilot_review.py
--review-dir .../blinded_review --output .../assistant_visual_review_summary.json`
checks the task/image/key and source-pair hashes before joining identities. It
preserves null flags and reports true/false/unknown branch denominators. The
review covers nine seed-0 contact sheets (18 branches), each in one selected
external view; it is neither a human rating nor playback review of all exported
videos. False flags mean no obvious gross artifact at contact-sheet resolution.

CSV tables, source metadata/array hashes, the evaluation code hash, and figure
hashes support report reconstruction without re-running generation.
`pilot_comparison.tex` is a booktabs fragment containing method completion counts,
background drift, pair gap, factual PSNR/SSIM, pair runtime, and maximum allocated
GPU memory. It states its averaging and timing definitions in source comments;
the report caption must retain those qualifications.
The compact `pilot_contact_sheet.png` uses prespecified case 899, seed 0, selected
external view and final future slot 4 when all three methods are available. Its
first row shows the recorded initial image with a mask contour and recorded
factual future; subsequent rows show replay/hold predictions from each method.
It supplements the full-frame gallery and is not an outcome-ranked example.

## Separate strength comparisons

`scripts/analyze_sensitivity.py --baseline BASE_RUN --variant half=HALF_RUN
--variant quarter=QUARTER_RUN --output NEW_ANALYSIS_DIRECTORY` validates and
evaluates each campaign separately, then checks identical frozen weights,
environment/precision/GPU, numerical-core hashes, camera, source roles, and all
five input hashes. Only `step_size` may differ. It reports M2-minus-Anchor within
each strength and matched same-method changes from the original strength.
Campaign/strength identifiers remain part of every identity, and repeated
settings never increase the independent case count. Source digests may differ
because archived analysis helpers changed; the numerical-core subset must match.
The actual saved 51-value Euler sigma arrays must also match. Only ordering of
the scheduler's `_use_default_values` bookkeeping names is ignored. Saved clean
and latent gradients at the first correction step are compared by exact equality
and an explicit tolerance; they precede any guidance update. Requested step size
is distinct from realized BF16 delta RMS, so the analysis separately summarizes
realized step fractions, changed-element fractions, and backoffs. These numerical
diagnostics do not establish quantization as the cause of a final outcome.
Use `--decode-videos` for independent display-video decoding as well as hashes.
Additional recorded windows and snapshot-only conditions remain separate
campaigns, with distinct source eligibility and setup-group counts.

`scripts/compare_campaigns.py --reference BASE_RUN --candidate REPEAT_RUN
--mode repeat --output NEW_ANALYSIS_DIRECTORY` requires identical guidance
settings and the original method/case/seed order. The `schedule` mode permits
only the declared `guidance_steps` change and retains all other settings. Both
modes compare cached inputs, saved sigma schedules, numerical-core source hashes,
first-step gradients, and final float outputs. One repeat describes an observed
discrepancy; it does not estimate a complete variance distribution. A matching
numerical-core subset does not imply that the entire executed program is byte
identical: the later runner adds source dispatch, export metadata, and read-only
backend logging, while the original cases retain the legacy preparation path.
Historical missing backend fields remain unknown.

The completed original-order repeat is analyzed in
`docs/environment/repeat_comparison/`. Its independent array-payload audit
confirms exact shape, dtype, and bytes for all 36 M0 generated/raw-decoder/latent
arrays (12 branches). Guided outputs differ despite matched cached inputs,
sigma schedules, numerical-core files, and 84 matching first-step scalar checks;
all 48 saved first-gradient arrays differ beyond the declared tolerance. These
observations qualify cross-run attribution and do not identify an operator-level
cause or establish a full variability distribution. A compact figure has its
own source CSV, renderer, and output hashes under `compact_figures/`.

The post-hoc schedule comparison retains the original baseline as its planned
reference in `docs/environment/schedule_comparison/`. A separately labeled
exploratory reference-sensitivity analysis in
`docs/environment/schedule_vs_repeat/` compares the same late-step outputs with
the completed repeat. Both use `compare_campaigns.py --mode schedule`, with
different `--reference` arguments and separate `--output` directories. The late
campaign preserves the original M0/Anchor/M2 method order. Reusing its outputs
against two references adds no model run, case, or independent observation, and
only one late-campaign entry belongs in the completed-campaign registry.

`scripts/crosscheck_pilot_metrics.py --summary SUMMARY --validation VALIDATION
--output RESULT_JSON` independently checks the evaluation arithmetic without
importing evaluator functions. It verifies run, pair, and array hashes and
recomputes all selected-view future-slot L1 outcomes, eligible factual MSE/PSNR,
and Gaussian RGB SSIM using explicit separable convolution. Snapshot-only cases
must omit factual arrays and retain unavailable factual scores. The crosscheck
confirms arithmetic and source eligibility, not action correctness or scene
independence.

## Campaign separation and final evidence

The original 18-pair result is preserved: paired locality increased background
drift and pair discrepancy relative to independent anchoring on all six original
case/seed units. Later analyses do not replace that result or pool repeated units.
The completed-campaign registry at
`reports/milestone2/case_atlas/campaigns.json` is the source of display-ready
campaigns; a configured or running experiment is not a completed result.

| Campaign role | Executed matrix | Interpretation |
| --- | --- | --- |
| Original comparison | 3 cases × 2 seeds × 3 methods = 18 pairs | Preserved human-reviewed input cohort |
| Requested-step sensitivity | Two separate 12-pair campaigns, steps .0005 and .00025 | Same original cases/seeds; trust cap .001; observed backward variability qualifies strength attribution |
| Added recorded windows | 7 windows × 2 seeds × 3 methods = 42 pairs | Validated recorded references; overlapping episodes/setup labels do not create independent scenes |
| Initial-only exploration | 5 snapshots × 1 seed × 3 methods = 15 pairs | One shared setup label; opposite native-x commands; no recorded future targets or factual quality scores |
| Same-setting repeat | 3 original cases × 2 seeds × 3 methods = 18 pairs | Technical repeat with original method order; not new cases or a full variance estimate |
| Post-hoc schedule ablation | 3 original cases × 2 seeds × 3 methods = 18 pairs | Original method order, including M0 controls; correction steps 30 and 40 |

Added-window and snapshot input reviews are assistant reviews, not additional
human annotations. Anonymous output reviews also remain explicitly assistant
inspection and preserve unresolved flags as null. Source-eligibility and action
labels must match the archived source, anonymous task, and finalized review.

For each completed added campaign, save separate validation, analysis, and
crosscheck files; never point the evaluator at a parent holding overlapping
campaigns. For example:

```bash
python scripts/validate_pilot_artifacts.py --run CAMPAIGN_DIRECTORY --decode-videos > CAMPAIGN_VALIDATION.json
python scripts/evaluate_pilot.py --runs CAMPAIGN_DIRECTORY --output CAMPAIGN_ANALYSIS_DIRECTORY
python scripts/pilot_figures.py --summary CAMPAIGN_ANALYSIS_DIRECTORY/summary.json --output CAMPAIGN_ANALYSIS_DIRECTORY/figures
python scripts/crosscheck_pilot_metrics.py --summary CAMPAIGN_ANALYSIS_DIRECTORY/summary.json --validation CAMPAIGN_VALIDATION.json --output CAMPAIGN_METRIC_CROSSCHECK.json
python scripts/campaign_summary_table.py --manifest reports/milestone2/case_atlas/campaigns.json --output docs/environment/campaign_comparison
```

The compact campaign table reports M2-minus-Anchor contrasts separately for each
campaign, with case/seed, case-window, and declared-scene direction counts in its
JSON. It never reports a pooled effect over repeated campaigns. Positive locality
deltas are worse; outside-mask change has no action-accuracy interpretation.

All seven scientific campaigns completed: 135 method pairs across 15 distinct
case windows or initial conditions, with 810 camera-video files (two branches ×
three views per pair). These are artifact counts, not independent sample counts.
`docs/environment/all_campaign_metric_crosschecks.json` indexes independent
future-slot RGB metric recomputation for all 135 pairs and factual MSE/PSNR/SSIM
for the 120 eligible pairs. The 15 initial-only pairs retain unavailable factual
scores. This arithmetic check does not independently recompute runtime, memory,
bootstrap uncertainty, or action correctness. The earlier baseline L1-only
crosscheck remains preserved.

The first recorded-expansion attempt,
`results/milestone2/pilot_9d82e52831bacca0332e` (Slurm 3229378), failed during input
preparation with zero saved pairs. Its failure and resource use remain logged;
it contributes no pair outcomes. The corrected retry uses a separate run and
source snapshot. The initial expanded CPU proof is preserved in
`docs/environment/expanded_cpu_validation.json`. The final refresh after the
submission-safety fix is `docs/environment/expanded_final_cpu_validation.json`:
192 tests passed (50 unit and 142 integration), with no failures, errors, or
skips. Both preserve the baseline CPU evidence and archived baseline report.
