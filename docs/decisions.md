# Implementation decisions

- 2026-11-28 result: strict jobs 3285902 and 3285904 completed; all 82 saved native
  tensors agree across fresh processes on fc024, with unchanged executable source
  and scientific settings. Preserve the successful retry and its replication as
  fixed-state evidence, not additional rollouts or cases. Repeatable gradient
  nonadditivity remains; two CPU reconstructions show that changing final addition
  alone does not resolve it. Prioritize controlled upstream derivative precision
  and repeated full rollouts before the proposed pair-weight matrix. Total new
  allocation use is 585 seconds, approximately 21.94 SU; reservations total nine
  GPU-hours. The requested full ZIP remains the pre-continuation checkpoint;
  distribute today's source/evidence as a separate small ZIP supplement.

- 2026-11-28: the user states approximately 9,000 SU are available and explicitly
  authorizes continuation after first producing a project ZIP. Complete and
  verify that ZIP before any new study change. Live allocation verification
  identifies account 142684264336 with 9,303.45 SU; switch the local configuration
  to that account and initially raise the cumulative reservation cap from eight
  to ten GPU-hours. Preserve the old account's costs and all prior reservations.
  Begin with a versioned thirty-minute strict retry, maximum 67.5 SU, keeping
  identical numerical/scientific settings and adding startup timing records.
  The old ten-minute failure remains a failed loading attempt. If within-process
  strict repetitions agree, test an independent process before a full-rollout
  reproducibility control. Phase 2 and the unused final holdout remain unchanged.

- 2026-11-27 diagnostic follow-up: after job 3285107 preserved variable backward
  results and rejected its optional strict probes, submit separately versioned
  job 3285110 for ten minutes on the same account. Restore the exact pinned
  pre-step-30 latents and set strict numerical prerequisites before CUDA startup.
  Compare forwards across modes; do not attribute any change to a single backend
  setting. First-job actual charge estimate is 20.40 SU; the second reserves at
  most 22.50 SU, together below the originally observed 49.63 SU despite delayed
  account posting. Conservative reservations now total eight GPU-hours. No
  further GPU submission is authorized under that cap. The user delegated the
  frame review; store assistant labels separately and retain all thirty new
  human-review tasks as unreviewed. Unresolved motion supports no method ranking.

- 2026-11-27 continuation: the user authorized further study after the research
  review. Preserve Phase 2 and the unused final holdout. Diagnose fixed-state
  decoder and denoiser derivatives on the original 899/start8 seed-0 cache,
  with anchor/pair decomposition, before additional outcome tuning. Separate
  optional deterministic probes from the original numerical configuration.
  The original project account now has 49.63 SU; live maxconfig gives 135 SU/h
  for one A100, four CPUs and 24 GiB. Submit one 20-minute job (3285107), maximum
  45 SU, with durable acceptance journal and startup source/config checks.
  Cumulative reservations become 7.833333 GPU-hours, within the original cap.
  Prepare thirty independent landmark-review tasks with no invented labels.
  The added research notes preserve the archived report and historical results.

- 2026-11-01 report revision: the user confirmed CVPR formatting and requested
  preservation of the proposal's wording style. Replace the generic article
  layout with unmodified official CVPR 2026 style files pinned to author-kit
  commit `12909ae437f6dbc7435069cfdb4ca44c18e6a02f`, using the proposal's numbered
  final mode and the official `ieeenat_fullname` bibliography style. Restore the
  proposal's abstract, first-person academic voice and research question while
  retaining completed results, negative findings and essential limitations.
  Recheck all ten bibliography entries against primary records and complete
  their publication metadata. Preserve the existing full expanded archive as
  the prior report checkpoint; distribute the revised report source separately.

- 2026-10-31: The user's two selected files are the operative briefs. Keep their
  original names and bytes; `AGENTS.md` points to them instead of duplicating a
  105 KB document as `codex.md`. Work is scoped to this project and its scratch data.
- Default to Phase 2. Do not start the held-out campaign. The proposal PDF, deadline,
  course template and actual Fall 2026 AI policy are unavailable locally.
- FASTER login1 is accessible. Read-only `myproject -l` identifies one active
  default allocation; its value is in ignored `configs/local.yaml`. No unrelated
  jobs were running. Use at most one project GPU and two outstanding project jobs.
- Source is the exact audited Ctrl-World commit, with no upstream edits. Preserve
  original replay denoising and legacy decoder for G0. Decode the same latents
  sequence-safely as a separate diagnostic; do not attribute its changes to guidance.
- Use Anaconda3/2024.02-1's Python 3.11.7 with a dedicated scratch venv. Pin core
  upstream versions; save all transitive resolutions after `pip check`. No existing
  environment or global module configuration is changed. Installation runs on CPU
  compute nodes using the documented WebProxy module.
- Stage only 20 required official model/config/license files (18,905,784,695 bytes)
  plus the upstream example subset. Full-precision SVD files preserve the original
  loader's defaults. No full DROID download or policy dependency installation.
- A native smoke uses one official case (899, start 8), two identical-seed executions
  of its first chunk. Preserve the upstream full initial encoding sequence to retain
  random-draw ordering. This is not a multi-scene paired-action experiment.
- Slot 0 is current time. Only slots 1–4 may enter future metrics. Initial native
  history is repeated initial input, not six distinct observed times. The example
  videos have 5 Hz container timing; physical timestamp mapping remains an audit item.
- Example episode IDs are not physical scene IDs; do not report them as independent
  scenes. Candidate records are kept separate from empty eligible dev/test manifests.
- Implement CPU algebra and schema checks before G0, as authorized by the brief.
  Defer full sampler, tracker and action guidance until their actual dependencies pass.
- Failed runs are preserved and cannot silently overwrite a prior attempt. A retry
  needs an explicit revised config/attempt identifier after job-state inspection.
- The report is an honest working draft. Do not pad absent experiments to reach four
  pages, or mark human review complete. All generated writing/code assistance must
  be disclosed according to the actual course policy when available.

- Environment recovery: setup 3227435 failed at the scratch file-count quota. Removed 13,332 generated .pyc files only from the new project environment, then disabled bytecode generation/compilation. Setup 3227440 exposed an inconsistent Decord WHEEL tag. The official py3-none wheel internally said cp36-cp36m; a real-video decode passed before metadata-only correction. No native code/library bytes were modified. See docs/environment/decord_metadata_repair.json and scripts/repair_decord_metadata.py. Failed jobs remain in the ledger.
- Initialized a local Git repository for change inspection, with no commits or remotes configured.

- Asset staging: job 3227437 was cancelled by this project after the SVD U-Net transfer slowed to about 100 MiB over several minutes. Job 3227443 resumes the same pinned assets/partial file once; verified files are retained and rechecked. This is not a failed model experiment.

- The user supplied projectproposal.pdf during execution; archived its original bytes and matching SHA256 under docs/proposal/. Read both pages and confirmed scope/title/author/backbone/data/methods/fallback. Original citation errors are preserved in the archive and corrected only in new report sources. This resolves the earlier missing-proposal blocker, not the course-policy/deadline questions.

- Native job 3227445 completed with two identical-seed first-chunk repetitions:
  exact latent/uint8 agreement and unchanged frozen state. Legacy versus
  sequence-safe decoder differences are reported only as decoder sensitivity.
- After G0 passed, paired job 3227455 executed six zero-guidance control calls on
  the same cached case. All calls use neutral text; source/task-text changes are
  disclosed. Native/adapter and both branch-order checks have exact latent and
  common-decoder pixel agreement. Reuse of the source case does not create a new
  independent scene. No calibrated action or background score is reported.
- The initially pending 30-minute/64-GB paired request was reduced to
  15 minutes/32 GB based on the native 534-second/12.84-GiB host-RSS profile.
  It completed on an A100 in 698 seconds. The original conservative 0.5 GPU-hour
  reservation is retained; measured total GPU allocation is 0.342222 hours.
  No A40 job was submitted and no unrelated job was modified.
- The full CPU suite now passes 67 distinct tests without skips. Guidance
  integration remains unimplemented: no usable reviewed mask or independent
  measurement validation exists. Twelve observed-input review tasks are prepared
  but remain unreviewed. End Phase 2 at an honest blocked progress snapshot;
  resume with the review task in STATUS, not a held-out campaign.
- After both source snapshots were captured, corrected the pilot planner's stale
  blocker text. It now points to current gates and missing guidance-specific
  evidence instead of claiming native reproduction or all measured cost is absent.
  Sampling logic is unchanged; exact executed source remains in the run archives.
- 2026-11-01: At the user's request, added indented review JSON arrays with editable
  fields first, direct validator support, and a task/image index. Existing template
  and working JSONL files were identical and unreviewed; both are preserved byte for
  byte. The new working copy is annotations/reviewed_tasks.json. No annotations,
  scene identities, review statuses or experiment eligibility were filled in by
  this formatting operation. The October 31 report and snapshot remain historical.

- 2026-11-01 milestone continuation: the user completed all 12 input reviews and
  explicitly clarified the 18599/view1 rectangle. Preserve the raw file and import
  a normalized copy with a 25-item old/new audit. Human statuses and landmark
  values are preserved; source references and JSON shape repairs are disclosed.
- Use the brief's locality-only fallback. Three development cases (899,1799,18599)
  retain user-assigned scene labels without asserting physical-site independence.
  Exclude199 because its native orientation representation crosses the yaw boundary.
  Restrict broad human polygons to small input-only wall/table patches and erode
  two pixels; these are assistant restrictions, not new human certifications.
  Freeze the cohort before model outputs. Do not tune masks against generated or
  recorded future frames. M1/M3 action guidance and calibrated action metrics remain
  disabled pending calibration and tracker validation.
- Implement exact current-latent gradients using staged chain-rule VJPs through the
  frozen denoiser and sequence-safe temporal VAE. Use zero-churn Euler, recompute
  corrected denoiser output, and advance each scheduler once per step. B_anchor is
  the independent anchor ablation; M2 adds pair agreement. Three updates at indices
  30,40,45 use0.001 relative-RMS steps/trust caps; bfloat16 realized deltas are bounded.
- Real smoke job3229193 passed native-loop/zero-strength equality, finite nonzero
  gradients, frozen-state checks and artifact validation. Model guidance code is
  byte-identical in the subsequent18-pair matrix. The main matrix uses distinct
  case/seed-derived noise and cached initial-only stochastic encodings, matched
  across all methods. This preserves matched denoising, not the original upstream
  full-reference encoding RNG order. Both executed source versions are retained.
- Analyze the main matrix separately from the smoke. Primary contrast is matched
  M2 minus B_anchor, averaged over seeds within three declared scene labels. Treat
  any bootstrap descriptively. Replay PSNR/SSIM and outside-mask changes provide
  diagnostic checks, not calibrated action accuracy. Repeated-initial controls
  expose static-video failure. Preserve negative/mixed outcomes without retuning
  this matrix or selecting only favorable scenes.
- Final CPU validation passes121 distinct tests (48unit,73integration), with no
  failures, errors or skips. Earlier67-test and interim counts remain historical.
  Course policy/template/deadline and final author review remain outstanding.
- Final diagnostic trace export adds a tamper/nonmonotonic-accounting test. The
  refreshed integration suite passes74 tests; with the unchanged48 unit tests,
  final CPU validation is122 distinct tests, zero failures/errors/skips.
- Main matrix job3229204 completed all18 pairs/36 multiview branches (108MP4s)
  with unchanged frozen weights. Strict archive/input/output validation and
  independent video decoding pass. All72 branch corrections were applied within
  bounds. Anchor local total loss increases in2/18 steps; M2 increases in10/18.
  At this single setting M2 worsens drift and pair gap versus anchoring in all 6
  matched case/seed units. Preserve this negative result; do not retune or replace
  it with favorable samples. Independent direct NumPy recomputation of both primary
  metrics agrees with the evaluator to floating-point roundoff.
- Final project allocation accounting is2752seconds/0.764444GPU-hours, including
  historical native/paired runs, smoke and matrix. All9 project jobs are terminal;
  failed setup and cancelled transfer history remain in the ledger. The final
  holdout remains unused and the final protocol unfrozen.
- Public CLI evaluation now recognizes both historical smoke configs and current
  locality configs, validates direct campaigns or their parent folder, separates
  smoke from the scientific matrix, and gives per-campaign analysis commands.
  Ledger classification likewise distinguishes model_guidance_smoke from the main
  model_locality_pilot. Two regression tests bring final CPU validation to124
  distinct tests (50unit,74integration), all passing without skips.

- November 1 extended development work: the user authorized four further hours
  after the baseline archive. Keep that archive immutable and add separate
  strength, recorded-window, initial-snapshot and technical-repeat campaigns.
  The planned case coverage is 15 development windows/layouts; setting repeats
  are not additional cases. New inputs are assistant reviewed, not new human labels.
- Recorded expansion job 3229378 stopped before any scientific pair: the native
  normalizer stores percentile bounds as (1, 7), while a validation slice assumed
  (7,). Flatten only the validation view; leave native normalization arithmetic
  and all requested actions unchanged. Ten adapter regressions and all 12 real
  input/encoding/cache preflights passed, with the VAE mocked for the CPU checks.
  Preserve the failed run and submit the explicit versioned retry as job 3229408.
  Its source snapshot was independently verified before releasing analysis edits.
- Strength tests showed backward gradient variability despite matching saved
  inputs, scheduler sigmas, model/numerical-core hashes and initial loss scalars.
  Do not assign an unverified cause. Repeat the original case/seed/method order,
  including M0, and report output differences before interpreting small rankings.
  Backend flags are recorded without changing precision or determinism settings.

- Before the late-step campaign, retain M0 as well as Anchor/M2 so its full case,
  seed and method order matches the baseline. This increases its design from 12
  to 18 pairs without increasing its half-hour reservation. If all runs complete,
  the administrative inventory is 135 pairs, 15 inputs and 810 camera-video files.
- Repeat job 3229428 initially queued behind host-memory reservations despite free
  A100 GPUs. Prior expanded jobs peaked at about 12 GiB RSS. Reduce only the pending
  request from 48 to 24 GiB, retaining four CPUs, A100 type, walltime and scientific
  configuration; it then started on fc026. The same 24 GiB request is explicit in
  the later schedule config. Preserve measured RSS and adjustment commands in
  docs/environment/repeat_resource_adjustment.json and the job manifest.

- All seven comparison campaigns completed and validated: 135 pairs across 15
  distinct inputs, 25 case/seed identities and 49 campaign/case/seed units. Keep
  cohort/settings estimates separate. All 810 camera-video files decode, and
  independent arithmetic checks cover 135 primary-metric pairs plus 120 eligible
  factual image-score pairs; 15 snapshot-only factual scores remain unavailable.
- The same-setting repeat preserves every M0 output byte but guided outputs and
  first-step gradients vary despite matched inputs/core/settings/order. Preserve
  the unresolved numerical cause. Omitting step 45 reduces M2 pair disagreement
  and raises drift under both original and repeat references; report a tradeoff,
  not a general improvement or statistical significance result.
- The final scheduler RPC accepted job 3229519 but returned empty stdout after a
  timeout. Recover its ID from scheduler and verified run evidence without a
  second submission; preserve the original empty-ID record in the recovery audit.
  Harden the helper with a durable pre-RPC journal, numeric-ID validation and
  unresolved-attempt blocking. Ten mocked regressions cover this real failure mode.
- Final full CPU validation passes 192 tests (50 unit, 142 integration) with no
  failures/errors/skips and unchanged source throughout. All 16 project jobs are
  terminal; 11 model campaigns were attempted and 10 completed/validated. Total
  allocated GPU use is 9,210 seconds (2.558333 hours); reservations total 7.5 hours.

- November 28 further-study authorization: the user asked to run further study
  for later review, under the existing approximately 9,000-SU authorization.
  Increase the local cumulative reservation cap from ten to fourteen hours;
  preserve all nine previously reserved hours. Limit each new allocation to
  thirty minutes, one A100, four CPUs and 24 GiB, with live account/rate checks
  and durable scheduler journaling. The current account balance is 9,281.51 SU;
  at most five further reserved hours cost 675 SU at the checked rate.
- Prespecify controlled native-precision derivative partition and four actual
  clone-only local response probes at the original case/seed/step. Reuse exact
  saved cotangents and model state; retain both combined and component first-order
  predictions. Then test complete-rollout strict replication and active zero-pair
  recovery before any pairing-weight exploration. See
  `docs/further_study_protocol_20261128.md`. These remain development-only numerical
  and locality controls, without action-accuracy or final-holdout claims.

- November 28 reliability gates passed: controlled precision job 3285907 passed
  2,322 independent checks; full sentinel 3285909 and independent process 3285911
  agree on all 39 saved arrays and scientific records; active zero-pair 3285913
  reproduces anchoring exactly with 12 applied branch corrections. Retain all
  local loss increases and do not equate deterministic execution with accurate
  derivatives. These controls cover one development case/seed.
- Proceed with the prespecified three-window/two-seed weight study under the same
  native BF16 mathematical formulation and strict backend. Run 18 baseline pairs,
  then 6 active zero-pair controls, then 6 quarter-weight pairs only if the preceding
  audits pass. No sampler/model changes or holdout use. New frozen executable
  source is 9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59;
  all 246 CPU tests pass. This is an exploratory development comparison, not a
  selected final method or action-accuracy claim. Gate evidence is recorded in
  docs/environment/further_study_20261128/weight_study_gate_decision.json.

- November 28 final weight study: all seven further-study allocations and audits
  completed. The 30-pair matrix reuses six case/seed units from three windows;
  zero-pair recovers anchoring exactly in all six. Quarter-weight pairing improves
  both background metrics over weight 1 in every unit, but averages 0.96% more drift
  and 29.54% more disagreement than anchoring. Each metric loses in five of six
  units, with different exceptions; no unit wins both. Do not select a paired
  method as superior or count technical repeats as new scenes.
- Retain anchoring as the working stability baseline and stop broad tuning of the
  existing pairing objective. Prioritize independent robot-motion measurement
  before action–stability claims or a redesigned pairing study. Keep M1/M3 off and
  the final holdout unused. Preserve the historical report and earlier archives.
- Final further-study accounting is 2,454 allocated seconds / 40.9 minutes /
  approximately 92.025 SU, with 12.5 cumulative reserved hours against the local
  14-hour cap. All 246 CPU tests pass; no project job remains active. Package this
  round plus the earlier November 28 strict diagnostics as one verified update
  overlay for the original full project ZIP. No additional GPU work is queued.

- November 29: user clarified the final talk is ten minutes but explicitly requested
  research only. Stop presentation preparation; preserve the unexecuted renderer
  as an unfinished artifact, with no completed slide deck or submission.
- Complete a retrospective fixed-mask sensitivity and edit-locality audit on all
  six strict case/seed units. Freeze original/core1/core3/boundary3 regions before
  new outcomes, retain raw/clamped domains and every unit. Independent arithmetic
  passes; pairing remains worse on means, but quarter-weight individual drift
  rankings depend on region. Do not turn this into physical-mask or action validation.
- Prespecify a native fixed-state comparison of exact_current_step and the existing
  stop_gradient_denoiser approximation at 899/seed 0/step 30. Use saved derivatives
  only after exact fresh-forward gates. Anchor/combined objectives, both branches,
  requested steps 0.001/0.00025 and trust 0.001 give 16 clone probes; recompute 8 joint
  rows from corresponding saved decodes. No new backwards, solver steps or rollout.
  Keep unequal realized magnitudes from BF16 backoff explicit. Positive local results
  would motivate, not establish, a full-rollout benefit or action accuracy.
- Full CPU validation passes 255 tests on source cc6f511e7fe79a84a4ac87ac4da9baeeafe5118218b4ca2120a9816d8b10d16c.
  The guarded helper accepted job 3287175 after live account/rate/resource checks.
  Reserve 0.5 hours within cumulative 13/14 hours, maximum 67.5 SU. Preserve failures and
  require independent artifact verification before recording a successful result.

- November 29 gradient-mode job 3287175 completed and passed 3,350 independent
  checks. Full and detached modes use one fixed state, not new cases: 16 local
  probes plus 8 derived joint rows. Detached mode reduces active loss in 3/8
  single probes versus 5/8 full; it is worse in 6/8 matched comparisons. Smaller
  steps do not guarantee monotonic improvement. Keep all outcomes and unequal
  realized doses; do not promote a new default or claim full-video/action benefits.
- A supplemental verifier percentage comparison mixed recorded FP32 scalars with
  the earlier FP64 reconstruction. Preserve the failed attempt and correction note;
  matching the intended basis fixes the auditor without changing tolerances or model
  results. Four prior native response bridges and all 32 CPU/GPU latent/delta
  identities pass. No additional GPU retry was needed.
- Final November 29 allocation is 420 seconds, approximately 15.75 SU, with 13
  cumulative reserved hours out of 14 and no active jobs. Archive today's research
  only, excluding the unfinished presentation preparation. Any future acceptance
  rule must evaluate actual losses, distinguish anchoring from pair agreement,
  and receive a separate complete-rollout and action-sensitive evaluation.

- November 30: user explicitly requests genuine five-second predictions for visual
  drift inspection. Run one bounded development pilot on existing case 899/start8,
  seed 0, with M0/B_anchor/M2 and six chunks, after 268 passing CPU tests. Add
  optional second-branch condition/history inputs while preserving defaults;
  retain native endpoint-history selection, first-arrival display stitching,
  original masks/references, first-chunk identity gates and a third-chunk active
  zero-pair control. Job 3289237 is submitted; outcomes are pending. Preserve
  the native longer replay's orientation/gripper changes and label the broader
  scope explicitly. New observations are evaluation-only, never continuation
  conditioning. Reserve 0.5 GPU-hour under the existing 14-hour cap and SU budget.

- November 30 completion: job 3289237 passed 3,190 independent checks/360 exact
  array comparisons; all 18 five-second camera videos decode. Three first-chunk
  bridges and the third-chunk active zero-pair control pass exactly. All 78
  corrections are nonzero, with zero skips. Preserve the one-trajectory tradeoff:
  paired guidance has 9.93% more masked drift but 36.68% less pair disagreement
  than anchoring over 24 future slots. No duration-only, action-accuracy or
  generalization claim follows. The allocation used 878 seconds, approximately
  32.925 SU, with 13.5/14 reserved hours and no remaining active project jobs.

- November 30 user mask revision: preserve the returned JSON unchanged and use all
  18 nonempty drawings under the user's explicit instruction, including seven UI
  drafts without fabricating completed-review timestamps. Reuse the two marked
  masks for each of episodes 899, 1799 and 18599 across their other existing windows
  at identical coordinates, yielding 30 masks/15 inputs. Do not erode, register,
  trim, or silently replace user pixels. Keep old masks and prior results immutable.
- Recompute all eligible saved-output background metrics and report them as
  retrospective, post-output exploratory evaluation. Separate source-video
  variability, initial generated appearance discrepancy, and within-video change;
  none establishes action accuracy or an additive correction to the RGB error.
- Continue with a bounded prospective six-unit comparison of anchoring, full and
  quarter pairing using both user camera masks. Freeze the existing two pairing
  strengths, cached observations/actions/noise, deterministic backend and model.
  Require exact native and active-zero controls. The two-camera objective changes
  geometry and camera scope together. Job 3289324 is running under the existing
  fourteen-hour reservation cap; no sampler or final-holdout change is authorized
  by these mask revisions. Source and model checks remain required before results
  can be called completed and validated.

- 2026-11-30 completion: job 3289324 passed independent native verification for20 pairs/120 MP4, including exact M0 and active-zero controls. The18 scientific pairs show full/quarter pairing higher in Dobs than new anchoring across all 6 units. Final scheduler993 seconds recorded once in the experiment ledger; estimated 37.2375 SU. Historical rescoring and new generation remain separately tabulated. Retain new anchoring as the background fidelity reference, without claiming action accuracy or isolated mask-quality causality.

- November30 requested five-second comparison videos: user explicitly requests genuine long predictions for18599/view1 and199/view1, retaining four methods and latest user masks. Prepare one bounded1-hour A100 allocation (maximum135SU at the fresh live rate), within the existing approximately9000SU authorization. Increase the local conservative reservation cap from14to15hours only for this dated policy; preserve old reservations and old policy limits. Use two development windows, seed0, six chunks, independent branch histories, shared per-chunk noise, exact18599 first-chunk bridges and one active-zero continuation control per case. This is new inference, not slowed or repeated playback, and does not consume final holdout.

- November30 genuine long-video completion: job3289561 completed and independently validated all50chunk-pairs/8rollouts/48videos. Deliver two unlabeled25-frame2×2MP4s for18599/view1 and199/view1, seed0/replay, using exact user masks. Preserve the one-second score workbook as a separate experiment. Bothcontinuationzero controls and all18599firstchunkbridges passed;199historicalM0diagnostic actuallymatched aswell. Source/model unchanged. Record2340allocatedseconds/~87.75SU once, total17958GPU-seconds and15/15reservedhours; no further GPU workqueued.

- December 6 final wrap-up: the user requests continued experiments and code/report completion by December 8, with no report length limit and author review. Freeze one missing bridge: the same user masks with the original per-case single guided camera, on three existing inputs and two seeds, comparing anchoring and full pairing. Retain strict numerical settings and all earlier outcomes. Evaluate all outputs on the same two user masks, with selected-camera and spillover summaries. Add no new strength sweep or held-out claim. A dedicated half-hour policy raises cumulative reservations from15to15.5hours under the existing compute authorization; live balance is4357.31SU and no project job is active. Also quantify the existing two-case long videos on CPU. Preserve the historical reports; prepare a separate final draft and reproducible code package for author review.


## 2026-12-06: close the development study with the same-camera bridge

Job 3299968 completed 14 pairs in 666 allocated GPU-seconds. All 307 CPU tests and
3,784 independent bridge checks passed; all 78 corrections applied. Native and
active-zero controls were exact, with inputs, model and source frozen. The new
one-camera study leaves full pairing with 0.3871% higher observed-image error and
2.7867% higher mean disagreement than anchoring. Broader masks and then the second
camera separately lower anchoring error by 0.5436% and 1.2636%, each in all six
units. No additional tuning sweep is warranted for this wrap-up.

CPU-only analysis of two saved long examples passed 641 checks: full pairing raises
observed-image error by 1.3580% while lowering disagreement by 5.8378%; quarter
pairing raises error by 0.4667% while lowering disagreement by 4.4135%. These remain
separate from short-study means. Cumulative actual GPU allocation is 18,624 seconds
(5.173333 hours), with 15.5 conservative reserved hours and no active project jobs.
The full CVPR report states the unvalidated action component, unfrozen holdout,
output-informed mask assumptions and bfloat16 derivative limitations. Deliver
source/report and selected native evidence separately, verify fresh extraction,
and retain author review before course submission.


## 2026-12-08 — Final report scope

The author requested removal of the historical-mask detour from the final report.
The active final draft now covers the current two-camera short study and the two
saved long-rollout examples. Its detour-specific text, figures, tables, claims,
and build dependencies are removed. Retained numerical results are unchanged.
Raw experiment evidence and earlier dated archives remain preserved provenance.
