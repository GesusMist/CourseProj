# Milestone 2 readiness

Current evidence boundary: **completed `locality_only_pilot`**. Eighteen matrix pairs
are artifact-validated, with a negative result for paired versus independent guidance.
These are the brief's engineering
targets, not additional instructor requirements. Author review remains required.

- [x] **M2-01 Scope/source audit:** archived original proposal and matching checksum;
  title/sole author/backbone/small-data scope retained; verified source register and
  corrected new bibliography. Evidence: `docs/proposal/`, `docs/literature.md`.
- [x] **M2-02 FASTER environment:** isolated pinned environment, verified assets,
  valid allocation, and historical real A100 executions.
- [x] **M2-03 Native reproduction:** run `2bd76594ca8e5b086ea8`; two same-seed
  repetitions agree exactly. Raw and VAE references remain distinct.
- [x] **M2-04 Paired generation:** historical run `ea79c011d7c106f54e63`; matched
  encodings/noise, distinct replay/hold inputs, exact native/adapter and branch-swap
  equality under common decoding. New zero-strength guided-path arrays also match
  M0 exactly in smoke run `pilot_51a013d45ce306eb7205`.
- [x] **M2-05 Measurement readiness, locality-only scope:** all twelve human input
  reviews validate in the audited derived copy; fixed assistant-restricted masks
  cover 1.3–2.2% of selected external views. Source inputs and requested/effective
  actions are traceable. Repeated-frame diagnostic exposes a stability-only failure.
  Calibration/tracker/action error are explicitly unavailable, not treated as zero.
  Evidence: `annotations/validated_review/cohort.json`, `docs/review_ingestion.md`.
- [x] **M2-06 Multi-case baseline investigation:** three cases × two seeds × three
  methods completed: 18 attempted/completed/valid pairs, zero exclusions or failures.
  Historical one-case
  shared/independent-noise control remains separate evidence.
- [x] **M2-07 Working guidance pilot:** real-model smoke passed the recorded gradient,
  frozen-state, bounded-update, solver, and equivalence gate in
  `docs/environment/guidance_gate.json`; the separate main matrix also passed
  `docs/environment/pilot_matrix_validation.json`.
- [x] **M2-08 Independent diagnostics/cost:** factual-replay PSNR/SSIM and
  initial-image outside-mask-change diagnostics are computed; final scheduler
  accounting totals 0.7644 GPU-hours including historical and smoke work.
  Input human reviews do not constitute output-quality
  reviews; human generated-output review remains unavailable.
- [x] **M2-09 Evidence package:** evaluator supplied all-method tables,
  prespecified gallery, diagnostic controls, all attempted-pair records, loss traces,
  and costs in `docs/environment/pilot_analysis/`. Report copies are hash checked.
  `pilot_matrix_validation.json` verifies all 18 pairs, 108 display videos, frozen
  states, and 72 nonzero bounded branch corrections. Runtime-only native/cap checks
  remain distinguished from retained arrays; this gate does not show an efficacy gain.
- [x] **M2-10 Report package:** four required sections, verified actual metrics,
  two figures, comparison table, and references fit four pages. Final build and
  all four rendered-page checks passed; 124 CPU tests pass separately from model
  evidence. Author review remains required separately.

- [ ] **Author approval:** Shi Gu must review the report and actual course rules
  before submission. This is not asserted by assistant checks or input annotations.

No final holdout, M1/M3 action-guided campaign, coursework submission, commit, or
remote push is implied by this checklist.
