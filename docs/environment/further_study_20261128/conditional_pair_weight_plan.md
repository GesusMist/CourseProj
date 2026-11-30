# Conditional strict pairing-weight study — proposed, not executed

Proceed only after the controlled precision diagnostic, the strict full-rollout
sentinel, its fresh-process repetition, and the active zero-pair control pass
independent artifact/provenance checks. A failed or incomplete control stops the
transition. Decide and freeze the numerical formulation before outcome tuning;
do not treat deterministic execution as proof of accurate gradients.

## Minimal matrix

Use the original three development windows (`official_899_start8`,
`official_1799_start23`, `official_18599_start14`) and seeds 0 and 1. Reuse the six
exact cached inputs from `pilot_a7a01624017344a5e44d`, including conditioning,
repeated initial history, noise, requested/effective actions, initial images and
fixed masks. Preserve each window's originally selected camera. No new inputs,
mask changes, calibration claims or held-out data.

| Separately versioned campaign | Methods | Anchor weight | Pair weight | Pairs |
|---|---|---:|---:|---:|
| Strict baseline | M0, B_anchor, M2 | 1 for guided methods | 1 for M2 | 18 |
| Active zero-pair | M2 | 1 | 0 | 6 |
| Relative-pair-quarter | M2 | 1 | 0.25 | 6 |

M0 has no active guidance; B_anchor overrides the pair weight to zero. All
campaigns retain the same 50-step Euler schedule, correction steps 30/40/45,
step_size=trust_ratio=0.001, exact_current_step implementation, neutral text,
sequence-safe decoder, strict backend flags and frozen BF16 models. The choice
to retain that numerical formulation is conditional on the precision review.

These 30 pairs produce 60 branches and 180 display-camera videos. There are
three development windows and six case/seed identities, not 30 independent
examples. Baseline order is the historical case order, then seeds 0/1, then
M0/B_anchor/M2; M2-only campaigns use the same case/seed order. Do not reuse old
default-backend outputs as strict controls. Recompute all strict baseline arms
under the same newly frozen executable source as the two M2-only campaigns.

Run and audit the baseline, then the active zero-pair campaign, then the quarter
campaign. Require each zero-pair M2 result to reproduce its baseline B_anchor
arrays, gradient evidence and scientific correction records exactly. Ignore only
method labels and runtime fields when appropriate; preserve settings, sigma,
action, solver, loss and correction-bound comparisons. A discrepancy triggers
investigation rather than a relaxed retrospective tolerance.

## Evidence and interpretation

Primary: paired M2 minus B_anchor masked background drift, reported separately
for pairing weights 0.25 and 1, with results for every case/seed. Secondary:
between-branch disagreement, factual replay image diagnostics, actual losses
before/after correction, realized update RMS/backoffs, and visible failures.
Retain M0 as the common unguided reference. Report case-level summaries across
seeds descriptively; statistical independence of physical scenes is unverified.

This is a small exploratory numerical-method comparison. A successful gate only
supports executing it reproducibly. It does not establish action accuracy,
causal counterfactual correctness, generalization, or a final selected method.
Motion measurement remains a separate unresolved dependency.

## Cached-input validation and required software extension

The proposed immutable manifest is
`/tmp/cs689_strict_matrix_cache_manifest_20261128.json` (six entries), with a
separate CPU audit at `/tmp/cs689_strict_matrix_cache_audit_20261128.json`.
It pins the original run record, cohort, each input archive/provenance record,
selected view, and the five matched-input hashes.

Existing `verify_inputs` checks cached file hashes; native shapes; finite data;
recorded frame indices; exact original uint8-to-float references and initial
slot; the fixed mask; six repeated initial-history slots; replay/hold semantics;
noncollapsed effective actions; and recomputed conditioning/history/noise/action
hashes. The real six-input CPU audit exercises those checks. At GPU startup,
also require exact BF16 round-trip of cached model inputs and recompute the
native action normalization exactly, as the strict sentinel already does.

The current strict runner deliberately permits only one case/seed and three
control roles. After the active jobs finish and source freeze is lifted, the
smallest extension would add an explicitly versioned matrix policy while
preserving the existing sentinel policy:

- Replace single-item planning under the new policy with a pinned six-entry
  cache manifest; reject extra/missing/duplicate identities, altered hashes or
  cameras, undeclared methods/weights and nondevelopment input roles.
- Parameterize cached loading by the already validated unit's input/provenance
  hashes; preserve byte-exact archive copies and all current no-encoding,
  no-resampling, BF16 round-trip and action checks.
- Iterate the six units, archive every selected mask and the manifest, and
  retain source/configuration/manifest immutability and bounded cleanup checks.
- Add three versioned configs and dispatch/resource-policy support in the safe
  submitter. Keep scientific settings common and output directories distinct.
- Add focused tests for manifest tampering, identity/method completeness and
  cross-campaign active-zero-pair comparisons. The existing artifact format and
  `validate_pilot_artifacts` already support M2-only campaigns; no sampler math or
  method-ID expansion is needed.

This is a small runner/validation extension, not a new sampling implementation.
Do not modify the current frozen source during its allocations. No proposed
matrix configuration or submission has been created by this planning task.

## Runtime and reservation estimate

Historical pair computation for the six identities totals 101.79 seconds for
M0, 129.67 seconds for B_anchor, and 119.54 seconds for M2: 351.00 seconds for the
18-pair baseline. These are default-backend measurements, not strict-runtime
guarantees, and exclude model startup. One observed strict startup took 352.51
seconds; cache-dependent loading varied substantially between processes.

Re-estimate using the newly completed strict sentinel before submitting the
matrix. A provisional ceiling is one thirty-minute allocation per campaign,
with a 1,500-second soft deadline and ninety-second cleanup reserve. Three such
reservations total 1.5 GPU-hours / at most 202.5 SU at the currently checked
135-SU/hour A100/4-CPU/24-GiB rate. Recheck that exact resource rate, live account
balance and cumulative reservations; retain every earlier reservation and failed
attempt. Do not assume the user's broader SU authorization bypasses the
configured bounded cap or automatically authorizes the final holdout.
