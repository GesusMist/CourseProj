# Execution runbook

Read STATUS, decisions, blockers, configuration and job/run ledgers before work.
Preserve failed attempts and completed experiments. Phase 2 is development-only;
the final holdout remains unused.

## Reproduce the evidence analysis

From the repository root:

```bash
export REPO_ROOT="$PWD"
source scripts/env_paths.sh
source scripts/activate_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
python scripts/validate_pilot_artifacts.py --run results/milestone2/pilot_a7a01624017344a5e44d --decode-videos
python scripts/evaluate_pilot.py --runs results/milestone2/pilot_a7a01624017344a5e44d --output docs/environment/pilot_analysis
python scripts/pilot_figures.py --summary docs/environment/pilot_analysis/summary.json --output docs/environment/pilot_analysis/figures
python scripts/collect_evidence.py
bash reports/milestone2/reproduce_report.sh
```

These commands analyze existing results without model inference. Figure generation
creates fresh blank review tasks; preserve any completed assistant/human output
review separately before regenerating figures. Never combine smoke and matrix as
independent replicates. The current CPU results are recorded in
`docs/environment/milestone2_cpu_validation.json`; historical counts are not additive.

## Environment and new authorized runs

1. `bash scripts/preflight.sh` records quota, allocation, modules and project jobs.
   On a fresh checkout, `bash scripts/fetch_upstream.sh` obtains pinned official
   source and its small example subset. Preserve the upstream license.
2. Set ignored `configs/local.yaml` from the example using the discovered authorized
   allocation. Setup/assets are CPU jobs through `slurm/setup.sbatch` and
   `slurm/assets.sbatch`; never guess an account or download the whole dataset.
3. Check package lock, `pip check`, setup stamps and asset hashes. The environment
   uses Python3.11.7, torch2.7.1+cu126, torchvision0.22.1, diffusers0.34.0 and
   transformers4.48.1. Exact packages are in the saved requirements lock.
4. Human review import is `python scripts/import_review.py --help`; the existing
   raw input, normalized review, audit and frozen cohort are already saved.
   Do not overwrite a cohort used by completed runs. Revised inputs need a new
   version and an explicit experiment rationale.
5. `python scripts/run_pilot.py --config CONFIG --plan` checks case selection and
   mask hashes. `python scripts/submit_pilot.py --config CONFIG` validates a request;
   `--submit` submits a new authorized experiment. Existing completed runs need no
   resubmission. The helper limits concurrency and conservatively reserves requests
   against the configured Phase2 cap. The user-authorized November28 continuation
   initially raises that cumulative reservation cap from eight to ten GPU-hours;
   earlier reservations remain counted. See the dated budget authorization record.
6. Run a real-model smoke before a changed guidance implementation. Verify with
   `python scripts/check_guidance_gate.py --run SMOKE_DIRECTORY --output GATE_JSON`.
   A passing gate must match the implementation/settings to be used. The current
   smoke/main guidance-file equality was independently checked in
   `docs/environment/pilot_runner_audit.json`.
7. Inspect `squeue`, allocation-level `sacct`, run status and artifact validation.
   Scheduler success is not scientific success. The runner preserves failed/OOM
   records and refuses to overwrite an existing campaign. `--resume` only verifies
   and skips a completed exact-source/config campaign; it does not repair failures.
   An incomplete run needs an inspected, explicitly versioned retry.
8. Refresh accounting after all jobs terminate. Preserve failed setup and transfer
   attempts. Full generation/decode timings exclude output file export; allocation
   time includes initialization and overhead. Fixed method order can bias timings.

No training, policy packages, cloud tracking or global environment changes are used.
Endpoint/action guidance remains disabled until calibration and tracker validation.
No final-phase run should be inferred from completion of this milestone.

## Report and archival

The report builder checks the four headings, citations, claim IDs and overflow,
then writes a manifest and renders every page. Inspect all pages after the final
build. Author review against the actual course policy/template remains outstanding;
building the PDF does not submit coursework.

`python scripts/make_milestone2_snapshot.py --name milestone2_20261101` archives
verified source, reviews, arrays/videos, analyses, report and Slurm evidence in the
home project, independently of scratch. It refuses overwrite, unfinished accounting
or an unverified pilot, and rereads every archived member to verify hashes.
Model weights, environment, upstream checkout, private local allocation config and
old archives are excluded. Archive sidecar metadata records the checksum.

Official operational references checked October31,2026 are recorded in the earlier
snapshot: FASTER batch, Anaconda, WebProxy and AMS accounting documentation. Current
measured allocation time is in `docs/environment/job_accounting.json`; documented
SU rates are not actual billed charges.

## November 28 strict continuation and later review

Read `docs/further_study_findings_20261128.md` for the current study, and
`docs/environment/further_study_20261128/job_accounting.json` for its allocation
costs. The local reservation cap is now fourteen hours under the user's existing
approximately 9,000-SU authorization. Earlier reservations remain counted.
The current model jobs use `scripts/submit_further_study.py`, which checks the
live account balance/rate, cumulative reservations, active jobs, duplicate keys,
and submission-pinned source/configuration. Existing completed campaigns should
not be resubmitted.

The initial controls and the weight matrix deliberately have separate frozen
source snapshots. The weight matrix reuses the original cached inputs, passes an
exact numerical comparison with the earlier sentinel, and keeps sampler/model
code unchanged. Run records and their source archives preserve executed code;
current workspace files alone are not a substitute for those archives.

The new evidence collectors are deliberately separate from the historical
`scripts/collect_evidence.py`. That historical collector rewrites the full ledger
and does not understand fixed-state diagnostic audits. Use the saved dated
accounting and independent auditors for this continuation. For a newly completed
and independently audited job, `record_completed_job.py` in the dated evidence
folder appends its verified record and updates the study-specific accounting.
It does not regenerate unrelated historical entries.

All following audits run on CPU and do not generate model predictions. Activate
the project environment first and use new output paths for a recheck. The stored
audit files remain evidence of the original checks. For the completed precision
experiment:

```bash
python docs/environment/further_study_20261128/verify_precision.py \
  --run results/milestone2/precision_diagnostic_20261128_761e6b2ea535fa0ea477 \
  --output /tmp/cs689_precision_recheck.json
```

For the complete-rollout reproducibility and active zero-pair controls:

```bash
python docs/environment/further_study_20261128/verify_strict_rollouts.py \
  --sentinel results/milestone2/strict_pilot_69ffb77c1783aa0cb137 \
  --repeat results/milestone2/strict_pilot_2a197612988f373dfe65 \
  --zero-pair results/milestone2/strict_pilot_efb282fa943d192ae73d \
  --output /tmp/cs689_strict_controls_recheck.json
```

The complete three-campaign weight study is independently verified. Its saved
final audit supplies every case/seed metric and the two plotted comparisons.
The dated `plot_weight_study.py` and `build_video_review.py` consume that complete
passing audit; they refuse partial study results. The local review page uses
relative video links and requires no network or model environment after extraction.

Recheck the complete matrix, including the sentinel bridge and all six zero-pair
recoveries, without resubmitting model jobs:

```bash
python docs/environment/further_study_20261128/verify_strict_matrix.py \
  --sentinel results/milestone2/strict_pilot_69ffb77c1783aa0cb137 \
  --baseline results/milestone2/strict_pilot_e345fbd3e50a20b3d9c4 \
  --zero results/milestone2/strict_pilot_ae80e85d52b99f4c4b9d \
  --quarter results/milestone2/strict_pilot_d50b0002ee26201b1656 \
  --output /tmp/cs689_weight_matrix_recheck.json
```

For download, extract the original `CS689Zhengzhong_20261128.zip`, then overlay
`CS689Zhengzhong_further_study_20261128.zip` into the same parent directory. Both
use the `CS689Zhengzhong/` root. The new update also includes the earlier strict
November 28 diagnostic supplement, so the old 32 MB update is unnecessary.
Keep the relative `docs/` and `results/` paths intact when opening
`docs/environment/further_study_20261128/video_review.html`. Reading videos and
figures needs no inference or GPU allocation. Absolute execution paths in audit
scripts preserve provenance and must be relocated explicitly in another workspace.


## November 29 research continuation

The completed gradient-mode run is
`gradient_modes_20261129_c4ce4a6de443a721fcea` (job 3287175). Current production
source is pinned by the 255-test record under
`docs/environment/gradient_modes_20261129/cpu_validation/`. No model job is active.
Run the independent CPU auditor in the activated environment, with a new output
path rather than overwriting the stored audit:

```bash
python docs/environment/gradient_modes_20261129/verify_gradient_modes.py \
  --run results/milestone2/gradient_modes_20261129_c4ce4a6de443a721fcea \
  --output /tmp/cs689_gradient_modes_recheck.json
```

The offline mask-sensitivity scripts were executed earlier on source `9eee3268…`,
while the new diagnostic uses `cc6f511e…`. Those offline scripts intentionally
check their original source epoch. Use a separate original-plus-November-28-update
workspace and copy the dated offline evidence/scripts there for an exact recheck;
retain the November 28 archive integrity JSON. Never overwrite current sources to
satisfy an older audit. Native run source snapshots remain authoritative.

The new research ZIP supplements the original full project ZIP and the November
28 further-study update. Extract these in that order into a new parent directory,
then apply the November 29 research update. It contains no completed slide deck.
Reexecution needs the existing pinned environment/model assets; reading the saved
figures, CSVs and findings needs no GPU. The historical generic ledger collector
still must not overwrite the appended diagnostic entries.

## November 30 longer-video pilot

The completed genuine five-second run is
`results/milestone2/long_rollout_20261130_4bafd92baebb9851a5e6`. Source digest
`5a7912fa426739de9c2ca6615b6d5d40dbe44731a9ddc1bdb6c50e4b50dfa642` passed
268 CPU tests. Its `source_snapshot.tar.gz` contains the exact executed code and
configuration. Earlier project archives predate this extension.

Recheck saved artifacts without a model allocation using a fresh output path:

```bash
python -B docs/environment/long_rollout_20261130/verify_long_rollout.py \
  --run results/milestone2/long_rollout_20261130_4bafd92baebb9851a5e6 \
  --output /tmp/cs689_long_rollout_recheck.json
```

Use `scripts/run_long_rollout.py --config configs/milestone2/long_rollout_20261130.yaml
--plan` only for a read-only feasibility/provenance check. A fresh GPU run still
requires its own preflight and versioned submission; the existing exact submission
is complete and duplicate-protected. The final protocol/holdout remains untouched.
The standalone video review is for inspection; it does not contain all native arrays.

## December 6 final report and submission package

The final report lives in `reports/final_20261206/`; the milestone report is an
immutable historical document. Build the final report with:

```bash
bash reports/final_20261206/reproduce_report.sh
```

It generates tables from audited CSVs and checks PDF citations, layout diagnostics,
source hashes, and the original CVPR style. No GPU or weights are needed for this
build. Read `docs/final_submission/README.md` for code/evidence delivery and portable
validation, including the three integration tests that need the genuine pinned
upstream checkout and official videos.

The complete equipped-workspace validation is 307 CPU tests, with logs under
`docs/environment/final_wrapup_20261206/cpu_validation/`. Later package-extraction
checks are recorded separately; they must not be represented as fresh GPU evidence.

The final inference runner is `scripts/run_final_mask_bridge.py` and its frozen
configuration is `configs/final/wrapup_mask_bridge_20261206.yaml`. Its guarded
submission uses at most 30 minutes on one A100, 4 CPUs and 24 GB host memory.
The dated policy permits 15.5 cumulative reserved GPU-hours; older policies retain
their original caps. Do not re-submit the completed experiment to inspect it.
The protocol remains development-only; `protocols/final.yaml` is not frozen.

With the selected native-evidence package restored into a fresh checkout, use the
project environment for CPU reanalysis:

```bash
python -B docs/environment/final_wrapup_20261206/analyze_evidence.py
python -B docs/environment/final_wrapup_20261206/verify_bridge.py \
  --run results/milestone2/final_mask_bridge_20261206_98451ec7410cb095fd68 \
  --expected-source 2e2d19b38351085af0016afdc62400c95bc877c857a0d36b31fbd9b91f658715 \
  --expected-config-sha 760234e1da5b0ad1eef06f0d6b2060e60c6770fe242f1296048dbc76d8f9bbb1
```

Run analyses in a copied delivery tree; they rewrite their dated derived tables
and audit summaries. Exact native inputs, masks and source snapshots stay immutable.
The two-case long-video runner and its historical audit remain separately under
`scripts/run_user_mask_long_video.py` and
`docs/environment/user_mask_long_video_20261130/verify_run.py`; the latter also
expects scheduler access. The final CPU analysis supports portable long-metric
recomputation without live Slurm queries.
