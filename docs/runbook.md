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
