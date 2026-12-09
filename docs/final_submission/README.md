# Source and evidence delivery

This document describes the working source and how to prepare a reviewer package.
The final report is prepared separately under `reports/final_20261206/`. The
November 1 report under `reports/milestone2/` remains a historical snapshot.
Creating an archive does not submit coursework or upload files.

The latest source/report archive is
`CS689Zhengzhong_source_20261208_table_captions.zip`. It includes revised figure and table
captions describing the displayed content. The report covers the current
short study and two-case long-video study. Earlier source archives remain
preserved; `CS689Zhengzhong_native_evidence_20261206.zip` remains the optional
native-data companion. The caption refresh receipt is
`table_caption_revision_20261208.json`; the preceding report-scope refresh is documented
in `report_refresh_20261208.md`.

## What the source ZIP contains

The source packager reads the current working tree, including files not yet
committed to Git. It includes project code, tests, configuration templates,
protocols, masks and annotation provenance, small scientific records, and report
sources/assets. Git history is not needed to create or use the package.

It excludes private local configuration, credential filenames, model weights,
environments, caches, native result arrays outside `annotations/`, videos, nested
archives, old report copies, historical gallery images, and build previews.
Every exclusion is recorded in `PACKAGE_MANIFEST.json`. Required figures for the
final report must therefore be real files under its own `figures/` directory;
do not link them to excluded galleries or external scratch paths.
The December 8 report verifies its own `evidence_selection.json`, containing the
CSV/PDF inputs it actually uses. Its source archive needs no PNG exception. The
older source wrapper and selection remain available for the December 6 package.

This is a source and report package, not a full numerical reproduction backup.
Saved summaries establish what was reported. Recomputing native metrics and
independent run audits additionally requires their saved arrays, masks, inputs,
and immutable execution records. Some historical README links target separately
distributed archives or results; they are not included merely because a document
links to them. The installed model and environment are always external.

## Prepare and verify the package

Use Python 3.11 or later. These commands use only the standard library and do not
run model code, install dependencies, submit jobs, or alter source files:

```bash
python -B scripts/package_final_submission.py \
  --include-manifest docs/final_submission/source_additions_20261208.json \
  --external-root results=/absolute/path/to/project/results --list
python -B scripts/package_final_submission.py \
  --include-manifest docs/final_submission/source_additions_20261208.json \
  --external-root results=/absolute/path/to/project/results \
  --output /path/to/delivery/CS689Zhengzhong_source_20261208_table_captions.zip
python -B scripts/package_final_submission.py \
  --verify /path/to/delivery/CS689Zhengzhong_source_20261208_table_captions.zip
```

An existing ZIP, partial ZIP, or sidecar is never overwritten. The adjacent
`.integrity.json` and `.sha256` files identify the complete archive and its stable
manifest. The builder verifies every ZIP member, rejects unsafe paths and
symlink entries, and checks that inputs did not change during packaging. The
manifest uses sorted paths and fixed ZIP timestamps, so identical selected bytes
produce identical hashes. Build only after code, report, and evidence edits stop.

`source_additions_20261208.json` explicitly adds the small analysis scripts,
CSV/JSON tables, workbooks, and upstream attribution otherwise outside the
automatic source directories. Its 47 files total 5,846,641 bytes. This preserves
the final analysis's summary inputs without copying the full `results/` tree.
When `results/` is an ordinary directory in an extracted package, omit
`--external-root`; that option is needed only for the original workspace symlink.

The default limits are 64 MiB per file and 512 MiB in total. An oversized input
causes a clear failure instead of silently dropping it. Inspect the selection
before changing limits. Build large evidence packages directly into adequate
project storage; copying all historical runs into the home directory can exhaust
its byte and file quotas.

## Optional numerical evidence ZIP

Evidence packaging never discovers all result directories automatically. Supply
an explicit list of regular files in a JSON manifest, for example:

```json
{"files": ["results/milestone2/RUN_ID/run.json", "results/milestone2/RUN_ID/CASE/METHOD/arrays.npz"]}
```

Replace those illustrative paths with exact verified files; actual run layouts
differ. Include each audit's complete input closure: cached inputs and references,
raw/generated arrays, relevant gradient arrays, configuration, masks, and per-run
metadata. The generic packager deliberately excludes nested archives. The final
delivery uses `docs/final_submission/build_native_evidence.py`, a narrow wrapper
that additionally permits explicitly pinned `source_snapshot.tar.gz` files.
It verifies safe regular-member paths and content hashes, rejects private/model
files and strong secret signatures, and never extracts or executes snapshots.
Some older adjacent source manifests cover only a subset of archived files;
`source_snapshot_inventory_20261206.json` pins their complete inventories,
including the extra safe shell/config files. All other nested archives remain
prohibited. A small selection is insufficient to claim every audit is reproducible.

`native_evidence_selection_20261206.json` is the finalized selection: 981 files,
2,466,297,997 input bytes, including five exact source snapshots. It contains all
42 current short-study native pairs, the complete saved new-short and two-case
long-video audit inputs, all final bridge audit inputs and outputs, and the frozen
derived scientific outputs. Every selected file is size/SHA pinned and rechecked
during packaging. The earlier `.draft.json` is retained as an explicitly incomplete
pre-bridge selection and must not be used for the final delivery.

If `results/` is a symlink, authorize its exact resolved directory explicitly:

```bash
python -B docs/final_submission/build_native_evidence.py \
  --include-manifest docs/final_submission/native_evidence_selection_20261206.json \
  --external-root results=/absolute/path/to/project/results \
  --output /path/to/delivery/CS689Zhengzhong_native_evidence_20261206.zip
python -B docs/final_submission/build_native_evidence.py \
  --verify /path/to/delivery/CS689Zhengzhong_native_evidence_20261206.zip
```

The wrapper requires a finalized selection with `status: "ready"` and one
`file_records` entry containing the expected byte size and SHA256 for every path.
`--list` can validate a draft without building an archive. The numerical package
limit is 4 GiB total and 256 MiB per file; limits never discover extra files.
Independent verification checks the ZIP and every included snapshot member.
The preserved numerical evidence destination on FASTER is
`/scratch/user/shig/cs689_causal_guidance/exports/final_20261206/`.
The new source/report delivery uses
`/scratch/user/shig/cs689_causal_guidance/exports/final_20261208/`.

The external-root option must match the workspace link and cannot authorize
parent traversal, nested symlinks, private config, or model weights. The same
explicit selection mechanism can add small analysis scripts/CSV/JSON/workbooks
under `results/analysis/` to a source ZIP; source-mode array/video exclusions still
apply. Preserve the `CS689Zhengzhong/` archive root when combining source and
evidence in a fresh directory. Never extract over the original research workspace.

Both ZIPs use the same project root. Use the checked extraction helper to preserve
their two package manifests/readmes under `SOURCE_` and `NATIVE_EVIDENCE_` prefixes
and reject any conflicting shared file before writing:

```bash
python -B docs/final_submission/extract_delivery.py \
  --source /path/to/delivery/CS689Zhengzhong_source_20261208.zip \
  --evidence /path/to/delivery/CS689Zhengzhong_native_evidence_20261206.zip \
  --destination /path/to/new-review-directory
cd /path/to/new-review-directory/CS689Zhengzhong
```

The destination must not exist. Identical shared scientific files are checked
and copied once; metadata is preserved separately. Each member is rehashed as it
is extracted. A failed extraction is retained for inspection and never reused as
a fresh destination. The helper can also accept just one of the two archives.
It is available in the source ZIP; bootstrap it by first extracting that ZIP to
a separate temporary directory if the project source is not already available.

## Environment and software checks

The project requires Python 3.11+. `pyproject.toml` deliberately lists only the
small core dependencies; installing it alone does not provide the complete test,
model, or plotting environment. The executed environment is documented in
`docs/environment/requirements.lock.txt`; the setup commands are in
`slurm/setup.sbatch`. Core recorded versions include PyTorch 2.7.1+cu126,
torchvision 0.22.1+cu126, Diffusers 0.34.0, Transformers 4.48.1, NumPy 1.26.4,
and PyYAML 6.0.2. The lock also records Matplotlib and Pillow used for figures.

The historical spreadsheet exporters additionally used `openpyxl==3.1.5`, which
is not in that lock; their dated scripts refer to a temporary dependency directory.
Rebuilding those optional workbooks requires installing that extra dependency
and explicitly adapting their historical path assumptions.

On FASTER, use the existing project environment without reinstalling it:

```bash
export REPO_ROOT="$PWD"
source scripts/env_paths.sh
source scripts/activate_env.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WANDB_MODE=disabled SWANLAB_MODE=disabled
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -B -m unittest discover -s tests/unit -v
python -B -m unittest discover -s tests/integration -v
```

The full commands above assume the pinned external Ctrl-World Git checkout and
its official example data are installed. A source ZIP contains no `.git` metadata
or complete upstream checkout. For software validation from that package, use:

```bash
PYTHONPATH="$PWD/src" python -B docs/final_submission/validate_portable.py
```

This runs the same discovered CPU suites with three explicitly reported
upstream-only exclusions. Two are in `test_candidates.CandidateInventory`:
`test_official_records_preserve_unknowns_and_exclude_current_slot` and
`test_candidate_serialization_is_deterministic_and_strict_json`. Those tests call
`git rev-parse` on the genuine pinned upstream checkout and read four annotations
plus twelve materialized official videos. The temporary-file overwrite test in
the same class still runs. The third is
`test_expanded_inputs.ExpandedInputTests.test_real_prepared_cohorts_preserve_scope_and_sources`:
its final no-overwrite assertion calls a preparer that checks the genuine upstream
Git revision and source metadata before checking existing output directories.
Its bundled-cohort checks succeeded during the first extracted-source attempt,
but the complete test needs the upstream checkout. `--with-upstream` enables all checks when those assets
are installed; `--list` only discovers and lists tests. The helper neither mocks
Git metadata nor reports excluded tests as passes.

For another Linux workstation, create an isolated Python 3.11 environment and
adapt the pinned installation commands from `slurm/setup.sbatch`; module names,
WebProxy, Slurm, and allocation IDs are FASTER-specific. Use `PYTHONPATH="$PWD/src"`
when running from source. Do not copy the original environment directory or
silently upgrade its numerical stack. The Decord metadata repair is documented
in `scripts/repair_decord_metadata.py`; inspect its exact wheel preconditions.

The final pre-experiment validation passed all 307 CPU tests: 138 unit and 169
integration, without exclusions. Its record and logs are under
`docs/environment/final_wrapup_20261206/cpu_validation/`; the production source
digest was unchanged at
`2e2d19b38351085af0016afdc62400c95bc877c857a0d36b31fbd9b91f658715`.
The portable helper was added afterward outside production `src/` and `scripts/`.
Its first fresh source-ZIP run passed 138 unit tests and exposed the third
upstream dependency above; the helper now explicitly excludes all three. Final
extracted-package validation is recorded beside the ZIP, separately from that
preserved initial attempt. The package-specific
tests run without model imports:

```bash
python -B -m unittest discover -s tests/unit -p test_submission_package.py -v
```

## Data, model assets, and historical paths

`scripts/fetch_upstream.sh` pins Ctrl-World revision
`99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`. Retain its license and obtain the
required official example data. Its checkout skips automatic Git LFS smudging;
verify that any required large files are actual content rather than LFS pointers.
`scripts/fetch_assets.py` and the pinned Hugging Face metadata under
`docs/environment/` specify the twenty model/config/license files. Their recorded
checksums are in `manifests/assets.jsonl`; model weights are not in this package.
Large asset downloads and checksums on FASTER require the documented CPU allocation.

The latest two-case runner is `scripts/run_user_mask_long_video.py`, with
`configs/milestone2/user_mask_long_video_20261130.yaml` and
`slurm/user_mask_long_video.sbatch`. Its `--plan` option is a CPU provenance/input
check, but it still needs the exact cached arrays, previous-run references, and
source videos. The submitted experiment is complete and duplicate-protected;
do not rerun its submission merely to inspect results. Its independent auditor is
`docs/environment/user_mask_long_video_20261130/verify_run.py` and also needs the
native result files. That dated auditor additionally calls live Slurm `sacct`;
retain its saved successful audit and scheduler record on other systems.

Historical execution records contain original absolute paths, hardware, account
IDs, and source hashes. Preserve those bytes as provenance. Core runners use the
checkout root and `PROJECT_STORAGE`, but some dated analyses and pinned input
plans still refer to original paths. Relocation requires an explicit copied
configuration or a new wrapper; changing historical metadata invalidates its
hashes. A clean reviewer checkout can inspect evidence, run software tests, and
build bundled reports without obtaining model weights; native inference and
full-result audits require the external assets described above.

The preserved full-archive CPU analysis
`docs/environment/final_wrapup_20261206/analyze_evidence.py` and its companion
`verify_bridge.py` map known original repository/results paths to the extraction
root without rewriting historical metadata. They use saved arrays and do not run
model inference. The current report builds directly from its bundled selected
evidence; the optional commands below revalidate the broader December 6 numerical
archive. Run them only in a new extraction combining source and native evidence:

```bash
python -B docs/environment/final_wrapup_20261206/analyze_evidence.py
python -B docs/environment/final_wrapup_20261206/verify_bridge.py \
  --run results/milestone2/final_mask_bridge_20261206_98451ec7410cb095fd68 \
  --expected-source 2e2d19b38351085af0016afdc62400c95bc877c857a0d36b31fbd9b91f658715 \
  --expected-config-sha 760234e1da5b0ad1eef06f0d6b2060e60c6770fe242f1296048dbc76d8f9bbb1
```

This writes refreshed analysis outputs in the extracted copy. It reconstructs
existing short tables from audited summaries and recomputes long metrics from
native arrays; the package also preserves all 42 short native pairs for deeper
reanalysis. The final bridge command must use the completed run and the exact
source/config hashes from its successful independent audit. Preserve the
immutable `source_snapshot.tar.gz` bytes; never extract old snapshots over the
current production source tree.

For that optional full-archive reanalysis, run the analysis first and then the
bridge verifier.
The bridge verifier publishes `derived_outputs_manifest.json` after both audits
pass. Running the analysis again changes derived-figure metadata and audit
timestamps, so rerun the bridge verifier to refresh the full-archive audit.
The December 8 report separately checks its selected output/audit hashes. Build
that report from the intact delivered evidence. Regenerated evidence requires
explicitly reviewing and repinning `reports/final_20261206/evidence_selection.json`
before using it in a report rebuild; the global audit does not update that
report-specific selection. Keep optional reanalysis in a separate extraction.

## Report building

For the final report draft, including regenerated tables from bundled CSVs:

```bash
bash reports/final_20261206/reproduce_report.sh
```

See `reports/final_20261206/README.md` for its provenance checks and author-review
status. For the preserved four-page Milestone 2 report:

```bash
bash reports/milestone2/reproduce_report.sh
```

It needs `pdflatex`, `bibtex`, Python 3, and `pdfinfo`; `pdftoppm` renders previews.
Its FASTER fallback loads `GCC/12.2.0 texlive/20230313`. The official CVPR style
files and their provenance hashes are included. The historical builder enforces
exactly four pages and four Milestone 2 headings; those are not final-report
requirements. The author's final review remains separate from a
successful compile or package-integrity check.
