# December 8 source and report refresh

The active report remains `reports/final_20261206/main.pdf`. Its December 8
revision presents the current short study and two-case long-video study using a
report-specific `evidence_selection.json`. The source/report ZIP is
`CS689Zhengzhong_source_20261208.zip`.

The December 6 ZIPs, numerical evidence, execution records, audits, and source
snapshots remain preserved. The optional numerical companion is still
`CS689Zhengzhong_native_evidence_20261206.zip`; creating a new numerical archive
is unnecessary for a report-only revision.

The December 8 package uses the unchanged generic
`scripts/package_final_submission.py` with
`docs/final_submission/source_additions_20261208.json`. This selection retains
47 small analysis/attribution files, totaling 5,846,641 bytes. Report-specific
CSV/PDF evidence is included automatically. The earlier source wrapper and its
four PNG exceptions remain available for reproducing the older package.

Validation for this refresh checks unchanged production code, tests, packaging
helpers, and dependency definitions against the December 6 source manifest;
verifies every new ZIP member; extracts the package into a fresh directory;
checks its selected report evidence; and rebuilds the report from bundled files.
It also checks that shared files remain compatible with the preserved native ZIP.
Results are recorded in the dated delivery receipts after packaging.
During the fresh extraction check, the old global output manifest, bridge audit
and results, and mask-comparison figure are temporarily held outside the review
project. Rebuilding in that state verifies that the current report does not
depend on those files; every withheld byte is preserved separately.

The December 6 full environment passed all 307 CPU tests. Its fresh source-only
validation passed 304 tests with three explicitly reported upstream-dependent
skips, and its numerical reanalysis passed 641 existing/long checks plus 3,784
bridge checks. Those are dated historical validations, not fresh test runs for
this report revision. Full CPU and native suites need rerunning only if relevant
code, tests, dependencies, or scientific inputs change.

The approved output directory is
`/scratch/user/shig/cs689_causal_guidance/exports/final_20261208/`. The validated
source ZIP and checksum sidecars are also copied to `artifacts/` under the new
December 8 filename. Existing archives are never overwritten.
