# Project handoff and retirement

Updated December 13, 2026. The repository is retired from active work at the
owner's request. This file records the completed work, final deliverables, and
how to recover the project. No further experiments are scheduled.

## Project and completed work

The project studies training-free background-locality guidance for a frozen
Ctrl-World video model. The implementation compares native sampling,
independent anchoring to the observed image, and full or reduced paired
consistency guidance across different action branches.

Completed work includes the frozen model adapter, sequence-safe video decoding,
current-step guidance derivatives, bounded latent updates, matched inputs and
random streams, strict numerical controls, and continuation with separate
histories for each action branch. Experiment outputs and independent analysis
records preserve the measured behavior and its numerical limitations.

The final findings are deliberately narrow: independent anchoring gives lower
observed-background error than pairing in the reported comparisons. Longer
continuations show a tradeoff in which pairing can reduce branch disagreement
while increasing background error. Better agreement between branches does not
establish better robot-action accuracy. No held-out generalization, physical
causal effect, or calibrated action-response improvement was established.

The final report was revised to focus on the main comparisons and longer
continuations. Figure and table captions now describe their contents, metrics,
units, and comparisons. A separate code-only submission was prepared with setup
and usage instructions; its README focuses on the environment, input formats,
and commands for using the implementation.

## Final deliverables

| Deliverable | Repository path |
|---|---|
| Final report PDF | `reports/final_20261206/main.pdf` |
| Report source and build instructions | `reports/final_20261206/` |
| Code-only submission ZIP | `artifacts/CS689Zhengzhong_code_only_20261208.zip` |
| Code-only setup and usage README | `submission/README.md` |
| Fresh-run entrypoint | `submission/reproduce.py` |
| Model-download helper and pinned references | `submission/fetch_dependencies.py`, `submission/dependencies.json` |
| Code-only packaging and verification | `submission/package_code.py` |
| Delivery verification record | `docs/final_submission/code_only_validation_20261208.json` |

The report is eight pages. Its SHA-256 is
`508e31fdea67ef6eb95c66de9ae0363f36e9befb7f52f077f1955fc4cbf378d4`.

The code-only ZIP is 326,218 bytes. Its SHA-256 is
`46b551e1f64177bdf5c18a28011a27c10e266e8b47319ef680cac147f560adc4`.
It contains source, public configuration, dependency definitions, tests, and the
README. It excludes datasets, masks, model weights, checkpoints, reports,
results, intermediate outputs, logs, and installed environments.

Use that code-only ZIP for the source-code deliverable. The whole-repository ZIP
described below is a recovery archive and also contains generated project files.

## Validation and remaining limits

The code-only archive passed all 60 data-free CPU tests from a fresh extraction,
plus independent checks of its allowed contents and required source files.
The report passed its build, numerical-consistency, and assistant layout checks.
The final original experiment/runtime source digest remains
`2e2d19b38351085af0016afdc62400c95bc877c857a0d36b31fbd9b91f658715`.

The standalone reproduction entrypoint regenerates its inputs and computes the
primary locality metrics. Its GPU execution was not rerun for the source-only
packaging task. Fresh executions can differ from cached original runs because
of input masks and numerical environment. Supplementary historical measurements
remain in the original evidence records.

Author review and any course-portal submission are outside the completed
repository work; no portal submission is claimed. The GitHub commit and push
requested with this handoff concern repository documentation only.

## Repository and recovery

GitHub repository: https://github.com/GesusMist/CourseProj

Branch: `main`. The last implementation commit before this handoff is
`98747441db6dfe4a240e6d18b44628e080d1a912`.

Working folder: `/home/shig/CS689Zhengzhong`.

Retirement archive destination:
`/scratch/user/shig/CS689Zhengzhong_archive_20261213.zip`.

The retirement archive is created after committing and pushing this file. It
includes the whole project folder, including hidden Git history, local files,
reports, prior bundles, and generated outputs. The `results` link and linked
files under `artifacts/` are materialized in the ZIP so their contents can be
restored without relying on those original links. The source folder and linked
scratch data are retained; only the new ZIP is placed at the scratch destination.

The original linked results directory is
`/scratch/user/shig/cs689_causal_guidance/results`; linked older bundles live
under `/scratch/user/shig/cs689_causal_guidance/exports`.
Original link map (materialized in the recovery ZIP):

| Repository path | Original target |
|---|---|
| `artifacts/CS689Zhengzhong_20261128.json` | `/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_20261128.json` |
| `artifacts/CS689Zhengzhong_20261128.zip` | `/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_20261128.zip` |
| `artifacts/CS689Zhengzhong_20261128.zip.sha256` | `/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_20261128.zip.sha256` |
| `artifacts/CS689Zhengzhong_further_study_20261128.zip` | `/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_further_study_20261128.zip` |
| `artifacts/CS689Zhengzhong_research_update_20261129.zip` | `/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_research_update_20261129.zip` |
| `artifacts/CS689Zhengzhong_study_update_20261128.zip` | `/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_study_update_20261128.zip` |
| `results` | `/scratch/user/shig/cs689_causal_guidance/results` |

Model assets and the installed environment live outside the project folder,
under `/scratch/user/shig/cs689_causal_guidance/assets` and
`/scratch/user/shig/cs689_causal_guidance/env`; they are not copied into the
retirement archive. Follow `submission/README.md` to install dependencies and
obtain external model/data inputs when needed.

To recover the folder, extract the retirement ZIP into a new location with
enough space. The top-level directory is `CS689Zhengzhong/`, with its `.git`
history intact. Materialized links restore as ordinary files or directories.
Original execution records can contain absolute paths; do not rewrite their
stored hashes or treat them as portable commands. Use the standalone entrypoint
for a fresh run. Earlier chronology and detailed evidence remain in `STATUS.md`,
`docs/decisions.md`, and the dated records already present in this archive.
