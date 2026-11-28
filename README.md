# Training-Free Causal Guidance for Action-Conditioned Video Diffusion Models

Shi Gu · CSCE 689 · Fall 2026. The project briefs are `codex_verified.md` and
`codex_audit.md`. [STATUS.md](STATUS.md) records current verification and scope.
Phase 2 studies inference-time locality guidance for frozen Ctrl-World; the final
holdout remains unused.

The GitHub checkout contains source, configurations, documentation, annotations,
and compact report assets. Large archive bundles, the generated case atlas, and
report build previews remain local and are excluded from Git. Links to those
files below require the original workspace or the corresponding project bundle.

Download the verified [November 28 project ZIP](artifacts/CS689Zhengzhong_20261128.zip)
(3.41 GB), containing source, reports and all saved experiment outputs before
today's continuation. Model weights and the installed environment are external.
The [November 28 protocol](docs/study_continuation_20261128.md) records the user's
new compute authorization and the longer strict reproducibility retry.

The [November 27 continuation](docs/study_continuation_20261127.md) investigates
guidance repeatability and competing correction directions. Read the
[new findings and next experiment](docs/continuation_findings_20261127.md),
[updated research notes](docs/research_update_20261127.md) and
[motion-measurement plan](docs/motion_measurement_plan.md); live results are in
`STATUS.md`. The historical report below remains preserved.

Start with the [revised CVPR Milestone 2 report](reports/milestone2/main.pdf),
[eight-page presentation cases](reports/milestone2/case_atlas/presentation_cases.pdf),
[interactive local atlas](reports/milestone2/case_atlas/index.html), or
[complete casebook](reports/milestone2/case_atlas/casebook.pdf).
The atlas folder is self-contained; keep its assets beside index.html.
[Findings](reports/milestone2/findings.md) and the
[campaign table](docs/environment/campaign_comparison/campaign_comparison.json)
retain the full evidence and limitations.

Seven separate campaigns contain 135 paired runs across 15 development inputs:
ten recorded windows and five provided initial layouts. Strength trials,
technical repeats and schedule trials reuse cases and are not independent scenes.
Unguided M0, independent anchoring B_anchor, and anchoring plus paired locality M2
share cached observations, actions, initial noise and masks within a case/seed.
All methods use the same sequence-safe decoding. Small external-view masks apply
only to future slots 1–4; all three camera views are saved for presentation.

At the original schedule, pairing adds a drift penalty relative to anchoring.
Added cases and the late-step trial show mixed disagreement–drift tradeoffs.
Unguided repeats match exactly; guided outputs vary numerically. These results do
not establish calibrated action accuracy, physical-site generalization or human
quality ratings. Published initial layouts have no validated factual future.
The original 12 human input reviews are preserved; additional input judgments and
all current output reviews are explicitly assistant-derived.

The preserved November 1 validation passed 192 tests. All 135 comparison pairs have strict
artifact validation and independent image-metric checks; 810 camera-video files
decode. Through that milestone, allocated GPU use was 9,210 seconds (2.558333 hours),
including failed attempts. The November 27 continuation passes 218 tests; its
separate diagnostics and accounting are recorded in `STATUS.md`.
See the [historical verification record](docs/environment/expanded_final_cpu_validation.json),
[accounting](docs/environment/job_accounting.json), and [archive instructions](artifacts/README.md).
The baseline and October 31 progress archives remain immutable.

Source, configurations and reports live here. Model assets, the isolated environment
and working runs live at `$SCRATCH/cs689_causal_guidance`; scratch is not a durable backup.

```bash
cd /home/shig/CS689Zhengzhong
export REPO_ROOT="$PWD"
source scripts/env_paths.sh
source scripts/activate_env.sh
python -m unittest discover -s tests/unit -v
python -m unittest discover -s tests/integration -v
python scripts/collect_evidence.py
bash reports/milestone2/reproduce_report.sh
```

Evaluation and comparison commands are documented in
[docs/pilot_evaluation.md](docs/pilot_evaluation.md); fresh setup and recovery are in
[docs/runbook.md](docs/runbook.md). Inference needs a Slurm allocation. Submission
checks phase, development-only inputs, the real guidance gate, project concurrency
and the configured cumulative GPU reservation cap (initially ten hours following
the November 28 authorization). Ambiguous scheduler responses
are journaled and must be reconciled before another submission; they never trigger
an automatic retry. Reading the report or atlas requires no model inference.

The report remains subject to the author's review against actual course requirements.
