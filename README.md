# Training-Free Causal Guidance for Action-Conditioned Video Diffusion Models

Shi Gu · CSCE 689 · Fall 2026. The project briefs are `codex_verified.md` and
`codex_audit.md`. [STATUS.md](STATUS.md) records current verification and scope.
Phase 2 studies inference-time locality guidance for frozen Ctrl-World; the final
holdout remains unused.

The [final CVPR report draft](reports/final_20261206/main.pdf) and
[submission instructions](docs/final_submission/README.md) bring the completed
experiments together for author review. The report covers the current two-camera
short study and two saved five-second continuations. Pairing increases
observed-image background error relative to anchoring in both studies; the longer
continuations show lower cross-branch disagreement. No action-accuracy or held-out
benefit is established. The revised eight-page draft has been rebuilt after the
requested report-scope change; the underlying experiment results are unchanged.

Download the [code-only submission ZIP](artifacts/CS689Zhengzhong_code_only_20261208.zip).
Its [README](submission/README.md) covers dependencies, external inputs, and usage.
The [report build instructions](reports/final_20261206/README.md) remain separate.
A separate native-evidence ZIP is required for full metric/audit recomputation;
its selection and integrity records are documented in the submission folder.
Model weights and the installed environment remain external. Current outcomes,
accounting and limitations are in [STATUS.md](STATUS.md).

The entries below preserve dated historical studies and their original validation
counts. They are not the current submission summary.

The [November 30 user-background study](docs/user_background_study_20261130.md) records the November 30 numerical update. It uses your exact regions across all 15 inputs and adds a completed three-input/two-seed GPU experiment. New two-camera anchoring reduces background error relative to its old version, while full and quarter pairing still increase that error in every tested unit. Earlier small-mask percentages below remain historical. Read the [updated case table](docs/environment/user_background_20261130/historical_case_summary.csv) and [offline figures/video gallery](docs/environment/user_background_20261130/report/index.html). The new run and its controls passed independent verification; current CPU validation is277 tests. No action-accuracy benefit is established. Download the [compact offline results review](artifacts/CS689Zhengzhong_user_background_study_20261130.zip) to inspect the figures, tables and videos on your own computer.

The [November 30 longer-rollout study](docs/long_rollout_study_20261130.md) adds genuine
five-second predictions on one development case/seed. Watch the
[comparison MP4](artifacts/CS689Zhengzhong_5second_comparison_view1_20261130.mp4) or
[download the standalone video review](artifacts/CS689Zhengzhong_5second_review_20261130.zip).
All 268 CPU tests and 3,190 independent checks passed. This longer example shows a
tradeoff: pairing increases masked drift relative to anchoring while reducing
cross-branch disagreement. It does not establish better robot-action accuracy.

The [November 29 study](docs/study_continuation_20261129.md) adds independent mask
sensitivity checks and a real fixed-state comparison of two gradient modes.
Skipping the denoiser derivative does not reliably fix local response at the tested
state; smaller steps can also worsen the objective. The completed job passed
3,350 independent checks, and that source passed 255 CPU tests. No project
job remains active. Download the [research update](artifacts/CS689Zhengzhong_research_update_20261129.zip)
after the original project and November 28 further-study ZIPs below.

The GitHub checkout contains source, configurations, documentation, annotations,
and compact report assets. Large archive bundles, the generated case atlas, and
report build previews remain local and are excluded from Git. Links to those
files below require the original workspace or the corresponding project bundle.

Download the verified [November 28 project ZIP](artifacts/CS689Zhengzhong_20261128.zip)
(3.41 GB), containing source, reports and all saved experiment outputs before
the November 28 continuation. Model weights and the installed environment are external.
The completed [further study](docs/further_study_findings_20261128.md) adds strict
repeatability controls and a three-window/two-seed pairing-weight comparison.
Weaker pairing improves over the original weight but still averages about 1% more
background drift and 30% more pair disagreement than independent anchoring.
That study passed 246 CPU tests. Its seven allocations used approximately 92 SU;
no project job remains active. Robot action accuracy is still unmeasured.

Open the [six-unit video review](docs/environment/further_study_20261128/video_review.html)
or download the [new study update ZIP](artifacts/CS689Zhengzhong_further_study_20261128.zip).
Extract this update over the original project ZIP. It contains both November 28
continuations and supersedes the earlier 32 MB update; the original full ZIP is
unchanged. See [archive instructions](artifacts/README.md).
The [earlier fixed-state findings](docs/continuation_findings_20261128.md) and
[authorization protocol](docs/study_continuation_20261128.md) are preserved.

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

The preserved November 1 study has seven separate campaigns with 135 paired runs across 15 development inputs:
ten recorded windows and five provided initial layouts. Strength trials,
technical repeats and schedule trials reuse cases and are not independent scenes.
Unguided M0, independent anchoring B_anchor, and anchoring plus paired locality M2
share cached observations, actions, initial noise and masks within a case/seed.
All methods use the same sequence-safe decoding. Small external-view masks apply
only to future slots 1–4; all three camera views are saved for presentation.

At the original schedule, pairing adds a drift penalty relative to anchoring.
Added cases and the late-step trial show mixed disagreement–drift tradeoffs.
Under that historical numerical setup, unguided repeats match exactly and guided
outputs vary. The later strict process control reproduces guided arrays exactly
on its one case/seed; it does not establish cross-device repeatability. These results do
not establish calibrated action accuracy, physical-site generalization or human
quality ratings. Published initial layouts have no validated factual future.
The original 12 human input reviews are preserved; additional input judgments and
all current output reviews are explicitly assistant-derived.

The preserved November 1 validation passed 192 tests. All 135 comparison pairs have strict
artifact validation and independent image-metric checks; 810 camera-video files
decode. Through that milestone, allocated GPU use was 9,210 seconds (2.558333 hours),
including failed attempts. The earlier November 28 continuation passed 224 tests, followed by a 246-test
suite. The November 29 suite passed 255; the earlier November 30 suite passed 268; the user-background continuation passes 277. Dated diagnostics and separate accounting are recorded in `STATUS.md`.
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
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests/unit -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -s tests/integration -v
bash reports/milestone2/reproduce_report.sh
```

Evaluation and comparison commands are documented in
[docs/pilot_evaluation.md](docs/pilot_evaluation.md); fresh setup and recovery are in
[docs/runbook.md](docs/runbook.md). Inference needs a Slurm allocation. Submission
checks phase, development-only inputs, the real guidance gate, project concurrency
and the configured cumulative GPU reservation cap (15.5 hours for the bounded December 6 bridge;
earlier policies retain their original limits). Ambiguous scheduler responses
are journaled and must be reconciled before another submission; they never trigger
an automatic retry. Reading the report or atlas requires no model inference.

The report remains subject to the author's review against actual course requirements.
