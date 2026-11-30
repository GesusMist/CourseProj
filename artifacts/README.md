# Milestone 2 evidence snapshots

The current report revision is `milestone2_cvpr_report_20261101.pdf`, with its
editable source in `milestone2_cvpr_report_20261101.zip` and verification manifest
in `milestone2_cvpr_report_20261101.json`. It uses the official CVPR 2026 template,
restores the proposal's wording style, and includes ten freshly verified references.
The ZIP contains report sources/assets/audits; experimental outputs remain in the
full expanded archive below. That full archive is unchanged and preserves the
previous report formatting.

The expanded handoff is `milestone2_expanded_20261101.tar.gz`, with its archive
checksum and file-level manifest in `milestone2_expanded_20261101.json`.
The archive builder verifies every member before publishing that sidecar.
It includes the report, eight-page presentation, complete local atlas/casebook,
original and normalized input reviews, masks, source/configurations, tests, actual
model arrays/videos, analyses, review records and Slurm evidence.

The expanded comparison inventory is seven campaigns, 135 paired runs, 270 branches
and 810 camera-video files across 15 distinct development inputs. Repeated settings
and technical controls are not new cases. Ten recorded windows have factual replay
references; five provided initial layouts do not. The original paired-versus-anchor
negative result remains separate from all exploratory followups. Calibrated action
accuracy and physical-site independence remain unverified.

| Comparison campaign | Run ID | Pairs |
|---|---|---:|
| Original baseline | `pilot_a7a01624017344a5e44d` | 18 |
| Half requested strength | `pilot_d423ed55c70ad62139ce` | 12 |
| Quarter requested strength | `pilot_a2d00e0b7627c30764be` | 12 |
| Added recorded windows | `pilot_d113f4377475af3cc0c2` | 42 |
| Provided initial layouts | `pilot_df65187a49d6b9719443` | 15 |
| Same-setting repeat | `pilot_0bf51c4b98cda6481e88` | 18 |
| Late-step omission | `pilot_0663059a0dd859e13d45` | 18 |

Historical native reproduction `2bd76594ca8e5b086ea8`, paired controls
`ea79c011d7c106f54e63`, and real guidance smoke `pilot_51a013d45ce306eb7205` are
retained separately. The zero-pair failed expansion `pilot_9d82e52831bacca0332e`
is preserved with its repair/retry audit. A final submission timeout was reconciled
to the accepted job without duplicate submission. All 16 project jobs are terminal;
11 model campaigns were attempted and 10 completed and validated. Allocation
accounting totals 9,210 GPU-seconds / 2.558333 GPU-hours. Final CPU validation is
192 passing tests, not additional model evidence.

Result files are stored directly under `results/milestone2/`, independent of the
working tree's scratch symlink. Model weights, environment, upstream checkout,
Git internals, top-level ignored local allocation file, bytecode and previous
handoff archives are excluded. Immutable per-run source snapshots remain unchanged,
including their original execution configurations. Absolute paths in execution
metadata preserve provenance and are not portable defaults.

The earlier `milestone2_baseline_20261101.tar.gz` remains unchanged, SHA256
`e55c06f686c1a24a346de5fa29fe85dc9245de4f2bb1434f1b05e11b5e38e86d`.
Its 18-pair baseline report and original 124-test validation are historical evidence.
The October 31 `phase2_progress_20261031.tar.gz` also remains unchanged.

Create the expanded archive from the activated project environment:

```bash
python scripts/make_milestone2_snapshot.py --name milestone2_expanded_20261101
```

The script refuses overwrite, requires final accounting, a validated locality
campaign and a matching report build manifest, then rereads every archived member
and verifies its hash. The archive is local home-project storage, separate from
scratch working outputs. Author review is pending; no final holdout is included.
For fresh setup, follow `docs/runbook.md`. The bundled report builds from included
inputs using `bash reports/milestone2/reproduce_report.sh` without model inference.

## November 27 continuation supplement

[`continuation_20261127.tar.gz`](continuation_20261127.tar.gz) preserves the completed
default fixed-state diagnostic, the strict attempt that failed during model
loading, both executed-source snapshots, saved tensors and inputs, independent
audits, 218-test CPU validation, research notes, and separate assistant motion
labels. It contains no new completed rollout, model weights, private local
configuration, or final holdout. The original report archives remain unchanged.

The adjacent [`continuation_20261127.json`](continuation_20261127.json) records the
archive SHA256 and verified hashes for every member. It supplements the earlier
baseline/expanded packages; reexecution also needs their baseline evidence and
the pinned environment/model assets. Original absolute paths in audit scripts
must be relocated explicitly when using another workspace.

Build from the activated project environment with
`python docs/environment/continuation_20261127/build_archive.py`. The builder
refuses overwrite, requires terminal run records and the appropriate successful
or failed-attempt provenance audit, then verifies every member and rechecks source
inputs before publishing the integrity record. The failure audit is not a
successful numerical experiment.

## November 28 downloadable project ZIP

[CS689Zhengzhong_20261128.zip](CS689Zhengzhong_20261128.zip) is the complete project
checkpoint requested before resuming the study: 3,413,990,084 bytes and 5,484
verified entries. It includes source/tests/configurations, reports/proposal,
annotations, all thirteen saved result folders, 135 comparison pairs and their
810 videos, logs, manifests, original execution-source archives, and the pinned
upstream checkout/example data. The results symlink is materialized as files.

The ZIP excludes model weights, the installed environment, Git internals/caches,
the top-level local allocation configuration, and duplicate handoff bundles.
Immutable historical execution configurations remain inside their original
source archives as provenance. The two unique native/paired source archives are
included. No credentials were found in those historical allocation settings.

SHA256: `45a1049cd4dd738ef38bb650cbfbc17b62186d061b7d93c6dd372e60c65e1f44`.
The adjacent [integrity JSON](CS689Zhengzhong_20261128.json) and
[checksum file](CS689Zhengzhong_20261128.zip.sha256) describe the final verified ZIP.
To fit the home quota, these three artifact paths link to the project's scratch
`exports` directory. Download a durable copy; scratch working storage is not a
backup. The ZIP intentionally precedes the November28 source and budget changes.

The earlier November 28 continuation is in the separate
[study update ZIP](CS689Zhengzhong_study_update_20261128.zip). Extract it over the
project folder from the full ZIP to add both successful strict diagnostics,
their audits, 224-test validation, precision analyses, current source/configs,
and updated research notes. Its integrity JSON and checksum are adjacent.
The original full ZIP remains unchanged. Large generated bundles are excluded
from Git scanning after temporary Git packing exhausted the home quota; the
historical expanded archive's original bytes and home path are preserved.

## Completed further-study update — November 28

Download [CS689Zhengzhong_further_study_20261128.zip](CS689Zhengzhong_further_study_20261128.zip),
with its [integrity manifest](CS689Zhengzhong_further_study_20261128.json) and
[SHA256 file](CS689Zhengzhong_further_study_20261128.zip.sha256).
Extract the original full project ZIP first, then extract this update into the
same parent directory. Both use the `CS689Zhengzhong/` root. This update includes
all members from the earlier 32 MB November 28 update and supersedes it; it is
not a standalone replacement for the original 3.41 GB project backup.

The update includes current source/configurations/tests, both earlier strict
fixed-state diagnostic runs, all seven further-study runs and their immutable
execution snapshots, native tensors, 38 new paired rollouts / 228 camera videos,
independent audits, 246-test validation, final accounting, findings, figures and
the six-unit video review. The precision diagnostic is separate from the rollout
count. The 30-pair weight matrix reuses six existing development case/seed units;
technical controls and weight changes do not add independent scenes.

This round used approximately 92.025 SU of allocated time, not a posted billing
claim. Pair weight 0.25 improves over weight 1 but still trails independent
anchoring on average. Action accuracy remains unmeasured and the final holdout
is unused. Open `docs/further_study_findings_20261128.md` after extraction.

The builder verifies every new ZIP member and unchanged source inputs before
publishing the sidecar. Earlier archive identities are pinned from their existing
verified manifests; the older archives are neither modified nor freshly rehashed
by this supplement build. Model weights, the environment, Git internals and the
top-level local allocation configuration are excluded. The archive paths link to
scratch exports to respect the home quota; download a durable copy.


## November 29 research update

[CS689Zhengzhong_research_update_20261129.zip](CS689Zhengzhong_research_update_20261129.zip)
contains today's research source, configurations, tests, native gradient-mode
artifacts, offline robustness/motion-feasibility evidence, scientific figures,
independent audits, 255-test validation and final accounting. Its
[integrity JSON](CS689Zhengzhong_research_update_20261129.json) and
[checksum](CS689Zhengzhong_research_update_20261129.zip.sha256) are adjacent.

It supplements the original full project ZIP plus the November 28 further-study
update; extract all three into the same parent directory in that order. Earlier
ZIPs remain unchanged. The new diagnostic contains 16 clone probes and 8 derived
paired-loss rows on one saved state, not new completed video rollouts or scenes.
This round used approximately 15.75 SU of allocated time. No action accuracy or
final held-out evaluation is claimed. All presentation/report folders are excluded
from this research-only update.

Older offline robustness scripts pin the November 28 source epoch. Recheck those
in a separate workspace with that source snapshot and the dated scripts copied
there, retaining the included predecessor integrity metadata. Do not overwrite the
current source to run an older audit. The generated bundle README gives detailed
scope and dependency instructions. Model weights, installed environments, Git
internals and top-level local allocation settings are not included.

## November 30 genuine five-second video review

Open [the synchronized comparison MP4](CS689Zhengzhong_5second_comparison_view1_20261130.mp4)
in an ordinary video player, or download
[CS689Zhengzhong_5second_review_20261130.zip](CS689Zhengzhong_5second_review_20261130.zip)
and extract the entire folder on your own computer. Open
`CS689_5second_review/index.html`, keeping its media/assets/evidence folders beside
it. The ZIP is self-contained for viewing and needs no previous project archive.
It contains all 18 original camera MP4s plus a labeled derived comparison video,
frame controls, crops and descriptive background-change curves. It is a review
package, not a full native-array/source backup. The native run and executed source
snapshot remain in the workspace. [Findings](../docs/long_rollout_study_20261130.md)
state the one-case scope, controls, cost and limitations.

## November 30 interactive background-region editor

[Download the self-contained HTML](CS689Zhengzhong_background_region_editor_20261130.html)
and open it on your own computer. All 30 starting images are embedded: 15 existing
development inputs, two external cameras each. Start with the first three cases;
partial reviews and one selected camera per case are supported. Draw with a
rectangle, polygon, or brush; erase/undo mistakes; mark reviewed views; download
and return the JSON. A [ZIP copy](CS689Zhengzhong_background_region_editor_20261130.zip)
contains the same HTML and a short instruction file.

Previous regions are optional read-only overlays. The editor starts with blank
new masks and does not change historical experiments. Returned masks are exact
native-pixel, post-output exploratory proposals, pending independent review of
visibility and unaffected-region assumptions. See the
[editor source and instructions](../annotations/background_review_20261130/README.txt).

## November 30 five-second source videos for all editor cases

[Download the source-video ZIP](CS689Zhengzhong_5second_source_videos_20261130.zip),
extract it, and open `index.html` or any MP4 in a video player. It includes all 15
background-editor cases: one labeled two-camera comparison and two clean camera
clips per case, each five seconds at the source playback rate. These are existing
source-video excerpts for region selection, with no new model predictions.

For 1799/start23 and 899/start113, an earlier source window provides the full five
seconds; the editor image occurs at 1.4 s and 3.4 s and is explicitly labeled. The five
provided example clips retain 4 FPS; their physical origin and later alignment
remain unvalidated. Their source-context availability does not make them factual
evaluation references. Original masks and the existing region-editor pack remain
unchanged. New selections can be returned through that editor's JSON export.


## November 30 user-selected background results

[CS689Zhengzhong_user_background_study_20261130.zip](CS689Zhengzhong_user_background_study_20261130.zip) is a compact offline review of the revised numerical results and completed new generation study. Extract it, then open `CS689Zhengzhong/docs/environment/user_background_20261130/report/index.html` on your own computer. No HPRC web hosting is needed. The plain-language narrative is `docs/user_background_study_20261130.md`; the 45-row historical CSV covers all 15 inputs.

The package preserves exact user masks and propagation, old-output rescoring, temporal diagnostics, the new18 scientific pairs plus2 controls,120 camera MP4 files, numerical tables, executed source snapshot, audits and final accounting. New clips have5 frames at5 FPS; the old five-second example is separately rescored. The bundle excludes model weights, installed environment and all new generated-array/gradient NPZ files. The immutable source snapshot embeds six original cached inputs and one historical M0 array as execution provenance. Full native reanalysis still requires the workspace outputs and earlier evidence archives. This is a review package, not a standalone numerical-reproduction backup.

The adjacent [integrity JSON](CS689Zhengzhong_user_background_study_20261130.integrity.json) and [checksum](CS689Zhengzhong_user_background_study_20261130.zip.sha256) verify every member and the ZIP. Older archives remain unchanged. This round used993 GPU-seconds, approximately 37.2375 SU of estimated allocation usage.
