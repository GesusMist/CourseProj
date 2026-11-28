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
