# Genuine five-second development predictions — November 30, 2026

The requested longer predictions are complete. Open the
[synchronized comparison MP4](../artifacts/CS689Zhengzhong_5second_comparison_view1_20261130.mp4)
in an ordinary video player, or download the
[self-contained review ZIP](../artifacts/CS689Zhengzhong_5second_review_20261130.zip).
The ZIP includes all 18 original camera videos, frame controls, fixed-mask crops,
and background-change curves with recorded-replay context. Extract it on your own
computer and open `CS689_5second_review/index.html`. The labeled comparison MP4 is
also inside. Original videos are unchanged; the mosaic is a derived display.

## What changed and what we learned

These are genuinely new predictions. Each method continues from its own generated
frames, and the two action branches retain separate histories. We did not stretch,
repeat or interpolate the original one-second sequence. All three first chunks
exactly reproduce the previous results before continuing to new time points.

The pilot uses one existing development input, `official_899_start8`, seed 0.
Six overlapping five-slot chunks yield 25 distinct displayed time points at
5 FPS: five seconds of playback, spanning nominal times 0–4.8 seconds. Acquisition
timestamps are unavailable. There are three paired long rollouts, with two action
branches and three cameras each; 18 video files are not 18 independent cases.

Background change increases over the longer sequence, with fluctuations. The
longer interval also reveals a tradeoff: full-weight pairing has **9.93% more
masked drift** than independent anchoring, but **36.68% less pair disagreement**.
In this one run, pairing has higher drift in all 24 future slots. Its disagreement
is higher in the original four future slots and lower in the later twenty. These
are dependent frames of one trajectory, not independent statistical successes.

| Method | Original four future slots: mean drift | All 24 future slots: mean drift | All 24 future slots: mean pair disagreement |
|---|---:|---:|---:|
| Unguided M0 | 0.009425 | 0.013868 | 0.004785 |
| Independent anchoring | 0.008762 | 0.011130 | 0.004332 |
| Anchoring + full-weight pairing | 0.009305 | 0.012234 | 0.002743 |

Values are RGB L1 differences on the original view-1 mask, using native clamped
float32 outputs and independent FP64 arithmetic. Lower means less change for the
named metric. Drift averages both predicted branches; pair disagreement compares
them. The first current slot is excluded from future means. Complete interval
values are in the [CSV](environment/long_rollout_20261130/analysis/time_interval_metrics.csv)
and [summary](environment/long_rollout_20261130/analysis/summary.json).

This does not overturn the earlier multi-window short-horizon result. It adds a
separate longer-replay observation: the balance between preserving the initial
background and matching two generated backgrounds can change over a rollout.
It does not establish a generally better method or more accurate robot motion.

## Controls and independent verification

The original images and selected view-1 mask remain fixed as the guidance reference.
All methods share the exact cached first-chunk noise and five additional per-chunk
noise tensors. Native BF16 weights, strict numerical settings, 50 Euler steps per
chunk, and the prior three correction steps/strength remain fixed.

Each method and branch carries its own generated endpoint and native endpoint-history
buffer. The history uses 24 initial entries followed by one endpoint per completed
chunk, selected at indices `[0,0,-8,-6,-4,-2]`. No factual future image is fed into
continuation. The full 25-frame recording is decoded after generation for
evaluation. The cached five-frame reference is validated with the initial input
archive but is never used as conditioning.

The export keeps all five slots from chunk 0 and slots 1–4 from later chunks.
Every regenerated overlap slot remains in the native chunk files, and seam changes
are measured separately. This first-arrival display convention differs from the
upstream replay script, which keeps later regenerated overlap slots. No smoothing
or duplication conceals those differences.

The [independent audit](environment/long_rollout_20261130/independent_verification.json)
passed **3,190 checks**, including **360 exact array comparisons**. Thirty native
first-chunk array/gradient controls match the prior strict run exactly. At the
third chunk, an active zero-pair M2 control uses the anchoring run's distinct
branch conditions and histories and exactly reproduces its inputs, outputs,
gradients and scientific records. All 78 measured corrections were nonzero;
none was skipped, including all six corrections in the zero-pair control.
All 18 original MP4s decode to 25 frames at 5 FPS.

All **268 CPU tests pass** (103 unit, 165 integration), on source
`5a7912fa426739de9c2ca6615b6d5d40dbe44731a9ddc1bdb6c50e4b50dfa642`.
The minimal sampler extension adds optional second-branch conditioning/history;
its default behavior remains covered by synthetic tests and the exact real-model
first-chunk controls. The prior source snapshots, reports and archives are preserved.

## Limits of the longer example

The longer recorded trajectory includes an orientation-coordinate wrap at frames
13–14 and gripper changes from frame 27. Native recorded values are preserved.
This is an exploratory longer-replay stress comparison, not an intervention that
changes only duration. It does not inherit the short fixed-gripper/noncontact
motion scope. The held-pose branch continues to request the original pose.

The original mask contains 1,258 pixels, **2.05% of the image**. Its status as an
unaffected region over the longer replay has not been independently validated.
The actual recorded replay also changes inside it: mean future deviation from
the initial frame is 0.006029, with 0.007387 at the final frame. Those values are
evaluation context, not ground truth for the counterfactual held-pose future.
A smaller background score alone does not demonstrate physical or action accuracy.

All methods, cameras, time points and seam discrepancies are retained. The user
can inspect the videos, but this export does not create a completed human-rating
study. Browser rendering was not available in this environment; video decoding,
local links, JavaScript syntax/control checks and package hashes were verified.

## Cost and reproduction

Job **3289237** completed on `fc024`, with exit code `0:0`. It used **878 allocated
seconds (14 minutes 38 seconds)**, approximately **32.925 SU** at the checked
135 SU/hour rate. This is an allocation-time estimate, not posted billing.
Cumulative project allocation is 14,625 seconds / 4.0625 GPU-hours; reservations
are 13.5 of the local 14-hour cap. No project job remains active.
Phase 2 remains active and the final holdout is unused.

The run is `long_rollout_20261130_4bafd92baebb9851a5e6`. It contains 18 main
chunk-pairs plus one zero-pair control, all native arrays, requested/effective
poses, generated-history lineage, model/source checks and complete outputs.
The [executed source snapshot](../results/milestone2/long_rollout_20261130_4bafd92baebb9851a5e6/source_snapshot.tar.gz)
preserves the exact new code/configuration. Earlier project ZIPs predate this
continuation; the video-review ZIP is for inspection, not a complete native-data backup.

Evidence: [protocol](environment/long_rollout_20261130/protocol.json),
[CPU validation](environment/long_rollout_20261130/cpu_validation/validation.json),
[accounting](environment/long_rollout_20261130/job_accounting.json),
[implementation review](environment/long_rollout_20261130/continuation_implementation_review.json),
and [auditor peer review](environment/long_rollout_20261130/auditor_peer_review.json).
