# Expanded Milestone 2 development design

The user authorized up to four additional hours on November1 after the completed
18-pair baseline. Work began at01:37UTC November2 (19:37Chicago November1); the
planning deadline is05:37UTC. The baseline report and full evidence are preserved
in artifacts/milestone2_baseline_20261101.tar.gz before expansion.

## Separate questions and denominators

1. Strength sensitivity: same three baseline cases, two seeds, Anchor and M2;
   step_size0.0005 and0.00025, trust_ratio0.001 and steps30/40/45 unchanged.
   These24 new pairs are repeated settings of the same six units, not new cases.
   Model, numerical core, sigma schedule and all matched inputs must agree.
2. Recorded-window expansion: seven additional windows from the original official
   validation episodes, two seeds and three methods =42 pairs. This adds temporal
   diversity and episode199, for ten recorded windows across four episodes when
   described alongside the preserved baseline. The new input/mask judgments are
   assistant-derived, not additional human annotations. Source future RGB is used
   only for factual evaluation after masks were frozen.
3. Initial-condition exploration: five published new-setup frame0 snapshots,
   one seed and three methods =15 pairs. They share one visually identified setup
   and vary objects/task layouts. Both branches keep orientation/gripper fixed;
   native Cartesian x ramps by +0.03m or -0.03m over four generated future slots.
   Those signs are native model coordinates, not calibrated image-plane directions.
   Unverified later source frames/states never become action traces or targets.
   Factual PSNR/SSIM are unavailable. Container4FPS is not physical timing evidence;
   saved5FPS predictions are presentation playback only.

The twelve added cases remain development examples, not final held-out evaluation.
No physical-site or statistical-independence count is inferred from episode IDs,
windows or task layouts. Original cohorts/annotations are unchanged; all new
inputs and masks have separate versioned manifests and hashes.

## Diagnostics and presentation

Use the same final fixed-mask drift/pair gap, independent factual metrics when
valid, descriptive outside-mask change, saved loss/update traces and measured
costs. Retain all cases and settings, including failures. A separate post-selection
factual-mask audit measures actual source-region variation; it must not change
frozen masks or remove inconvenient cases. No action-accuracy score is fabricated.

A local HTML case atlas and printable casebook show every method/branch, source
roles, input mask, settings, source and display FPS, and all-view access. The
campaign+setting+case+seed+method identity prevents sensitivity variants from
overwriting one another. Human input review, assistant mask review and generated
output review remain separate records.

## Optional late-step followup

The baseline traces motivate a clearly post-hoc schedule ablation: M2's step45
increased local pair loss in all six units, while step40 decreased total loss in
all six. If priority campaigns finish with time for final packaging, test
steps [30,40] for both Anchor and M2 on the same three cases/two seeds at strength
0.001, retaining M0 to preserve the original method order (18 pairs). Compare final decoded outcomes with the preserved three-step
baseline; a local-loss change alone is not success. This changes a configuration,
not the guidance algorithm. Quantization, finite step size and L1 nonsmoothness
remain possible explanations, not established causes. Loss-checked backtracking
and full-precision algorithm changes are deferred.

At most one project GPU is active. Keep the conservative eight-GPU-hour reservation
cap, preserve failed attempts and leave time to verify the final report/archive.
No final holdout, model training, course submission, commit or push is authorized
by completion of this development expansion.

## Numerical repeat control added after sensitivity checks

The three strength campaigns preserve all saved input arrays and first-step scalar
losses, but first-step gradient arrays differ. Independent storage/state review
found no concrete implementation blocker; gradient checkpoint recomputation is
present, but no specific numerical cause is established. Exact scalar agreement
is not proof of equality of unsaved full intermediate tensors.

Run one same-setting technical repeat of the original .001 baseline: same three
cases, two seeds and original method order M0/Anchor/M2 (18pairs). Compare saved
M0 outputs, guided outputs, gradient similarities and the paired method contrast.
This is not an additional case cohort or a full estimate of numerical variance.
Future jobs record backend flags read-only; no determinism or precision settings
are silently changed. Interpret small strength differences with this qualification.

Before the late-step run, six unchanged M0 controls were added to its design to
match the original process method order. This stays within the same 0.5 GPU-hour
reservation. If all planned campaigns complete, the administrative total is
135 pairs and 810 camera-video files across 15 distinct development inputs;
settings and technical repeats are not additional cases.
