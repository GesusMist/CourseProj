# Action and frame interface audit

October 31, 2026. Pinned upstream revision: `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`. Source/metadata checks now have real native and replay/hold outputs. G1 remains partial: the one-case hold semantics and normalized distinctness pass, while independent landmark alignment, physical coordinate conventions and opposite-action model controls remain unresolved.

## Observed states versus commands

The replay loader reads `anno['states']` (`scripts/rollout_replay_traj.py:105–108`). Preprocessing constructs this by concatenating `observation.state.cartesian_position` with `observation.state.gripper_position`, then taking every third observation (`dataset_example/extract_latent.py:119–123`). It does not read `action.cartesian_position` for replay conditioning. All four checked validation JSONs exactly satisfy this every-third-observation relation; the record is `docs/environment/example_metadata_audit.json`.

Seven coordinates are position xyz, three orientation coordinates, and gripper position. Keyboard utilities alter xyz and coordinate6 while preserving other coordinates except explicit demo overrides. The policy-only conversion uses SciPy `as_euler('xyz')` (`scripts/rollout_interact_pi.py:274`), but exact dataset Euler convention, robot/tool frame definition, metric units and visible landmark offset still need authoritative dataset/calibration verification. Do not infer camera projection from plausible numerical magnitudes.

`normalize_bound` is `clip(2*(x-p01)/(p99-p01+1e-8)-1,-1,1)` using the global DROID statistics from `dataset_meta_info/droid/stat.json`. Requested physical poses, any explicit workspace-clipped poses, and normalized effective conditioning must remain distinct artifacts. Native replay applies normalization clipping but does not call the keyboard workspace limiter.

## Temporal mapping

Processed views are bilinearly resized to192×320 after taking every third source frame. The script saves them at5 FPS. All 12 checked validation MP4 container headers report 320×192 and5 FPS; their sample counts match annotation/state lengths: ID899=121,18599=72,199=33,1799=41. This is a container/metadata audit, not decoded visual validation.

For the first native smoke chunk (ID899/start8, skip1):

| Quantity | Indices |
|---|---|
| Five predicted slots / aligned processed references | 8,9,10,11,12 |
| Corresponding retained raw observation indices | 24,27,30,33,36 |
| Nominal times relative to conditioning instant | 0,.2,.4,.6,.8 seconds |
| Strictly future slots for metrics | 1,2,3,4 |
| Initial history in the official replay | Six copies of processed observation8/state8 |

The five-slot chunk includes the current instant. Code uses `start_id=i*(pred_step-1)` and overlaps adjacent chunks (`rollout_replay_traj.py:274–318`); the training loader also appends current frame before four later frames (`dataset/dataset_droid_exp33.py:156–167`). Native conditioning `fps=7` is a model input, processed MP45 FPS describes data, and the original comparison mosaic4 FPS is display speed. Original acquisition timestamps are absent from the example JSON. The .2s interval is source/container-supported, not a recovered hardware-clock timestamp.

The native script loads/encodes68 slots at its defaults before generating the first chunk. Frame exhaustion repeats the last available frame. Initial smoke899/start8 avoids exhaustion; later case construction must record/reject padding where appropriate.

## Camera order and unresolved geometry

Preprocessing enumerates `exterior_1_left`, `exterior_2_left`, `wrist_left` in that order (`dataset_example/extract_latent.py:68–71`). Latent bands are heights0:24,24:48,48:72 and are split in that same order on output. This supports semantic ordering, but the processed files lack camera serials, intrinsics/extrinsics, original-resolution transforms, physical scene/setup identity and reviewed static-camera status. No background mask or endpoint projection is declared validated.

## Experimental action constructors

A hold target repeats the current absolute seven-vector, including orientation and gripper; zeros would be a different pose. A translation target starts at the current pose and interpolates a small xyz displacement over four future slots, with fixed orientation and gripper. The native keyboard utility interpolates this way and clips xyz to [.3,.8],[-.5,.5],[.01,.5], but these example bounds must not be presented as universal verified workspace limits. Its hardcoded1799 paths (`models/utils.py:71–102`) must not enter the scientific constructor.

Explicit experimental clipping/normalization must retain actual effective inputs, test distinctness after both operations, and label asymmetric commands honestly. Action targets require calibrated geometry or a separately validated local mapping; missing calibration leaves endpoint guidance disabled. No raw command is silently relabeled as an observed state, and no modified-action video is assigned factual future ground truth.

Completed paired run `ea79c011d7c106f54e63` preserves all six history poses, repeats
the current pose for the hold's five slots, and retains requested and effective
actions in `paired_inputs.npz`. Maximum absolute replay/hold difference after native
normalization is 0.1602831714. The exported trace is
`docs/environment/paired_review/requested_and_effective_actions.csv`. These facts
validate the inputs to this diagnostic, not physical feasibility or action adherence.
