# Recorded-input review tasks

This schema-2 package prepares human review. The original `annotations/review_tasks.jsonl` contains 12 tasks: four candidates with three views each. For comfortable editing, use **`annotations/reviewed_tasks.json`**, an indented JSON array with the fields you fill in first and source metadata afterward. `annotations/review_tasks.json` is the readable blank template. The [task index](../annotations/REVIEW_INDEX.md) links every task to its images. The formatted copies preserve all original values and review statuses; formatting does not perform human review.

See the [complete example and field-type guide](review_example.md) for an
illustrative filled task. Example measurements and judgments are not real annotations.

Open the corresponding PNG in `annotations/initial_views/` at its original 320 × 192 resolution. The existing `annotations/candidate_initial_frames.png` is an overview; its labels and tile offsets are not annotation coordinates.

Each view now supplies two permitted recorded observations: processed frame 0 and the case's initial frame (8, 14, or 23). Earlier images are in `annotations/observed_prefix/`; side-by-side comparisons are in `annotations/observed_prefix_sheets/`. Immutable `allowed_observed_history` fields and `annotations/observed_prefix_frames.json` record source-video hashes, decoded-pixel hashes, PNG hashes, frame indices, and camera identity. Both frames are at or before the initial instant.

These extra observations are **annotation evidence only**. The native model still receives its original initial frame repeated six times; the script does not alter candidate metadata, model conditioning, eligibility, or either development/test manifest. Background polygons and landmarks still use the initial PNG coordinates. No future frame, generated video, mask prediction, landmark prediction, or model inference is used.

## Make and validate a working copy

The readable working copy is already prepared. Activate the isolated environment and validate it with:

```bash
source scripts/env_paths.sh
source scripts/activate_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python scripts/prepare_review.py --validate annotations/reviewed_tasks.json
```

Edit `reviewed_tasks.json` with a text editor. Each task is a separate indented object; search its `task_id` or collapse other task objects in your editor. Keep the outer array brackets and commas between tasks. Ordinary JSON does not accept comments. The order near the top is review status, scene/camera decisions, background, gripper landmark, and reviewer information. Set `review_status` to `in_progress` while editing.

Do not change task/case/episode identifiers, source fields, candidate/image hashes, eligibility or calibration fields. The fields after `review_notes` are preserved metadata. The background's `source_*` and `usage_status` fields are also preserved metadata. The `scene_id` and `camera_id` fields explicitly requested below are yours to fill.

Use **only `reviewed_tasks.json` as your working copy going forward**. The existing JSONL files remain unchanged; edits to JSON are not automatically mirrored into JSONL. Validation accepts either format and is read-only. Multiline JSON must keep the `.json` extension; JSONL still requires one object per line.

For a fresh working copy, or to convert a different existing JSONL review, use:

```bash
python scripts/prepare_review.py --format-for-editing annotations/review_tasks.jsonl --output annotations/reviewed_tasks.json
```

If an older JSONL working copy contains your edits, use that file as the input instead of the blank template. Formatting preserves every value and refuses to overwrite a differing existing output. Choose a new output filename when needed; do not overwrite completed work.

The untouched schema-1 template remains at `annotations/review_tasks.v1.jsonl`. Use schema 2 for new reviews. The preparation script's older automatic migration still requires an exact untouched original template; human edits cause a refusal.

## What the human reviewer supplies

1. **Physical scene identity.** Set `scene_id` and describe the evidence in `scene_identity_basis`. Different clips from one physical setup share a scene ID. Resolve episode-to-scene mapping without assuming four episodes imply four independent scenes. All views of a case must agree. Supply a stable `camera_id`; a semantic exterior-view name is not a verified hardware serial number.
2. **Static-camera assessment.** Set `static_camera_confirmed` to true or false. A positive decision requires `static_camera_evidence` with `kind: "camera_metadata"` and an actual metadata reference, or `kind: "observed_history"`, a reference, and at least two distinct allowed observed-history `frame_indices`. The allowed indices are now `[0, initial_index]`, supplied in each task. Compare fixed scene features in the corresponding observed-prefix sheet. For example, frame-8 cases can cite `{"kind": "observed_history", "frame_indices": [0, 8], "reference": "annotations/observed_prefix_sheets/official_199_start8__view0.png"}` after actual human inspection. This is evidence for the assessed interval, not proof that a camera is always immobile. If the two observations do not support a confident decision, leave the task unfinished or record a negative assessment. Never add later frames to the allowed list. Never classify the wrist view as eligible for fixed-image background anchoring.
3. **Manual background polygon proposal.** Set `background.decision` to `proposed` or `unusable`. For a proposal, enter `polygons_xy` as a list of polygons, each a list of `[x, y]` vertices in the original PNG. Use at least three distinct, noncrossing vertices; omit the repeated closing vertex. Coordinates use the top-left origin, x rightward and y downward: `0 <= x < 320`, `0 <= y < 192`. Conservatively exclude the entire arm and its plausible swept region, objects that might move, disocclusion, reflections, and shadows. Set `excludes_arm_objects_reflections_shadows` true only after checking these exclusions. A usable proposal also needs positive static-camera evidence. If no trustworthy region exists, use `decision: "unusable"`, `polygons_xy: []`, and an explicit `reason`.
4. **Initial gripper landmark.** Use `visibility: "visible"`, `"occluded"`, `"absent"`, or `"ambiguous"`. A visible landmark requires `[x, y]` in `xy`; other states require `xy: null`. State exactly which visible point the coordinates identify in `definition`, and record uncertainty in `notes`. Do not infer an occluded gripper location from a command or target.
5. **Review provenance.** Once all decisions are resolved, set `review_status: "human_reviewed"`, `reviewer.type: "human"`, the actual reviewer's `name_or_id`, and `reviewed_at` as an ISO-8601 timestamp including timezone. Add relevant `review_notes`. A model's inspection or automatic score must not be entered as human review. Null/unfinished fields should remain unresolved instead of receiving invented values.

A completed task may record that a view is unsuitable. Completion is not a claim that the candidate is eligible. The validator checks the consistency of declared reviewer provenance; it cannot authenticate who edited a JSON file or certify the accuracy of the human decisions.

## Before any polygon becomes an experimental mask

Every polygon retains `usage_status: "proposal_only_requires_action_pair_swept_region_review"`. Review the specific requested and effective action pair, verify that the union of both branches' potentially affected regions is excluded, rasterize at the declared resolution, check nonnegligible coverage, and fix the same mask for every compared method. This package deliberately does not rasterize or approve experimental masks. Never edit a mask after seeing a method's generated result or derive it from hidden future frames.

An initial landmark does not validate a tracker, projection, or counterfactual action target. Calibration and independent landmark checks across additional approved observations remain separate evidence gates. Validation never promotes these tasks into `dev_cases.jsonl` or enables action guidance.
