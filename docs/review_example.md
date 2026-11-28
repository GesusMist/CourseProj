# How to fill one review task

The complete instructional record is
[EXAMPLE_ONLY_899_view0.json](../annotations/examples/EXAMPLE_ONLY_899_view0.json).
It contains one task, including unchanged source fields. Its measurements and
judgments are hypothetical. Fill in your actual observations in
[reviewed_tasks.json](../annotations/reviewed_tasks.json), keeping all 12 tasks.

For the illustrated task, view the [two allowed frames](../annotations/observed_prefix_sheets/official_899_start8__view0.png)
to assess the camera, then use the [initial single image](../annotations/initial_views/official_899_start8__view0.png)
for coordinates. Both coordinate components refer to the original 320 x 192
image: `[x, y]`, origin at top left, x increases rightward and y downward.

## JSON types

| Type | Example | Meaning |
|---|---|---|
| Text/string | `"scene_001"` | Text must have double quotes; English or Chinese is allowed. |
| Boolean | `true` or `false` | Confirmed yes/no, lowercase and unquoted. Unknown is `null`. |
| Number | `160` or `160.5` | Coordinates are numbers, not quoted text. |
| Null | `null` | Not yet known or not applicable as specified below; never write `"null"`. |
| Array/list | `[0, 8]` | Ordered values enclosed in square brackets. |
| Object | `{"type": "human", "name_or_id": "YOUR_NAME"}` | Named fields enclosed in braces. |

JSON does not support comments or a trailing comma after the last field. The
working file's outer `[` and `]` contain 12 task objects separated by commas.

## Fields to fill

| Field | Required type / choices | What to enter |
|---|---|---|
| `review_status` | String: `unreviewed`, `in_progress`, `human_reviewed` | Use `in_progress` while filling the task. Finish only after every required decision and reviewer record is resolved. |
| `scene_id` | String or `null` | A stable local label for a physical setup, such as `scene_001`, supported by your evidence. Same setup means same ID, including all three views of this case. |
| `scene_identity_basis` | String or `null` | Explain what observations/metadata support scene grouping and cite actual file references. Different episode numbers do not establish different scenes. |
| `camera_id` | String or `null` | A stable local camera label, e.g. `local_899_exterior1`. This is not a claim to know its hardware serial number. |
| `static_camera_confirmed` | Boolean or `null` | `true` only with supporting evidence; `false` for a resolved negative assessment; `null` when uncertain. Wrist views cannot be confirmed for fixed-image background anchoring. |
| `static_camera_evidence` | Object or `null` | Supply the evidence object described below. |
| `background.decision` | String: `proposed`, `unusable`, or `null` | Propose a usable background region, reject the view's background, or leave the decision unresolved. |
| `background.polygons_xy` | Array of polygons, or `null` | Each polygon is an array of numeric `[x, y]` vertices. Use `[]` for a resolved `unusable` decision; `null` while unfilled. |
| `background.excludes_arm_objects_reflections_shadows` | Boolean or `null` | Set `true` only after checking all exclusions. A proposed polygon requires `true`; unknown remains `null`. |
| `background.reason` | String or `null` | Explain the decision. Required when `unusable`; useful to explain a proposed region and limitations. |
| `initial_gripper_landmark.definition` | String | Specify exactly which visible point you annotate, such as the midpoint between two visible fingertips. |
| `initial_gripper_landmark.visibility` | String: `visible`, `occluded`, `absent`, `ambiguous`, or `null` | Record what the initial image supports. `null` means not yet assessed. |
| `initial_gripper_landmark.xy` | Two numeric coordinates or `null` | For `visible`, supply `[x, y]`. For all other visibility states, use `null`. |
| `initial_gripper_landmark.notes` | String or `null` | State ambiguity, blur, occlusion or uncertainty. |
| `reviewer.type` | String `human`, or `null` before review | Identifies a real person as the reviewer; do not label model output as a human review. |
| `reviewer.name_or_id` | String or `null` before review | Your actual name or reviewer identifier. `YOUR_NAME` in the example is a placeholder. |
| `reviewed_at` | ISO-8601 string with timezone, or `null` | Use the actual completion time. Format example only: `2026-11-01T12:30:00+00:00`. Keep `null` until completed; do not reuse the example time. |
| `review_notes` | String or `null` | Other limitations or observations. Explain unresolved identity/evidence here if needed. |

## Evidence object

After you really compare frames 0 and 8 for this case, the supporting reference
can be recorded as:

```json
{
  "kind": "observed_history",
  "frame_indices": [0, 8],
  "reference": "annotations/observed_prefix_sheets/official_899_start8__view0.png"
}
```

The values are not identical for every task: case 1799 uses `[0, 23]` and case
18599 uses `[0, 14]`. Check each task's permitted frames. Two observations provide
limited evidence and do not prove uninterrupted camera immobility. Alternatively,
use `{"kind": "camera_metadata", "reference": "ACTUAL_METADATA_REFERENCE"}` if
you have real camera metadata; replace that placeholder with the real reference.

## Coordinates and dependent decisions

A background polygon is **three levels of arrays**: polygons, vertices, and xy.
This example is a rectangle with four vertices, not an approved image region:

```json
[
  [[15, 15], [70, 15], [70, 45], [15, 45]]
]
```

For a real proposal, measure your own vertices. Use at least three distinct
vertices, no crossing edges and no duplicated closing vertex. Coordinates must
satisfy `0 <= x < 320` and `0 <= y < 192`. Exclude the arm and both actions'
potential swept regions, movable objects, disocclusions, reflections and shadows.
`proposed` requires a nonempty polygon list, positive static-camera evidence and
confirmed exclusions. A final experimental mask still requires separate review.

If no trustworthy background exists, set `decision` to `unusable`, `polygons_xy`
to `[]`, and explain why in `reason`. The exclusions field may remain `null` if
there is no proposed region to assess. Do not mark the camera as moving solely
because no safe background region exists; these are separate decisions.

If the gripper is occluded, absent or ambiguous, set the corresponding visibility
and `xy: null`. Do not infer its position from the requested robot action. If scene
identity is unresolved, retain `scene_id: null`, explain the gap and keep the task
`in_progress`. Uncertainty is a valid result.

## Fields to preserve

Keep `task_id`, `case_id`, `episode_id`, all fields after `review_notes`, and the
background's `source_frame_index`, `source_kind`, `source_rgb_sha256` and
`usage_status` exactly as supplied. These include hashes, paths, frame metadata,
schema/version information, calibration status and eligibility. You are not
expected to research or type their values. Do not replace the whole background
object with an abbreviated example that omits these fields.

## Completing and checking the task

Use `human_reviewed` only after a real person has resolved the scene/camera identity,
static-camera decision, background decision and landmark visibility/definition,
and supplied their name and actual completion timestamp with a timezone. A task
may be completed with an unsuitable background or occluded gripper. Completion
does not certify scientific eligibility.

From the activated project environment, validate the real working file with:

```bash
python scripts/prepare_review.py --validate annotations/reviewed_tasks.json
```

Validation checks formatting, declared consistency and provenance. It cannot
authenticate the reviewer, prove the judgments correct, or turn the instructional
example into real evidence. No example measurements have been copied to your
working file.
