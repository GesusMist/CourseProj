# Review task and image index

Open [reviewed_tasks.json](reviewed_tasks.json) and search the task ID below. All 12 tasks are grouped by case, then view. Each task puts the fields you fill in near the top; its source metadata follows `review_notes`.

For a complete illustrative record and every field's data type, see the
[example guide](../docs/review_example.md). Its example coordinates and judgments
are hypothetical; fill the working copy using your own observations.

Suggested first task: `official_899_start8__view0`. Compare the two allowed observations using the sheet, then measure coordinates on the separate 320 × 192 initial image. Sheet coordinates include labels and offsets and must not be copied into annotations.

| Task ID to search | Camera | Allowed frames | Initial image: coordinates | Two-frame comparison |
|---|---|---|---|---|
| `official_199_start8__view0` | `exterior_1_left` | 0, 8 | [Open initial](initial_views/official_199_start8__view0.png) | [Compare](observed_prefix_sheets/official_199_start8__view0.png) |
| `official_199_start8__view1` | `exterior_2_left` | 0, 8 | [Open initial](initial_views/official_199_start8__view1.png) | [Compare](observed_prefix_sheets/official_199_start8__view1.png) |
| `official_199_start8__view2` | `wrist_left` | 0, 8 | [Open initial](initial_views/official_199_start8__view2.png) | [Compare](observed_prefix_sheets/official_199_start8__view2.png) |
| `official_899_start8__view0` | `exterior_1_left` | 0, 8 | [Open initial](initial_views/official_899_start8__view0.png) | [Compare](observed_prefix_sheets/official_899_start8__view0.png) |
| `official_899_start8__view1` | `exterior_2_left` | 0, 8 | [Open initial](initial_views/official_899_start8__view1.png) | [Compare](observed_prefix_sheets/official_899_start8__view1.png) |
| `official_899_start8__view2` | `wrist_left` | 0, 8 | [Open initial](initial_views/official_899_start8__view2.png) | [Compare](observed_prefix_sheets/official_899_start8__view2.png) |
| `official_1799_start23__view0` | `exterior_1_left` | 0, 23 | [Open initial](initial_views/official_1799_start23__view0.png) | [Compare](observed_prefix_sheets/official_1799_start23__view0.png) |
| `official_1799_start23__view1` | `exterior_2_left` | 0, 23 | [Open initial](initial_views/official_1799_start23__view1.png) | [Compare](observed_prefix_sheets/official_1799_start23__view1.png) |
| `official_1799_start23__view2` | `wrist_left` | 0, 23 | [Open initial](initial_views/official_1799_start23__view2.png) | [Compare](observed_prefix_sheets/official_1799_start23__view2.png) |
| `official_18599_start14__view0` | `exterior_1_left` | 0, 14 | [Open initial](initial_views/official_18599_start14__view0.png) | [Compare](observed_prefix_sheets/official_18599_start14__view0.png) |
| `official_18599_start14__view1` | `exterior_2_left` | 0, 14 | [Open initial](initial_views/official_18599_start14__view1.png) | [Compare](observed_prefix_sheets/official_18599_start14__view1.png) |
| `official_18599_start14__view2` | `wrist_left` | 0, 14 | [Open initial](initial_views/official_18599_start14__view2.png) | [Compare](observed_prefix_sheets/official_18599_start14__view2.png) |

Fill in `review_status`, scene/camera decisions, background proposal, initial gripper landmark, and reviewer information. Keep unresolved values as `null`; start with `in_progress` when editing. Scene and camera labels may be local labels supported by your evidence. Do not infer independent scenes from different episode numbers.

Task/case/episode IDs, all fields after `review_notes`, and the background `source_*` / `usage_status` fields are preserved metadata. See [field instructions](../docs/review_instructions.md) for the full review requirements.

After saving, run from the activated project environment:

```bash
python scripts/prepare_review.py --validate annotations/reviewed_tasks.json
```

Validation does not approve scientific masks or promote cases. Edit only the JSON working copy going forward; the preserved JSONL files are not synchronized automatically.
