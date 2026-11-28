# Independent motion review: 30 fixed development frames

Open `index.html` in a local browser. Click the gripper's visible pinch/jaw center,
choose visibility and multiplicity, and give an uncertainty radius in native pixels.
Use **ambiguous**, **occluded**, or **out of frame** instead of guessing. The image
is displayed at 2× but coordinates remain on the 320×192 source grid. Complete the
reviewer field and explicitly press **Save as human reviewed** for each task.
Download `motion_review_completed.json`; original files remain unchanged. You can
import that file to resume. Browser local storage is only a convenience; export
before closing. No method, branch, factual/generated status or expected action is
shown during annotation. Do not open `identity_key.json` until your review is saved.

The 30 tasks are all three original development cases, seed 0, original external
views. Each contributes the initial frame, factual slots 1/2/4, and generated final
slot 4 from replay/hold for M0, B_anchor and M2. Selection was fixed before export
and new landmark measurements; previous aggregate findings were already known.
This is an exploratory retrospective measurement set, not a pristine holdout.

Every response begins UNREVIEWED. Previous initial human coordinates are not copied
or displayed, so those can be independently rechecked. PNGs come from saved float
arrays with no resize; hashes and exact array slots are in the identity key.
Future frames are EVALUATION ONLY. They cannot supply guidance masks, action-loss
targets, camera calibration, or tracking templates. Hold has no observed factual
future. This set cannot validate full-trajectory tracking or arbitrary commanded
motion. Endpoint replay direction may become measurable if human uncertainty is
smaller than observed motion; no such conclusion is recorded yet.

Validate a completed export from the repository root:

```
/scratch/user/shig/cs689_causal_guidance/env/bin/python -B scripts/prepare_motion_review.py validate --responses /path/to/motion_review_completed.json --require-complete
```

The validator checks response structure and immutable sources, not reviewer
identity or measurement correctness. Human review and an independent second-pass
uncertainty check are still needed before scoring. The package contains no labels
or model performance scores.
