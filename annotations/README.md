# Candidate input review

Fill in **[reviewed_tasks.json](reviewed_tasks.json)**. It is the readable working
copy: one indented object per task, with editable fields first and metadata last.
Use the [task/image index](REVIEW_INDEX.md) to find each view. The original JSONL
files are preserved; future edits should go into the JSON working copy only.

From the activated project environment, check your work with:

```bash
python scripts/prepare_review.py --validate annotations/reviewed_tasks.json
```

Detailed field meanings and review rules are in
[the review instructions](../docs/review_instructions.md).

`candidate_initial_frames.png` displays the recorded initial observation from each of four official example candidates, in source-defined external1/external2/wrist order. It contains no model-generated video, hidden future frame, tracking overlay, or inferred landmark. `candidate_initial_frames.json` records frame indices and source/decoded-image hashes.

The sheet and `manifests/candidates.jsonl` remain **unreviewed**. An assistant checked the sheet's rendering; this is not human eligibility review. Known episode IDs do not establish independent physical scenes. The eligible development and test manifests remain empty.

Rebuild with the project environment, from the repository root:

```bash
python scripts/build_manifests.py --contact-sheet annotations/candidate_initial_frames.png
```

The concrete next human review is to identify each physical setup, verify a static external camera and a visible gripper, and assess whether the initial condition permits a short noncontact translation. Record reviewer/date/evidence and exclusions. Later masks must exclude the union of both branches' potential arm sweep, objects, shadows and occlusions. Landmark or calibration fields stay null until their own evidence exists. Do not promote these candidates by merely changing an eligibility flag.
