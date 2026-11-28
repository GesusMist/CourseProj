# Independent motion measurement pilot — November 27, 2026

The next useful action measurement is a small independent endpoint-labeling pilot.
The processed examples have neither verified camera intrinsics/extrinsics nor
camera serials, original-resolution transforms, or acquisition timestamps.
`manifests/calibration.jsonl` is empty. Source preprocessing and the existing audit
support a five-slot chunk aligned to processed frames start through start+4, with
slot 0 current and slots 1–4 future, nominally 0.2 seconds apart. Container timing
is not verified hardware timing. See `docs/action_interface.md`.

## Fixed scope and selection

The new package is `annotations/motion_review_20261127/index.html`.
It selects 30 actual saved frames, before new landmark measurements: all three
original development cases (899/start8 view1, 1799/start23 view0, 18599/start14
view0), seed 0, baseline campaign `pilot_a7a01624017344a5e44d`. For each case:

- One original observed initial frame.
- Three factual replay frames, slots 1, 2 and 4.
- Six generated endpoint frames, slot 4, from replay and hold under each of
  native M0, independent anchoring B_anchor and paired locality M2.

The selection includes the weak-motion case and any invisible or ambiguous
grippers; no future or generated output can be dropped for looking inconvenient.
Historical aggregate results and earlier assistant visual reviews were already
known. This is a retrospective exploratory measurement pilot, not a newly blinded
holdout experiment. Task presentation hides method, branch and factual/generated
identity. The source key is stored separately and should remain closed during
annotation. All old human initial landmarks remain preserved and are not shown or
copied to the new answers. The human reviewer independently rechecks the initial
landmark using one explicit definition of the gripper jaws/pinch-region center.

## What can become measurable

For factual replay, independently marked initial and factual final gripper
locations can supply an observed image-space displacement. Generated replay
endpoints can then be compared to that displacement. This does not require a
camera-to-robot mapping because both reference and prediction are measured in the
same image coordinates. It measures reproduction of a recorded motion conditional
on measured poses, not physical correctness of an arbitrary intervention.

For the hold branch, generated endpoint displacement from the initial landmark
can measure image-space hold drift under the static-camera assumption. There is
no recorded hold future, so factual image accuracy cannot be assigned to it.

Direction scoring remains **unvalidated** until visible landmarks have been
reviewed and their error is small relative to motion. A proposed descriptive
eligibility check is factual endpoint displacement greater than twice the sum of
initial/final uncertainty radii, and generated displacement greater than twice
the sum of initial/generated radii. This is a conservative operational rule to
freeze before scoring, not a calibrated statistical confidence bound. Static or
unresolved generated motion must be reported as below detectability, not assigned
a favorable cosine. Use the same thresholds for all methods. Missing, occluded,
duplicated, or ambiguous grippers remain unavailable with explicit reasons, and
remain in the reported failure denominator. The few intermediate factual frames
help check anatomical consistency and apparent motion; the generated endpoint
sample does not validate a full multi-frame tracker.

## Review and analysis sequence

1. Have a human annotate the 30 randomized frames with visibility, one consistent
   anatomical point, native-pixel uncertainty radius, multiplicity and notes.
   Every task starts `unreviewed`. The interface changes status only on an explicit
   save by the reviewer and exports a separate JSON file.
2. Validate the export against the immutable task/image sources using
   `scripts/prepare_motion_review.py validate --responses PATH --require-complete`.
   Structural validation neither authenticates the reviewer nor establishes label
   accuracy. Obtain an independent second pass on the same images to measure
   disagreement before treating the stated uncertainty radii as reliable.
3. Freeze the landmark definition, detectability rule and failure handling before
   joining `identity_key.json` and calculating descriptive endpoint/direction
   results. Report valid counts per method, pixel endpoint errors, displacement
   ratios only for detectable motion, and hold drift. Do not pool frames into
   independent scenes or claim significance from three development cases.
4. If later developing a tracker, use separate development observations for its
   template/calibration and reserve independently reviewed frames for validation.
   Compare median/p90 localization error and missing-landmark failure rates to
   motion size. Do not use these evaluation future images as guidance masks,
   action-loss targets, tracking templates, or camera-calibration inputs.

No new model run or training is required for this pilot. Full action-guided M1/M3
still need legitimate image-space targets for interventions and a validated
measurement/gradient provider. The package itself creates no landmarks, quality
ratings, action score, camera calibration, or evidence that M2 improves motion.

## Package checks performed

The package was generated from the archived baseline arrays and checked on
November 27, 2026. It contains 30 distinct 320×192 PNGs: three observed initial,
nine factual-future, and eighteen generated-future images. All source NPZ hashes,
pair identities, selected views, cached-input hashes, and shared initial/reference
arrays passed export checks. Bundle validation confirms 30 unreviewed tasks and
zero human labels. Six focused integrity tests pass, including rejection of
held-out/wrist sources, changed task identity, duplicate tasks, invented labels,
out-of-bounds points, absent uncertainty, and ambiguous points with coordinates.

An assistant visually inspected all 30 exported PNGs on a temporary contact sheet
for extraction integrity. No missing/corrupt images were seen. This inspection
created no landmark labels or human ratings, and did not change selection. The
899 initial pinch region is difficult to distinguish at the source resolution;
18599 has very small recorded motion. Those cases remain in the package and may
legitimately receive unavailable direction scores after independent review.
1799 appears the clearest candidate, but no valid direction score is claimed.

The offline HTML provides click annotation, native-coordinate conversion,
visibility/multiplicity fields, uncertainty radii, explicit review confirmation,
JSON export/import, and browser autosave. A browser engine was unavailable here,
so interactive behavior has not been browser-executed; Python response validation,
package checks, and image inspection are complete. The source script is frozen at
SHA256 `6cc8f7b104ad6c327e600c7e25a9f71798236bf672818a6dec455b16e9d116f3`.
