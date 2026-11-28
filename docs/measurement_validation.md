# Measurement scope for Milestone 2

The completed human review covers 12 initial-view tasks from four official DROID
episodes. The raw working file is preserved. `docs/review_ingestion.md` and
`annotations/validated_review/normalization_audit.json` distinguish human values,
schema/path repairs, the user's explicit rectangle correction, and assistant mask
restrictions. Human review is not camera calibration or tracker validation.

The frozen locality cohort contains three cases with three user-assigned scene
labels. Physical-site independence is unknown. Each case uses one fixed external
camera region selected only from the recorded initial image and the review:
small wall patches in 899 and 1799, and a bare-table patch in 18599. After erosion,
these cover 2.05%, 1.32%, and 2.22% of their selected images. Broad human polygons
were restricted conservatively by the assistant; these exact smaller masks were
not separately human-certified. Camera stability and absence of future gripper,
object, shadow or illumination changes remain assumptions on these small patches.
Do not extrapolate their scores to whole-scene preservation.

`scripts/evaluate_pilot.py` uses common sequence-safe decoded float RGB values in
[0,1]. Only future slots 1–4 enter scores. Background drift is masked mean absolute
change from the recorded initial image, averaged across replay and hold branches;
pair gap is masked mean absolute replay/hold disagreement. The primary comparison
is matched M2 minus B_anchor within case and seed, then averaged within the
user-assigned scene labels. Any scene bootstrap is descriptive with only three
labels and unverified physical independence, not population significance.

Outside-mask change and temporal difference are descriptive motion checks, not
action accuracy. A repeated-initial-frame control obtains zero background drift
and pair gap by construction, exposing why those scores alone are insufficient.
Replay-only PSNR and RGB Gaussian-window SSIM compare the factual replay branch
with recorded future frames; no recorded hold counterfactual exists. LPIPS is null
because its dependency and weights are not installed. See `docs/pilot_evaluation.md`
for exact normalization, SSIM conventions and aggregation.

Endpoint/action guidance, calibrated displacement error and tracked action
success remain disabled. The review contains useful landmarks, but it is not an
independently validated multi-frame landmark set. No camera calibration, target
projection or tracker accuracy has been invented. Enabling action claims later
requires coordinate and time alignment, target uncertainty, independently reviewed
visible landmarks, tracker median/p90 error and failure rates, and explicit
thresholds on a development validation set. Unknown measurements remain null.

CPU fixtures test algebra, masks, future-slot exclusion, repeated-frame failure,
source provenance, artifacts and scheduler behavior. Real-model guidance evidence
is separate: `docs/environment/guidance_gate.json` records finite nonzero exact
input gradients, bounded updates, zero-strength equivalence and frozen weights.
Passing this implementation gate establishes that guidance runs; it does not
establish a beneficial effect.
