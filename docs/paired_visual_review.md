# Paired diagnostic review

Run `ea79c011d7c106f54e63`, Slurm `3227455`, episode 899/start 8.
This is assistant inspection and automated artifact validation, not human review.
All human-review fields remain unreviewed.

The six unguided controls completed on an A100 40 GB. The artifact validator
rechecks saved hashes, finite arrays, actions/noise, solver traces and comparison
values. Native-versus-adapter, repeated replay and reordered hold comparisons all
have maximum absolute difference 0 in both final latents and sequence-safe decoded
float pixels. Every call has 50 denoiser evaluations and 50 solver advances. Cached
conditioning/history and the frozen model state remain unchanged. Python, NumPy,
Torch CPU/CUDA and dedicated pipeline RNG states are checked per call.

I inspected `docs/environment/paired_review/paired_contact_sheet.png`, containing
all three views and all five slots for factual reference, replay/A, hold/A and
hold/B. The views preserve their recognizable scene layouts with no blank panels
or obvious camera-band swaps. Fine textures are softened in generated images.
The wrist view changes visibly over the replay sequence. This does not establish
landmark accuracy, free-space eligibility, static-camera certification or physical
plausibility. Recorded future frames are references only for factual replay.

All six controls use "Move the robot gripper."; the native parent used "Move the
banana to the right". Equivalence is tested within the neutral-text diagnostic,
not across the two different instructions. The parent observation/history latents
are reused exactly. Factual reference frames are separately re-encoded solely for
the original API's discarded reference panel, never for conditioning or guidance.

The future-only full-image L1 values in `paired_review/summary.json` are descriptive.
For this one case and these draws, shared-noise differences are smaller than the
independent hold-noise comparison in all three views. No unaffected-region mask,
calibrated target or independent tracker is available, so these values establish
neither background stability nor correct action response. Six control calls are
one case, shared seed 20261031 plus independent hold seed 20261032, with unknown
physical-scene identity. They do not test guidance efficacy.
