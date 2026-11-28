# Native reproduction visual inspection

October 31, 2026. Reviewer: AI assistant; **no human review or human ratings**.
Run: `2bd76594ca8e5b086ea8`, job `3227445`, case 899/start 8, seed 20261031.

Inspected every displayed slot/view in
`docs/environment/native_review/native_decoder_contact_sheet.png`, generated from
the validated lossless arrays. Original frames, VAE-reconstructed reference frames,
legacy generated frames and sequence-safe re-decodes are separately labeled. Slot 0
is current time; slots 1–4 are future relative to the observed input.

The three views preserve the expected scene/layout; the wrist view differs from
both exterior cameras. The model output contains the robot and tabletop objects
with softened fine textures. No blank/corrupt output or view-order swap is apparent
in this contact sheet. This supports a functioning native first-chunk reproduction,
not an action-adherence score, quality ranking, physical-causality claim or independent
human assessment. Fine geometry and tiny motions require more careful annotation.

Both repeated outputs have exactly equal saved float32 latent representations and
uint8 generated pixels. Noise and condition hashes also match. All frozen parameters
and buffers retain their pre-run hash. Array dimensions/finite values, exported-video
decoding, artifact sizes and checksums passed. These checks are saved in the run.

Legacy/safe differences are decoder-only: both rows use identical unguided latents.
Their difference is measurable; no decoder superiority or latent-guidance benefit is
claimed. The future-slot table uses raw VAE values before display clamping.

G0 is satisfied at this limited scope. G2/G3 scientific guidance gates and independent
human evaluation remain incomplete. The native source snapshot matches the run's
exact source digest: `artifacts/native_source_2bd76594ca8e5b086ea8.json`.
