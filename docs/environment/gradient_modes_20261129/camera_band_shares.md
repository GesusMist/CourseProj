# Camera-band shares in saved gradients and updates

Retrospective per-camera spatial distribution of pinned saved gradients and CPU clone deltas, one case/seed/step.

The selected camera is view 1. Each number below is the fraction of squared latent L2 magnitude in that camera band; the other two bands contain the remainder. All five latent temporal slots are included. These are spatial distributions, not image-damage, attention, or causality measurements.

| Branch | Objective | Direct selected-view share | Full selected-view share | Model selected-view share | Direct/full selected-view cosine |
|---|---|---:|---:|---:|---:|
| replay | anchor | 1.000000 | 0.963131 | 0.996099 | 0.088913 |
| replay | combined | 1.000000 | 0.963414 | 0.991603 | 0.092991 |
| hold | anchor | 1.000000 | 0.957393 | 0.992603 | 0.032365 |
| hold | combined | 1.000000 | 0.894159 | 0.990595 | 0.062935 |

Both clean and direct gradients are exactly zero outside the selected camera. All eight direct-mode realized updates are likewise exactly zero outside that band. The full computed gradients and full-mode realized updates have nonzero entries in all three camera bands. No model forward was run here; the next denoiser evaluation can spread the effect of a localized latent update.

| Branch | Objective | Step | Full-update selected-view share | Direct-update selected-view share |
|---|---|---:|---:|---:|
| replay | anchor | 0.00100 | 0.979013 | 1.000000 |
| replay | anchor | 0.00025 | 0.982778 | 1.000000 |
| replay | combined | 0.00100 | 0.990658 | 1.000000 |
| replay | combined | 0.00025 | 0.992298 | 1.000000 |
| hold | anchor | 0.00100 | 0.974568 | 1.000000 |
| hold | anchor | 0.00025 | 0.968645 | 1.000000 |
| hold | combined | 0.00100 | 0.910464 | 1.000000 |
| hold | combined | 0.00025 | 0.931136 | 1.000000 |

Because direct tensors have support only in view 1, the whole-tensor cosine equals the within-view-1 cosine times the square root of the full tensor's view-1 squared-L2 share. This identity was checked independently for gradients and realized deltas. It is an accounting identity, not proof of why the model responds as it does.

See [camera_band_shares.json](camera_band_shares.json) for all three bands, nonzero counts, cosine factorizations, native input hashes and numerical cross-checks. The earlier geometry artifacts are unchanged.
