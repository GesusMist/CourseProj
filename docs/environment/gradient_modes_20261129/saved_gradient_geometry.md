# Saved-gradient mode study — November 29, 2026

This is a retrospective CPU analysis of pinned native tensors from one development case (`official_899_start8`, seed 0, step 30). No model/decoder forward or solver step was run. The full derivative is a computed native-precision quantity, not known ground truth.

The direct path is exactly the existing `stop_gradient_denoiser` path: multiply the saved clean-space gradient by the Euler direct coefficient, cast to BF16, then return FP32. It omits the denoiser Jacobian but retains decoder differentiation.

| Branch | Objective | Direct/full gradient cosine | Direct/full L2 | Direct/model cosine | Component-sum cancellation ratio |
|---|---|---:|---:|---:|---:|
| replay | anchor | 0.087259 | 2.9955 | -0.946047 | 0.164741 |
| replay | combined | 0.091274 | 1.9257 | -0.878881 | 0.249164 |
| hold | anchor | 0.031668 | 2.2137 | -0.909148 | 0.216757 |
| hold | combined | 0.059512 | 3.2624 | -0.954717 | 0.151103 |

The cancellation ratio is `||d + m|| / (||d|| + ||m||)` with the saved components added in FP64 for reporting. It does not locate a numerical fault. Native BF16 addition exactly reconstructs every saved full gradient.

Sixteen clone updates use the unchanged bounded-correction algorithm at steps 0.001 and 0.00025, trust ratio 0.001. All are finite, nonzero and within the realized bound. The updated samples and deltas are saved losslessly with hashes.

All four CPU full-gradient updates at 0.001 exactly reproduce the previously saved GPU clone latents and deltas: **True**. This supports the CPU arithmetic bridge at those four points, not general device independence.

| Branch | Objective | Step | Full/direct realized-update cosine | Direct/full realized-update L2 |
|---|---|---:|---:|---:|
| replay | anchor | 0.00100 | 0.086209 | 1.0038 |
| replay | anchor | 0.00025 | 0.054267 | 1.0769 |
| replay | combined | 0.00100 | 0.072757 | 1.0381 |
| replay | combined | 0.00025 | 0.040779 | 1.0573 |
| hold | anchor | 0.00100 | 0.011952 | 0.5264 |
| hold | anchor | 0.00025 | 0.071548 | 0.9959 |
| hold | combined | 0.00100 | 0.053664 | 0.5084 |
| hold | combined | 0.00025 | 0.043227 | 1.0611 |

Dot products against each saved full anchor/pair/combined derivative are retained separately in the [JSON](saved_gradient_geometry.json). Combined and separately summed predictions need not agree numerically. Actual new losses are explicitly unavailable; they require unchanged-model forward probes at these updated latents. Do not infer an action-quality or final-video ranking from these directions.

Before interpreting the planned GPU response study: verify the original forward/loss state, reproduce the prior full-gradient 0.001 controls, compare realized CPU/GPU updates, keep the other branch fixed for one-branch probes, record quantization/backoff, and preserve every increase as well as decrease. A simultaneous two-branch measurement is a separate test; separate probe loss changes must not simply be added.
