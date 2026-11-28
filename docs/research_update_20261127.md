# Research update and next diagnostic study

Checked **November 27, 2026 (America/Chicago)**. This is a working research note,
not submission prose or a new experimental result. It supplements the historical
[literature register](literature.md). The November 1 report and bibliography remain
frozen. Source existence and author-reported results do not establish reproduction,
independent validation, or novelty of this project.

## Current question and evidence

The study asks whether coupling two futures under different actions helps a frozen
Ctrl-World model beyond guiding each future independently. The completed
locality-only study compares M0, B_anchor and M2. It finds higher masked drift for
M2 than B_anchor at the original schedule, a mixed agreement–drift tradeoff under
the late-step omission, and unresolved guided-repeat variability. Action accuracy
is unmeasured. These observations motivate diagnosis before a larger campaign;
they do not identify its mechanism. See [status](../STATUS.md),
[measurement limits](measurement_validation.md), and
[campaign results](environment/campaign_comparison/campaign_comparison.json).

## Verified recent primary sources

All rows were accessed on the check date above. Dates are the primary arXiv
submission/revision dates. Except for the stated workshop presentation, no
conference acceptance is inferred. Verification covers metadata and the indicated
passages, not reproduction of experiments or a complete independent paper audit.

| Work and authors | Version, date and status | Primary evidence checked | Direct relevance and non-equivalence |
|---|---|---|---|
| **WorldOracle: Benchmarking Action-Conditioned World Models against Real-World Executions** — Haoyi Duan et al. | v1: Oct 13; v5: Nov 15, 2026. Preprint. | [Record](https://arxiv.org/abs/2610.18826v5); [paper](https://arxiv.org/html/2610.18826v5), evaluation definitions and training details. | Measures outcomes, interaction regions and reference-aligned robot appearance across views. Supports independent foreground checks. Its robot models are adapted to benchmark embodiments; reported Ctrl-World scores cannot be transferred to our frozen DROID checkpoint. Its cross-view score is reference-grounded, not a direct geometric-consistency proof. |
| **GuidedWAM: Training-Free Energy Guidance for World Action Models in Autonomous Driving** — Xiyan Su, Finn Rasmus Schäfer, Hojun Lim, Frank Diermeyer, Johannes Betz, Markus Lienkamp. | v1: Nov 5, 2026. Preprint. | [Record](https://arxiv.org/abs/2611.07912v1); [paper](https://arxiv.org/html/2611.07912v1), §§3.2–3.3. | Guides frozen flow-based driving action generators using analytic energies. Motivates a labeled approximation, separate loss scaling and schedule tests. It does not validate our pixel losses, Euler video sampler, or paired locality hypothesis. |
| **Learning What Actions Change: Action Effect Matching for Dynamics-Faithful World Models** — John Won, Yonghoon Dong, Jinwoo Shin. | v1: Nov 19, 2026. Preprint. | [Record](https://arxiv.org/abs/2611.25980v1); [paper](https://arxiv.org/html/2611.25980v1), §§3.1–3.3. | AFFECT trains with logged action perturbations to match their visual effects, including DROID experiments. Motivates measuring response to action changes separately from reconstruction. It needs training and suitable interaction data, so is not a drop-in method under our frozen-model contract. |
| **Does Your World Model Know Actions Have Consequences?** — Ayush Gaggar, Jared Berry, Todd D. Murphey. | v1: Nov 11, 2026. CoRL 2026 “Do Robots Need World Models?” workshop presentation, as stated in the record. | [Record](https://arxiv.org/abs/2611.15048v1); [paper](https://arxiv.org/html/2611.15048v1), §§2–3 and Appendix A. | Separates state error from error in action sensitivity. Its perturbation metric needs true perturbed outcomes; its experiments also use a learned state probe. Our generated branch differences alone cannot supply that accuracy metric or justify a causal-correctness claim. |
| **Was the Model Given the Right Action? Auditing and Repairing Action Interfaces in Navigation World Models** — Ajmain Istiak Apon, Md Mehedi Hasan, Sejuti Rahman. | v1: Nov 25, 2026. Preprint. | [Record](https://arxiv.org/abs/2611.34739v1), abstract and submission history. | ActRosetta identifies interacting differences between training and rollout action preparation in navigation models. Supports retaining our timing, normalization and coordinate checks before interpreting failures. It establishes no Ctrl-World defect; detailed implementation and transfer to our interface were not reproduced. |

This selection updates the evidence most relevant to the next experiment. It is
not a claim that every paper available by November 27 was reviewed.

## What transfers to our sampler

GuidedWAM drops the network Jacobian from the clean-estimate derivative, normalizes
each energy gradient before combining them, uses a window over noise level, and
bounds corrections using a fixed initial velocity reference. Its equations are
for flow-action coordinates. Its result motivates testing these choices, not
copying their coefficients into our Euler sampler. [Method §§3.2–3.3](https://arxiv.org/html/2611.07912v1).

Our [implemented gradient](../src/causal_guidance/sampling/guided.py) uses the
scheduler's clean estimate `z_clean = a*z + b*v(z)`. For zero-churn Euler
`v_prediction`, `a = 1/(1+sigma^2)` and `b = -sigma/sqrt(1+sigma^2)`. If
`h = dL/dz_clean` includes the temporal decoder derivative, the chain rule gives
`g_exact = a*h + b*J_v^T*h`. The existing `stop_gradient_denoiser` option retains
`a*h` and omits the model term. It is an approximation, even though model weights
remain frozen in both cases. It still needs decoder differentiation; a driving
action-energy overhead figure cannot be reused as our video-guidance cost.

The current correction normalizes the **combined** per-branch gradient to a
relative latent-RMS step, then checks the realized model-dtype trust bound.
This differs from normalizing each objective first. Therefore a common scalar
multiplier on nonzero loss weights mostly cancels before dtype effects; changing
the anchor/pair ratio changes the direction, while `step_size` controls the
requested correction magnitude. Changing normalization defines another method and
must receive a separate configuration and comparison.

## Hypotheses to test, not explanations already established

At the same pre-update latent pair, define unweighted gradients
`g_anchor = dL_anchor/dz` and `g_pair = dL_pair/dz`, using the existing branch-average
and pixel reductions. Test three possibilities:

1. **Gradient conflict:** a negative dot product means the pair-only descent
   direction locally opposes anchoring. It does not imply that their weighted
   sum increases anchor loss; the anchor term may dominate.
2. **Competition for a fixed update magnitude:** even without a negative dot
   product, normalizing their sum can rotate the correction away from anchor-only
   descent. For a small realized update `delta`, compare the first-order prediction
   `dot(g_anchor, delta)` with the measured anchor-loss change. This is a local
   calculation, not a guarantee about the final rollout.
3. **Numerics or subsequent denoising:** backward variation, BF16 rounding and
   later denoising may obscure local effects. Neither conflict nor quantization
   has yet been established as the cause of the archived result.

The triangle-inequality bound `L_pair <= 2*L_anchor` under the shared fixed mask
also makes redundancy plausible. It bounds values, not latent-gradient alignment
or final image quality. Record this as an analytical observation, not a new result.

## Planned diagnostic and evaluation order

Use a prespecified subset of existing development inputs and preserve the holdout.
Freeze its cases, seeds and diagnostic settings before inspecting new outputs.

1. **Repeated same-state gradients.** Cache identical current latents, actions,
   conditioning, masks and scheduler sigma. Recompute gradients without advancing
   the sampler. Record repeat differences, backend settings, input hashes and
   dtype. Separately compute anchor, pair and combined gradients; check their
   recomposition with an explicit precision tolerance, rather than expecting
   bitwise addition to commute with BF16 rounding.
2. **Local corrections.** Record per-branch norms, anchor/pair cosine, weighted
   contributions, exact/detached cosine and relative difference, requested and
   realized delta RMS, fraction of changed latent entries and trust backoffs.
   Re-evaluate each loss after corrections from the same old states. Sweep a few
   smaller diagnostic steps; L1 kinks or quantization can invalidate a smooth
   finite-difference argument. Keep zero-gradient cases explicit.
3. **Complete matched rollouts.** Only after the diagnostic is interpretable,
   compare M0, B_anchor and M2 with the same decoder and equal guidance-step
   opportunities. Treat gradient mode, normalization and timing as separate
   ablations. Log sigma, not only step number. Include repeated executions and
   measured denoiser/decoder counts, latency and memory; identical step counts
   do not by themselves establish equal cost.
4. **Independent response evaluation.** Recheck the [action interface](action_interface.md).
   Validate landmarks/tracking and projection uncertainty against observed data
   and independently reviewed frames before enabling action-error claims. Report
   factual replay quality, robot/foreground artifacts, hold drift and measurable
   action response separately from background drift and pair agreement. Retain
   repeated-frame, same-action and branch-swap controls, plus failure denominators.
   Without validated counterfactual targets, label branch differences as model
   sensitivity, not counterfactual accuracy.
5. **Decision before expansion.** If pairing adds no benefit beyond anchoring
   outside repeat variability, preserve that negative result and stop broad tuning.
   If a tradeoff survives, freeze its development-selected settings and independent
   metrics before any final evaluation. A stronger claim requires maintained action
   response and visual validity, not only a lower optimized loss. Physical scene
   independence remains a separate requirement from more windows or seeds.

This note authorizes no new training, backbone replacement or held-out run. Actual
implementation, job completion and diagnostic findings belong in the live status
and experiment ledger; no planned measurement above is marked complete here.
