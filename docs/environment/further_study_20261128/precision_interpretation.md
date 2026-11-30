# Interpretation of the controlled precision diagnostic

Job 3285907 completed on the same frozen development state used by the strict
repeatability checks. The [independent audit](precision_independent_verification.json)
passes 2,322 checks. This validates the saved experiment and arithmetic, not
gradient accuracy or video quality.

The decoder's combined-versus-separate gradient residual remains 0.776% for
replay and 1.030% for hold. For the final latent gradient, the controlled
decomposition is:

| Relative L2 norm, common separately summed-gradient denominator | Replay | Hold |
|---|---:|---:|
| Total residual | 7.854% | 21.833% |
| Response to different incoming clean gradients | 4.318% | 8.145% |
| Numerical response-additivity residual | 8.511% | 24.524% |

The last two quantities are vector components, not additive causal percentages.
They partly cancel: their cosines are −0.400 and −0.478. The response component
includes representation of the explicit FP32 input sum and the subsequent
finite-precision calculation; it does not isolate a kernel or rounding stage.
FP64 bookkeeping and explicit FP32 sums do not constitute an FP32 model
derivative reference or a known true gradient.

Four separate cloned-state probes also measure actual losses after a bounded
correction. Each changes only one branch and holds the other branch's decoded
snapshot fixed. The anchor column below is the mean anchoring objective across
the two branches; total is anchor plus pair loss at weights 1:1.

| Updated branch and correction | Actual anchor change | Actual total change |
|---|---:|---:|
| Replay, anchor only | −0.00001499 | +0.00001359 |
| Replay, combined | +0.00000223 | −0.00004272 |
| Hold, anchor only | +0.00002726 | −0.00010406 |
| Hold, combined | +0.00004777 | −0.00010869 |

Thus, anchoring-only increases anchoring loss on the hold clone despite a
negative first-order prediction. Combined guidance lowers total loss in each
separate branch probe while raising anchoring loss. These probes do not evaluate
the simultaneous two-branch sampler correction, an Euler advance, or final
video outcomes; their measured changes cannot simply be added to infer those.

The RMS trust bound limits latent displacement, not loss increase, and is not a
line search. Finite step size, nonlinear and nonsmooth objectives, and BF16
rounding can affect agreement with first-order predictions. This experiment
does not identify which caused a particular increase, nor attribute it solely
to gradient nonadditivity. The residual percentages are not variability estimates
or universal error bars for subsequent outcomes.

Proceeding to the technical full-rollout repeatability and active-zero-pair
controls is reasonable. If those controls pass, a prespecified quarter-weight
study can empirically compare the fixed, documented numerical implementation.
Local loss increases must remain reported; they do not by themselves invalidate
that exploratory comparison. Keep the primary comparison against independent
anchoring, inspect actual correction losses and final outputs, and retain
realized update sizes/backoffs. No action-accuracy, generalization, or held-out
claim follows from these diagnostics.
