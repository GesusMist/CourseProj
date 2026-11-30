# Research positioning for the final presentation

Verified **November 29, 2026 (America/Chicago)** from the primary sources linked
below. This is a focused literature refresh and interpretation note, not a
systematic review, a reproduction of these papers, or submission-ready claims
about an unperformed final study. It supplements the unchanged
[November 27 note](../../research_update_20261127.md).

The project remains relevant to current work: the open question is whether
sampling-time feedback improves a frozen model's useful behavior. Its strongest
current contribution is the controlled comparison against independent anchoring,
including a reproducible negative result. The latest project experiment did not
show a paired-guidance advantage on the measured background outcomes. It did not
measure physical action accuracy. See the [completed findings](../../further_study_findings_20261128.md).

## Five sources most useful for the presentation

Dates below are arXiv submission/revision dates, not assumed conference acceptance.
Each entry distinguishes the authors' method from an implication for our study.

| Source and verified version | What the primary source establishes | Implication and transfer limit for this project |
|---|---|---|
| **GuidedWAM: Training-Free Energy Guidance for World Action Models in Autonomous Driving**, Xiyan Su et al. **v1, November 5, 2026; preprint.** [Record](https://arxiv.org/abs/2611.07912v1), [method §§3.2–3.3 and limitations §5](https://arxiv.org/html/2611.07912v1). | Frozen driving models receive analytic energy gradients on detached clean-action estimates. The method omits the network Jacobian and uses noise scheduling, per-energy normalization and bounded velocity corrections. | Training-free guidance is already an active research direction. Its action-coordinate formulation differs from our decoded-video losses and reverse-mode derivative. Neither its coefficients nor its reported speedup transfer to our sampler. Weighted objectives can still conflict; useful final behavior needs measurement. |
| **Learning What Actions Change: Action Effect Matching for Dynamics-Faithful World Models**, John Won, Yonghoon Dong and Jinwoo Shin. **v1, November 19, 2026; preprint.** [Record](https://arxiv.org/abs/2611.25980v1), [method §§3.1–3.3](https://arxiv.org/html/2611.25980v1). | AFFECT trains a world model to match visual effects associated with logged action perturbations. The feature encoders are frozen, but the world model is trained. Its experiments include DROID and ALOHA-2 settings. | Action sensitivity deserves its own evaluation; visually plausible or stable predictions are insufficient. This is not an inference-only addition compatible with our frozen-model contract. Sharing random noise between two generated futures does not supply the observed perturbation/outcome supervision used here. |
| **WorldOracle: Benchmarking Action-Conditioned World Models against Real-World Executions**, Haoyi Duan et al. **v1, October 13; latest observed v5, November 15, 2026; preprint.** [Record](https://arxiv.org/abs/2610.18826v5), [metrics §3.2 and training Appendix E](https://arxiv.org/html/2610.18826v5). | Evaluates predicted rollouts against real executions through task state, interaction alignment, interaction-region fidelity and reference-grounded multi-view scores. Robot-oriented models are adapted to the benchmark embodiments. | Keep background stability separate from foreground/action fidelity. A real replay future can support factual comparisons; it cannot be used as the truth for a different hold action. Published Ctrl-World benchmark scores are not measurements of our unchanged DROID checkpoint. |
| **WorldSimProbe: Diagnosing Simulator Faithfulness in Action-Conditioned World Models for Embodied Manipulation**, Peterson Co et al. **v1, August 10, 2026; preprint.** [Record](https://arxiv.org/abs/2608.09298v1), [evaluation Appendix B.3 and setup C.1](https://arxiv.org/html/2608.09298v1). | Uses controlled simulator references to test whether actions produce corresponding robot motion and environment responses. Its robot-masked flow alignment uses pretrained segmentation/flow, reference-arm masks, matched times and two-second windows at 5 Hz. Models are trained per platform. | Comparing factual replay motion to its observed reference is useful in principle. Our five-slot native clips do not reproduce its two-second windows, evaluator validation or simulator references for counterfactuals. A shorter classical-flow diagnostic must be separately named and validated; it is not this benchmark's score or calibrated action accuracy. |
| **RoboProbe: Benchmarking Physical Plausibility of Robot World Models**, Zhuoying Yang, Jiachen Ni, Yichen Guo, Xiaoshan Wu and Mengyu Wang. **v1, November 24, 2026; preprint.** [Record](https://arxiv.org/abs/2611.32152v1), [methods §3.1, human labels §9.3 and coverage §9.4](https://arxiv.org/html/2611.32152v1). | Combines segmentation, tracking, geometry or appearance evidence with targeted VLM reasoning for five physical-violation categories. It validates against human labels and reports metric-specific exclusions and abstention. | A visual assistant's judgment should be labeled as model-assisted evidence, not independent human truth. Report ambiguous or untrackable cases and the denominator. Physical plausibility is also distinct from following the specified action; adopting an unvalidated judge would not close our action-measurement gap. |

RoboProbe and WorldSimProbe are additions to the November 27 note, not claims
that they were published since that note. Direct records still show the listed
versions on this check. Focused searches also inspected action-conditioned
world-model evaluation and inference-time guidance; search coverage does not
justify claiming that no other relevant paper exists.

## Presentation interpretation

The following are **our inferences and recommended framing**, not conclusions
proved by the cited papers about our checkpoint:

- State the precise question: does explicitly coupling two action-conditioned
  futures add value beyond preserving each background independently?
- State the measured answer: on three development windows and two seeds,
  quarter-weight pairing reduces the disadvantage of full-weight pairing but
  remains worse than anchoring on average for drift and pair disagreement.
- Describe the contribution as an audited comparison, numerical controls and
  evidence about limitations of this simple locality objective. Do not claim a
  new state of the art, the first training-free guidance, or newly learned physics.
- Separate three concepts throughout the talk: stable background, plausible robot
  appearance, and correct action response. None is a substitute for the others.
- For the final-day motion pilot, freeze selection and failure handling, retain
  ambiguous cases, compare only factual replay with observed futures, and call
  any unvalidated tracker/flow result a diagnostic proxy. Leave hold accuracy
  unavailable without an appropriate reference. Image-space hold drift can still
  be descriptive under the static-camera assumption.

The frozen backbone itself is **Ctrl-World** by Yanjiang Guo, Lucy Xiaoyang Shi,
Jianyu Chen and Chelsea Finn: [primary record](https://arxiv.org/abs/2510.10125v3),
initial submission October 11, 2025, latest observed revision March 1, 2026.
Its authors study multi-view action-conditioned robot prediction. Our narrow
five-slot development experiment should not inherit their long-horizon or policy
claims without corresponding experiments.

This refresh changes no generator, dataset, evaluator, protocol or historical
result. It creates no new human review, calibration, held-out evaluation or claim
of literature-wide priority.
