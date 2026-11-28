# Remaining dependencies and scope limits

The 12 human review tasks are complete. The review normalization, original three-case
cohort, expanded 15-input study and real-model gradient smoke are available. The earlier missing
review/integrated-guidance blockers are resolved for the **locality-only** scope.
See `STATUS.md` for matrix and report state rather than treating the
October 31 blocked snapshot as current.

1. **Action measurements and full action guidance remain unavailable.** There is
   no verified camera calibration, projected target uncertainty or validated
   multi-frame tracker. Initial-view landmark annotations do not supply these.
   M1/M3 and action-adherence claims remain disabled.
2. **Generalization is unmeasured.** The archived baseline has three windows;
   the completed expansion adds temporal windows and published initial layouts.
   Episode IDs, user-assigned scene labels and layouts do not establish independent
   physical setups. Masks cover only small external-view regions and assume those
   regions remain unaffected. No final holdout has been consumed; the final
   protocol remains unfrozen.
3. **Coursework author review remains necessary.** The actual Fall 2026 course
   AI policy, deadline and reference-page rules are unavailable. The user has
   confirmed the CVPR template; the report now uses the official CVPR 2026 files
   and preserves the supplied proposal's wording style where scientifically valid.
   The report and evidence package are prepared for the author, not submitted.
   Code, analysis and writing assistance are disclosed in submission notes.
4. **Small numerical differences need qualification.** Strength campaigns have
   identical saved input arrays and first-update forward loss scalars, but their
   saved backward gradients differ. The November 27 fixed-state diagnostic
   confirms exact repeated forwards but up to 9.574% relative L2 discrepancy in
   full latent gradients with a fixed incoming denoiser gradient. Direct/model
   cancellation increases relative sensitivity; the responsible operation is
   unresolved. A strict follow-up was interrupted during loading, so it provides
   no strict gradient result. A same-setting
   technical repeat reproduces M0 exactly while guided outputs vary; one repeat
   cannot estimate a full variability distribution. Published initial snapshots
   have no validated factual future and receive no factual PSNR/SSIM scores.
5. **November 28 budget authorization resolves the earlier compute blocker.**
   The user authorized continuation with approximately 9,000 SU; the matching
   allocation has 9,303.45 SU. An initial bounded increase changes the cumulative
   reservation cap from eight to ten GPU-hours. Earlier reservations remain
   counted. The first strict retry reserves thirty minutes / at most 67.5 SU.
   Actual allocated use through November 27 was 2.857778 GPU-hours; consult the
   newest status/accounting for later jobs. This authorization does not change
   the development-only scope or the requirements for action accuracy.

The thirty-frame November 27 motion package has separate assistant labels:
ten approximate visible landmarks, twenty ambiguous, and no eligible replay
direction scores under the operational uncertainty rule. None of these labels is
a human review or calibrated confidence interval. Manual image-space endpoint
validation can proceed without claiming physical action guidance. See
[new findings](continuation_findings_20261127.md).

Native G0 and paired equivalence controls are retained in runs
`2bd76594ca8e5b086ea8` and `ea79c011d7c106f54e63`. Their one-case scope is unchanged.
The original proposal is archived byte-for-byte with checksums under `docs/proposal/`.

The command sandbox fails before execution because `/home/shig/.codex` crosses a
writable symlink. Approved project-scoped escalated commands were used; no global
permissions, symlinks, credentials or network configuration were altered.
