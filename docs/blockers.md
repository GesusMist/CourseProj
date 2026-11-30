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
   physical setups. The historical masks covered small external-view regions; the November 30
   user masks cover 33.98–80.66% of each external camera. Their being unaffected
   across each full action/horizon still requires independent validation. No final holdout has been consumed; the final
   protocol remains unfrozen.
3. **Coursework author review remains necessary.** The actual Fall 2026 course
   AI policy, deadline and reference-page rules are unavailable. The user has
   confirmed the CVPR template; the report now uses the official CVPR 2026 files
   and preserves the supplied proposal's wording style where scientifically valid.
   The report and evidence package are prepared for the author, not submitted.
   Code, analysis and writing assistance are disclosed in submission notes.
4. **Numerical reliability is better characterized; the scientific limitation remains.**
   Historical default-backend guided repeats differ. Strict November 28 controls
   reproduce 82 fixed-state tensors, then all 39 saved complete-rollout arrays on
   one case/seed. Matrix zero-pair recovery matches anchoring exactly across six
   units (90 arrays). These resolve the measured controls on the tested hardware,
   not all numerical accuracy or cross-device questions. Combined-versus-separate
   derivatives still differ, and local corrections sometimes increase their own
   objective. No higher-precision derivative ground truth or single causal kernel
   was established. The completed three-window/two-seed weight comparison shows
   that quarter-weight pairing improves over full weight but still averages worse
   drift and disagreement than anchoring. Independent action measurement, not broad
   tuning of the same objective, is the next evidence dependency. See
   [completed findings](further_study_findings_20261128.md).
5. **November 28 accounting snapshot under the existing compute authorization.**
   The user authorized approximately 9,000 SU. The local cumulative reservation
   cap was raised first to ten, then fourteen GPU-hours; earlier reservations stay
   counted. At the end of November 28, reservations were 12.5 hours and actual cumulative allocation was
   3.701944 GPU-hours. This seven-job further-study round used 2,454 seconds,
   approximately 92.025 SU at the verified resource rate. Including the two earlier
   strict November 28 diagnostics, that day’s estimate was 113.9625 SU. These are
   elapsed-time estimates, not posted billing. No project job remains active.
   The authorization does not change development-only scope or action-measurement
   requirements. Any new campaign still needs the normal preflight and evidence gates.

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


November 29 update: fixed geometric mask checks retain the negative mean pairing
result, and alternate-camera inspection does not supply a validated motion score.
The new full-versus-detached gradient response study also gives no reliable local
fix: 3/8 versus 5/8 active-loss decreases in dependent single-branch probes on one
state. The current full suite passes 255 tests and the native audit passes 3,350
checks. All jobs are terminal. This round used approximately 15.75 SU; reservations
are now 13/14 hours and cumulative allocation is 3.818611 GPU-hours. This resolves
no action-calibration or physical-scene generalization requirement. See
[completed study](study_continuation_20261129.md).

November 30 update: genuine five-second continuations are complete for one prior
case/seed, with separate branch histories, exact first-chunk controls and active
zero-pair recovery. The 268-test suite and 3,190-check native audit pass. This
resolves longer-video availability, not the action-calibration or generalization
limits. The longer replay includes orientation/gripper changes and the original
small mask is not independently validated as unaffected over that horizon.
Reservations are 13.5/14 hours; cumulative allocation is 4.0625 GPU-hours. All
jobs are terminal. See [findings](long_rollout_study_20261130.md).


November 30 user-region update: all 15 inputs now use exact user drawings for revised evaluation, with same-camera propagation across related windows. A new two-camera guided study completed18 scientific pairs plus2 controls. New anchoring lowers background error relative to its old generation, but raises disagreement; full/quarter pairing still have higher background error than new anchoring in all 6 units. All277 CPU tests and the 5,611-check native audit pass. Region choice is now explicit, but source-footage/output-informed selection is exploratory and propagation is not independent stability certification. New clips remain1 second. This round used993 seconds/~37.2375SU; cumulative actual allocation4.338333 hours and conservative reservations14/14 hours. All jobs terminal. Read the [current study](user_background_study_20261130.md).
