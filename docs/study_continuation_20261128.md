# Development continuation — November 28, 2026

The user authorized further study with approximately 9,000 service units and
requested a project ZIP first. The ZIP was completed and verified before changing
the study source or allocation configuration. It captures the previous state,
including the failed strict attempt; its records must not be replaced by new
successful results.

The matching live allocation has 9,303.45 SU. The configured account is now
`142684264336`; the earlier `142684268708` account had only 9.20 SU. This explicit
user-authorized switch is recorded in the budget evidence. At the verified rate
of 135 SU/hour for one A100, four CPUs and 24 GiB, the first thirty-minute retry
reserves at most 67.5 SU. The conservative cumulative reservation cap increases
from eight to ten GPU-hours, a bounded increment of at most 270 SU. Earlier
reservations are retained; actual runtime remains a separate accounting measure.

## First experiment

Repeat the November 27 strict diagnostic with sufficient loading time: thirty
minutes of allocation, 1,500 seconds of soft runtime, and ninety seconds reserved
for cleanup. Pin the prior failure record and the original successful fixed-state
snapshot. Retain the same input case, seed, camera, pre-step-30 latents, cuBLAS
workspace, deterministic flags, three technical repetitions, and two branches.
Add startup timing observations without changing the gradient or sampling math.
Preserve the two November 27 configurations and all existing output directories.

Report exact native tensor identity, forward changes relative to the original
default snapshot, decoder and denoiser repeat discrepancies, zero-pair versus
anchor agreement, objective directions, and rounded bounded-correction summaries.
Software checks and source/input hashes must pass before submission. Scheduler
completion alone does not validate the experiment. Save any failure and its cost.

## Conditional next step

If strict gradients repeat within the first process, run the same calculation in
a separate process with the same inputs, numerical configuration, and source.
Compare saved forwards, incoming gradients, full gradients, and hypothetical
bounded corrections, retaining both runs. This addresses a different question
from three repeated calls in one process. If variation persists or an operation
is unsupported, inspect that evidence before undertaking an outcome sweep.

Repeatability at one fixed state does not demonstrate repeatable full rollouts.
A subsequent full-rollout control is required before interpreting small
pair-weight effects. The proposed three-case/two-seed relative-pair-weight matrix
in the previous findings remains exploratory and has not been run. There is no
automatic transition to final testing, calibrated action guidance, or training.

All work remains Phase 2 development. The final holdout stays unused. The
assistant motion review remains uncertain and cannot rank action accuracy.

## Recorded result and subsequent decision

Jobs 3285902 and 3285904 completed, and all 82 saved native tensors match between
fresh processes on fc024. Independent audits pass 988 and 1,491 checks. The
original state/forwards, frozen weights, and executed source were preserved.
Both jobs together used 585 allocated seconds; conservative reservations total
nine hours. No project GPU job remains active.

Repeatable combined-versus-separate gradient residuals remain 7.85% replay and
21.83% hold. Two independent CPU analyses show higher-precision final addition of
the same saved BF16 components does not remove that discrepancy. The next
controlled derivative check should separate incoming-clean-gradient differences
from denoiser VJP precision before outcome tuning. This is a post-diagnostic
decision, not a retroactive change to either completed experiment. See the
[full findings](continuation_findings_20261128.md).
