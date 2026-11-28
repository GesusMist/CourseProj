# Source and implementation audit of `codex.md`

**Audit date:** October 31, 2026.  
**Reviewed materials:** the supplied `codex.md`, the two-page `projectproposal.pdf`, the user's Milestone 2 instructions, public primary literature, official HPRC documentation, and selected upstream source files.  
**Output:** revised `codex.md`. The archived proposal PDF was not edited.

## Conclusion and evidence limits

The ten named references have identifiable primary-source records. The audit found a bibliographic error, unsupported contextual wording, misleading literature distinctions, and an implementation issue that could confound experiments. Those issues have been corrected or explicitly qualified in the revised instruction file.

This is a source/code audit, not a successful execution of the project. No FASTER login, Slurm submission, GPU experiment, checkpoint execution, real-video decoder comparison, or model-gradient integration test was performed. The proposed optimization method, tracker, GPU memory fit, runtime, and gains remain unvalidated experimentally. No audit can guarantee the absence of every possible error.

## Changes made

| Finding | Evidence / classification | Revision |
|---|---|---|
| Proposal bibliography lists “S. Singh” as DROID's sixth author. | Official RSS author list instead gives Siddharth Karamcheti. Bibliographic error. | Added explicit correction and official BibTeX source; do not propagate the error to the midterm. |
| Proposal Related Work shows `[1?]`. | Visible in the supplied PDF. Unresolved reference. | Require the new report to use verified IRASim and Ctrl-World keys. |
| Earlier brief asserted a prior “prose-only method constraint.” | Not established by the supplied materials. Unsupported context. | Removed the assertion; actual future course rules take precedence. |
| Brief unnecessarily named an unrelated project as a repository warning. | Unrelated conversation context, not this proposal. | Replaced it with a generic instruction to protect unrelated projects. |
| “MUST by Milestone 2” could look like instructor-authored requirements. | The user supplied a four-section suggested structure, not this engineering checklist. | Renamed and explicitly labeled the checklist, pilot sizes, resource caps, and final deliverables as recommended planning decisions. |
| WMReward was not sufficiently distinguished from methods requiring newly trained rewards. | Its primary paper describes use of a pretrained model without additional training. | Narrowed the novelty claim; no-new-training alone is not a distinction. |
| Twin Rollouts and OneWorld were still labeled inaccessible/unverified. | Primary material was retrieved during this audit. | Updated status and documented the supported scope of each comparison. |
| Native view/time decoding instructions were ambiguous and potentially contradictory. | Pinned code flattens views and time before seven-frame temporal decoding despite five frames per view. | Added separate legacy reproduction and common sequence-safe decoding, plus explicit control tests. |
| Scheduler formula lacked an explicit churn boundary. | Diffusers v0.34.0 source has churn-dependent behavior. | Specified zero-churn Euler assumptions and required comparison against the actual loaded scheduler. |
| A tiny gradient step was described too universally as reducing the objective. | A general monotonicity guarantee is inappropriate for nonsmooth, clipped, mixed-precision execution. | Restricted the assertion to suitable smooth test fixtures; real runs must log actual behavior. |
| Scratch wording could imply archival durability. | HPRC says scratch is not backed up or for long-term storage. | Reworded it as working storage and retained the backup requirement. |

## Publication verification register

This table records what was verified, not a claim of reproducing published results. Full primary pointers and access boundaries are in Section 16 of the revised brief.

| Reference | Verified identity / publication stage | Verification boundary |
|---|---|---|
| IRASim | ICCV 2025; pp. 9834–9844. | Authors' project and indexed official publisher/proceedings metadata; detailed implementation not reproduced. |
| Ctrl-World | arXiv:2510.10125; ICLR 2026. | Primary paper/project and pinned implementation. |
| CoCo | arXiv:2608.04653, 2026. | Primary abstract and relevant training-method text. |
| TITAN-Guide | arXiv:2508.00289; ICCV 2025, pp. 16662–16671. | Primary method text; forward-gradient technique, not our proposed exact reverse-mode implementation. |
| WorldForge | arXiv:2509.15130; CVPR 2026, pp. 40352–40363. | Primary method text and indexed official proceedings metadata. |
| WMReward | arXiv:2601.10553; CVPR 2026, pp. 16118–16129. | Relevant primary reward/method passages; not a newly trained reward-model distinction. |
| Twin Rollouts | arXiv:2608.08982v1, 2026. | PDF and selected rendered pages; includes a minimal illustration, not a completed full-scale video study. |
| OneWorld | arXiv:2609.30946v1, 2026. | Relevant method passages; interpreter training and independent branch noise are explicit. |
| DROID | Robotics: Science and Systems, 2024. | Official author list and BibTeX; correction noted above. |
| LPIPS | CVPR 2018; pp. 586–595. | Official proceedings/publisher metadata; runtime preprocessing still needs testing. |

Some CVF pages rejected direct access. The audit used accessible primary author/arXiv text and indexed official proceedings records for those entries. The file now discloses this rather than suggesting that every publisher PDF was retrieved. Publication existence, method correctness, and novelty are separate questions.

## Decoder finding: why the experiment specification changed

Inspected Ctrl-World revision:

`99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`

Relevant code:

`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/scripts/rollout_replay_traj.py`

`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/config.py`

`https://github.com/huggingface/diffusers/blob/v0.34.0/src/diffusers/models/autoencoders/autoencoder_kl_temporal_decoder.py`

For one three-view, five-frame sample, flattening view and time yields 15 elements. The default seven-element chunks have lengths `[7, 7, 1]`; their respective numbers of represented cameras are `[2, 2, 1]`. The decoder is told that each chunk is one temporal sequence. This boundary crossing follows from the source and a small indexing fixture, not from visual inspection of model outputs.

The revised plan therefore preserves the original code path for reproduction, then uses the same sequence-safe decoder for every scientific comparison. Identical unguided latents must also be decoded both ways as a separate diagnostic. A decoder-only improvement must never be attributed to latent guidance. Zero-guidance equality is tested using matched decoding, not between intentionally different decoders.

Whether this issue noticeably degrades actual videos remains a runtime question.

## FASTER and implementation details

The official hardware table supports the brief's A100 40 GB, A40 48 GB, T4 16 GB, and A10/A30 24 GB specifications. Official documentation also supports the Slurm/GRES pattern, scratch-based environment advice, and compute-node WebProxy handling. Actual account authorization, module availability, queue limits, driver compatibility, and job success have not been checked on the user's account.

The upstream dependency pins are torch 2.7.1, diffusers 0.34.0, and transformers 4.48.1. These are verified declarations, not proof that the proposed environment has been installed. The one-GPU setting, eight-GPU-hour interim cap, one-hour example job, guidance schedule, and experiment matrix are adjustable recommendations, not HPRC limits or promised costs.

## Local checks actually performed

Four Bash examples passed `bash -n`; the one YAML example parsed successfully. Markdown fences were balanced, all 30 local source labels resolved, and all ten Milestone 2 checklist IDs were retained. These are document/static checks, not application validation.

Experiment-count arithmetic was checked: 18 paired runs in the smaller locality pilot, 60 in the expanded locality pilot, 100 in the five-method development matrix, and 360 in the four-method final matrix. Each pair produces two branch videos; extra diagnostics and retries are additional.

A synthetic view/frame index check confirmed the decoder-boundary calculation above. No synthetic test output is presented as a generated-video result.

## Remaining execution-dependent questions

The revised file deliberately leaves the following unresolved until measured: whether the model runs under the actual FASTER environment; whether exact paired gradients fit available VRAM; whether camera calibration and tracking are adequate; which guidance steps/strengths are useful; how much extra computation is needed; and whether pairing improves on independent guidance. Novelty and experimental success are not guaranteed by the bibliography audit.

Use the revised `codex.md` as the implementation brief. Retain this audit with it so later work does not silently reintroduce the unsupported claims or mix source-level verification with experimental completion.
