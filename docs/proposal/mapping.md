# Proposal-to-implementation mapping

The original two-page `projectproposal.pdf` was supplied during execution on October 31, 2026. It is archived unchanged as `docs/proposal/projectproposal.pdf`; `SHA256SUMS` records matching source/archive hashes. The actual text was read and confirms the mapping below. New report sources correct the visible citation/bibliography defects; the original remains untouched.

| Preserved commitment | Implementation location / boundary |
|---|---|
| Title and sole author Shi Gu | `reports/milestone2/main.tex` |
| Frozen Ctrl-World backbone | Pinned `third_party/Ctrl-World`; native runner freezes every parameter |
| Small DROID subset | Official example assets; no full dataset download |
| Paired actions, same observation/noise | Completed one-case replay/hold diagnostic with cached encodings, explicit noise and exact equivalence controls |
| Inference-time latent feedback | CPU losses/scheduler helpers; model integration deferred |
| Four main methods M0/M1/M2/M3 | Method configs; B_anchor added as a diagnostic |
| Action, stability, factual quality, cost | CPU metrics, real decoder/noise diagnostics and native/paired cost; action/stability measurement validation pending |
| Five development scenes /15 final cases | Targets only; no fabricated scene counts or held-out execution |
| Four-section approximately four-page midterm | Draft report; investigations cannot be filled without evidence |

The DROID author correction and IRASim/Ctrl-World citation repair apply to new report
sources only. The archived original remains unchanged.
