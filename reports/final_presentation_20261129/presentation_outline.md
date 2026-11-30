# Final presentation evidence outline

Author-review draft, November29,2026. Assumed8–10 minutes;9 main slides plus6 backups. No coursework submission.

| Slide | Purpose | Evidence / boundary |
|---|---|---|
| 1 | Training-Free Causal Guidance | Shi Gu · Texas A&M University · Author review pending |
| 2 | Same observation. Two action-conditioned futures. | Ctrl-World: Guo et al., arXiv:2510.10125v3 · DROID examples · native run/cached inputs |
| 3 | The baseline is the central scientific control | Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json |
| 4 | Six comparison units; strong technical controls | Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json |
| 5 | Weaker pairing helps, but anchoring still wins on drift | Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json |
| 6 | Agreement between futures is a separate outcome | Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json |
| 7 | A lower local objective need not mean a better background | One fixed899/seed0/step30 · first_correction_bridge.json + precision_independent_verification.json |
| 8 | Does the conclusion depend on a small background mask? | Nov 29 fixed-mask robustness analysis · final result must be audited before inclusion |
| 9 | Keep anchoring. Measure motion before stronger claims. | Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json |
| 10 (backup) | One fixed example: visible outputs are supporting evidence | 899/start8 · seed0 · external view1 · final future slot4 · matched caches · display copies only |
| 11 (backup) | Exact mean values and denominators | Nov 28 strict matrix · independent audit: strict_weight_quarter_verification.json |
| 12 (backup) | Precision differences are repeatable, not explained away | precision_independent_verification.json · 31 native tensor files / 192 tensors / 2,322 checks |
| 13 (backup) | Robot-motion measurement is still a feasibility question | Motion review: annotations/motion_review_20261127 · new Nov 29 pilot remains separately versioned |
| 14 (backup) | Current literature strengthens the need for this comparison | Primary-source links and transfer limits: evidence/research_refresh.md |
| 15 (backup) | Evidence is reproducible; scope remains narrow | job_accounting.json · matrix_cpu_validation.json · historical STATUS snapshot |

Main conclusion: quarter-weight pairing remains worse than independent anchoring on mean background drift (+0.96%) and pair disagreement (+29.54%); six existing window/seed units, not independent physical scenes.

Slide8 is intentionally unresolved until the new mask sensitivity audit is supplied. Slide13 is the separately replaceable motion feasibility backup. No new result is assumed.

AI assistance: evidence extraction, checks, figures, slide drafting and speaker-note drafting. Shi Gu must review accuracy, claims and the applicable course policy before submission. No human annotations or instructor rules are fabricated.
