# Author review and submission notes

The report source records a completed locality-only development pilot: 18 valid
pairs, a negative paired-versus-independent comparison, completed input review,
and historical native/paired controls. Verified metrics and figure files are copied
into the report bundle. Final compilation and all four rendered-page inspections
passed; `main.pdf` is exactly four pages including references.
Author review and course-policy checks remain required; input review does not
constitute human review of generated outputs.

The requested four headings are preserved exactly. Target length is approximately
four pages including compact references where feasible, with roughly half the body
allocated to completed preliminary investigations. The source uses portable
10pt two-column `article`,0.75-inch margins; this is a working layout, not a claimed
official course template. Actual Fall2026 AI-assistance rules, deadline, accepted
template, and whether references count toward the page target remain unverified.

Shi Gu remains the sole author. The supplied two-page proposal is archived unchanged
under `docs/proposal/`, checksum
`2dfbb22fe669e8373e09cfcb6dbda1ed48307423d97be0685066f2abeaae06fe`.
Its bibliography errors are corrected only in new report sources. Codex assistance
with implementation, analysis, and prose is disclosed and must be reconciled with
actual course policy by the author. Nothing is submitted to a course portal.

## Evidence refresh and build

Historical evidence inputs remain in `reports/milestone2/evidence/`, with manifests
and source hashes. The new evaluator supplies `pilot_comparison.tex`,
`pilot_stability_change.pdf`, and a compact `pilot_contact_sheet.png`; copy verified
outputs to `tables/` and `figures/` under the report. The full per-case gallery,
blinded-output review package, and machine-readable summary stay supplementary.

`main.tex` has explicitly pending defaults; the completed evidence overrides them
in `tables/pilot_status.tex` using `\renewcommand` definitions for `\PilotReadiness`, `\PilotAttempted`,
`\PilotCompleted`, `\PilotValid`, `\PilotGPUHours`, `\PilotCPUTests`, `\PilotRunIDs`,
`\PilotResults`, and `\PilotGradientEvidence` only after corresponding evidence is
verified. `\PilotResultsAvailabletrue` enables the three verified report
table/figure files. A missing override cannot silently invent a result.
The attempted/completed/valid denominator must match its documented scope;
report smoke/retry costs separately from the comparative matrix where appropriate.
Keep tiny-mask, uncalibrated action, scene-label, and output-review limitations.

From the repository root:

```bash
bash reports/milestone2/reproduce_report.sh
```

The existing build script loads available FASTER TeX tools when necessary, checks
all four headings/citations/claim IDs, runs BibTeX and resolved LaTeX passes, rejects
undefined references and overflow, renders pages, and records source/artifact hashes.
Every final rendered page still needs visual inspection. Build success is not human
content approval or evidence that experiments succeeded.

Do not run the old `refresh_evidence.py` blindly after inserting new evidence: it
reflects historical CPU/status artifacts until updated. Historical native/paired
figure refresh commands remain in their scripts and should not trigger generation.
Reports should compile from their declared local bundle without private absolute
paths or model assets.

## Evidence and remaining author review

The matrix validator confirms all 18 pairs and 108 display videos; its frozen-state,
72-update, and source/artifact checks are preserved. The evaluator records every
attempt, factual-reference semantics, independent-objective diagnostics, and the
negative central contrast. Final allocation accounting is 0.7644 GPU-hours including
history and smoke. The smoke is separate from the main matrix denominator.

Final page inspection and locked blinded output notes are completed and explicitly
labeled as assistant observations. Shi Gu still must review the prose, results,
figure interpretations, and actual course rules before submission. Historical
snapshots remain preserved. No final held-out campaign, commit, push, or coursework
submission is implied by this package.
