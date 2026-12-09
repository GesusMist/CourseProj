# Final report draft for author review

`main.pdf` is the current CVPR-format draft for the December 8, 2026 submission.
The report presents the strict three-input/two-seed study using user-provided
background regions in two cameras, plus a separate analysis of two saved
five-second continuations. The author requested no page constraint.

All findings remain developmental. Background appearance and branch agreement
do not establish robot action accuracy. The held-out protocol remains unfrozen;
M1/M3 and a calibrated action-response metric are unvalidated.

Build from the repository root:

```bash
bash reports/final_20261206/reproduce_report.sh
```

The build requires Python 3 (standard library), LaTeX with the bundled unmodified
CVPR style's dependencies, BibTeX, and Poppler. On FASTER it loads
`GCC/12.2.0 texlive/20230313` if needed. It requires no model weights or GPU.
`evidence_selection.json` pins only the four CSVs and two figures used by this
report, together with their independent analysis audit. The build verifies those
hashes, generates tables, compiles three passes, rejects unresolved references
and overfull boxes, and renders every page for inspection.

`numeric_provenance.json`, `claims.csv`, `report_manifest.json`, and
`review_record.json` connect the reported numbers, artifact hashes, and assistant
review. Temporary TeX files and page previews are excluded from Git and delivery.

For numerical reproduction, combine source and native evidence as documented in
`docs/final_submission/README.md`. The source/report ZIP alone rebuilds the PDF;
metric recomputation additionally needs native arrays, cached inputs, masks, and
immutable execution records. Model weights and the installed environment remain
external. Use a copied delivery tree when rerunning derived analyses.

The author still reviews scientific wording, course requirements, citations,
assistance disclosure, and the final submission. Automated and assistant reviews
are not human ratings. No coursework portal submission has been performed.
