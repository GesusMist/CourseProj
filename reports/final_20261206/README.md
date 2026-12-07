# Final report draft for author review

`main.pdf` is the 10-page CVPR-format draft for the December 8, 2026 submission.
The author requested no page constraint. The historical November 1 Milestone 2
report is preserved separately and is not the final submission draft.

The report distinguishes the strict three-input/two-seed short study, the final
same-camera mask bridge, and CPU analysis of two saved five-second continuations.
All studies remain development-only. Background appearance and branch agreement
do not establish robot action accuracy. The final held-out protocol remains
unfrozen; M1/M3 and a calibrated action-response metric are unvalidated.

Build from the repository root:

```bash
bash reports/final_20261206/reproduce_report.sh
```

The build requires Python 3 (standard library), a LaTeX installation with the
bundled unmodified CVPR style's dependencies, BibTeX, and Poppler tools. On FASTER
it loads `GCC/12.2.0 texlive/20230313` if needed. It needs no model weights or GPU.
It regenerates tables and copies figures from the independently locked evidence, checks bibliography/style identities,
compiles three passes, rejects unresolved references and overfull boxes, and
renders every page for inspection. `numeric_provenance.json`, `claims.csv`, and
`report_manifest.json` connect numerical claims, inputs, and final artifact hashes.
The build's temporary directory is excluded from Git and source delivery.

For numerical reproduction, combine the separate source and native-evidence ZIPs
as documented in `docs/final_submission/README.md`. Use the dated CPU analysis
and bridge auditor before rebuilding. Native outputs, cached inputs, immutable
execution records, and source snapshots are required for full numerical audits;
summary CSVs alone are sufficient only to rebuild the report's tables and PDF.

Author review still needs to confirm course-specific requirements, citation and
scientific wording, the assistance disclosure, and the final submission choice.
Automated checks and assistant visual review are not recorded as human review.
No coursework portal submission has been performed.
