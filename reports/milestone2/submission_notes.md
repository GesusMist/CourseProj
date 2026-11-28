# Author review and submission notes

This bundle expands the completed locality-only development pilot while preserving
its negative original comparison. Additional recorded windows, provided initial
layouts, strength trials, and one same-setting repeat remain separate campaigns.
All seven campaigns are validated: 135 paired runs, 810 camera videos and 15
development inputs. Final costs total 2.5583 allocated GPU-hours, and 192 CPU tests
pass. The final four-page report now uses the official CVPR 2026 format and
the proposal's wording style. Compilation, all-page visual inspection, scientific
consistency, and all ten primary-source reference checks pass. The previous
formatting and its audit records are preserved under `pre_cvpr_checkpoint/`.

Shi Gu remains the sole author. Codex assistance with implementation, analysis,
and prose is disclosed. Shi Gu must review the claims and actual Fall 2026 course
rules before submission. Input annotations and assistant visual checks do not
constitute human review of generated outputs or course approval. No coursework is
submitted by this workflow.

## Format and final checks

The report preserves these four headings exactly: Introduction and Project
Overview; Literature Review; Proposed Method; Preliminary Investigations. The
working target is approximately four pages including references. At the user's
explicit request, the revision uses the official CVPR 2026 `cvpr.sty` with
`pagenumbers` and the official `ieeenat_fullname.bst` bibliography style. The
10 pt two-column letter-paper layout uses the template's own fonts, margins,
spacing, and reference format, without custom geometry or reduced type.
`cvpr_template_provenance.json` records the unmodified files and upstream
commit. The proposal's title, author block, abstract structure, first-person-plural
voice, and relevant problem/method wording are retained as closely as the
completed evidence allows. The proposal's historical IEEEtranN bibliography is
replaced by the official CVPR reference style, with complete author metadata.
The actual assistance policy and submission deadline remain for author review.

The original proposal is unchanged under `docs/proposal/`, SHA256
`2dfbb22fe669e8373e09cfcb6dbda1ed48307423d97be0685066f2abeaae06fe`.
The original completed four-page baseline report is unchanged under
`reports/milestone2/baseline_checkpoint/`; its full project checkpoint is
`artifacts/milestone2_baseline_20261101.tar.gz`, SHA256
`e55c06f686c1a24a346de5fa29fe85dc9245de4f2bb1434f1b05e11b5e38e86d`.

## Rebuild and evidence

From the repository root, run:

```bash
bash reports/milestone2/reproduce_report.sh
```

The build checks required headings, claim IDs, citations, source hashes, resolved
LaTeX/BibTeX passes, the official CVPR template/bibliography files, absence of
overflow, and the configured page-count target before publishing `main.pdf`. It renders each page and writes `build/report_manifest.json`; each
final page also requires assistant layout inspection. These checks are not human
content approval or evidence of model efficacy.

Current campaign identities and immutable run links are in
`case_atlas/campaigns.json`. `evidence/expanded_bundle_manifest.json` pins final
analysis, validation, review, CPU, cost, and figure copies. Original manifests and
baseline copies remain historical evidence. Current `claims.csv` locations
distinguish main-text statements from details retained only in supplementary
findings/evidence. The expanded archive
`artifacts/milestone2_expanded_20261101.tar.gz` remains unchanged and preserves
the prior report formatting; the CVPR revision is provided separately in
`artifacts/milestone2_cvpr_report_20261101.zip`. Do not run the old
`refresh_evidence.py` blindly: it reflects historical CPU/status artifacts.

The eight-page presentation and complete atlas are supporting materials, not extra
pages of the main report. Selection rationale is explicit in
`case_atlas/presentation_selection.json` and `presentation_selection_plan.json`.
Use `case_atlas/walkthrough.md` for the short talk; the complete casebook provides
audit access to every campaign/case/seed unit. Local media links and JavaScript
controls were checked without claiming automated browser playback.

## Interpretation boundary

All scalar image metrics use one reviewed external view. Small-mask drift and
pair disagreement reuse the optimized region; factual PSNR/SSIM are available
only for validated recorded replay. Provided initial snapshots have no factual
future or action-aligned ground truth. Action calibration, validated tracking,
M1/M3, LPIPS, and human output-quality ratings remain unavailable. Five setup
labels do not establish physical or statistical independence. The held-out final
evaluation set remains unused.

The same-setting repeat reproduces M0 exactly but not guided outputs. Checked
numerical-core files match while the full wrapper differs, and equal scalar
losses do not establish equality of unsaved tensors. Neither small strength
rankings nor one technical repeat establish a causal mechanism or a variance
estimate. The report must retain the original negative result and label later
settings as exploratory.
