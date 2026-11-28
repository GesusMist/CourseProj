# Milestone 2 report and presentation bundle

The expanded development study preserves the original negative paired-locality
result. Independent anchoring lowers mean optimized-mask drift more than paired
locality in the baseline, added recorded windows, and provided initial layouts.
This is a small-region measurement, not evidence of correct robot motion or better
video quality. Seven validated campaigns contain 135 paired runs across 15
development inputs. Final accounting is 2.5583 GPU-hours; 192 CPU tests pass.

Start with these artifacts:

- [main.pdf](main.pdf): the completed four-page report, including references. All four
  rendered pages passed assistant layout inspection and an independent scientific
  audit; author review remains required.
- [case_atlas/presentation_cases.pdf](case_atlas/presentation_cases.pdf): eight pages for a short presentation, with
  six illustrative cases and a common-scale locality difference diagnostic.
- [case_atlas/walkthrough.md](case_atlas/walkthrough.md): concise talking points and direct local viewer links.
- [case_atlas/index.html](case_atlas/index.html): offline viewer with all three camera views and saved
  five-frame videos. Keep its asset directory together; nothing is hosted.
- [case_atlas/casebook.pdf](case_atlas/casebook.pdf): complete printable campaign/case/seed reference.
- `findings.md`, `claims.csv`, and `evidence/`: detailed scope, claim-to-source map,
  quantitative records, validation, and file hashes.

The short presentation is explicitly illustrative and partly outcome-aware. Its
six cases do not estimate aggregate performance. The two snapshot layouts were
chosen from provided inputs before inspecting generated futures; recorded-window
tradeoff examples were chosen after seeing their metrics. No human output-quality
ratings are claimed.

The original baseline is preserved in `baseline_checkpoint/` and the separate
`artifacts/milestone2_baseline_20261101.tar.gz` archive. Repeated settings, windows,
and seeds are not independent scenes. Snapshot-only branches have no validated
factual future and no PSNR/SSIM. All scalar image metrics use the reviewed external
view, even when the atlas displays another camera.

Use `bash reports/milestone2/reproduce_report.sh` from the repository root to build
and render the final report from local assets. The script checks four pages,
required headings, citations, source stability during compilation, and overflow.
See `submission_notes.md` for author review and `case_atlas/README.md` for rebuilding
the atlas. No model generation, course submission, commit, or remote push is part
of the report build.
