"""Create a local review page from a complete independently audited weight study."""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--audit", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
audit = json.loads(args.audit.read_text())
assert audit["status"] == "passed"
assert all(role in audit["runs"] for role in ("weight_baseline", "weight_zero_pair", "weight_quarter"))
assert len(audit["metric_rows"]) == 30
assert not args.output.exists()
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
rows = {(row["campaign_role"], row["case_id"], row["seed"], row["method"]): row for row in audit["metric_rows"]}
units = sorted({(row["case_id"], row["seed"]) for row in audit["metric_rows"]})
assert len(units) == 6
variants = [("weight_baseline", "M0", "Unguided"),
            ("weight_baseline", "B_anchor", "Anchoring"),
            ("weight_quarter", "M2", "Pairing weight 0.25"),
            ("weight_baseline", "M2", "Pairing weight 1")]
sections = []
media = []
for index, (case, seed) in enumerate(units):
    cards = []
    for role, method, label in variants:
        row = rows[(role, case, seed, method)]
        run_name = Path(audit["runs"][role]["run"]).name
        folder = ROOT / "results/milestone2" / run_name / f"{case}_seed{seed}_{method}"
        pair = json.loads((folder / "pair.json").read_text())
        artifacts = {item["path"]: item for item in pair["artifacts"]}
        clips = []
        for branch, branch_label in (("a", "Recorded-action replay prediction"), ("b", "Held-pose prediction")):
            name = f"{branch}_view{row['selected_view']}.mp4"
            path = folder / name
            assert sha(path) == artifacts[name]["sha256"]
            relative = os.path.relpath(path, args.output.resolve().parent)
            assert (args.output.resolve().parent / relative).is_file()
            media.append(dict(path=str(path.relative_to(ROOT)), sha256=artifacts[name]["sha256"]))
            clips.append(f'<p class="branch">{branch_label}</p><video controls loop muted playsinline preload="none" '
                         f'src="{html.escape(quote(relative, safe="/"))}" aria-label="{html.escape(case + " " + label + " " + branch_label)}"></video>')
        scores = row["metrics"]
        cards.append(f'<article><h3>{label}</h3><p class="metrics">Background drift: <b>{scores["background_drift_mean"]:.6f}</b><br>'
                     f'Pair disagreement: <b>{scores["pair_background_difference"]:.6f}</b></p>{"".join(clips)}</article>')
    sections.append(f'<details {"open" if index == 0 else ""}><summary>{html.escape(case)} · seed {seed} · external camera {row["selected_view"]}</summary>'
                    f'<div class="grid">{"".join(cards)}</div></details>')
assert len(media) == 48
page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Development study video review — November 28, 2026</title><style>
body{font:16px/1.5 system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:1500px;background:#f6f7f9;color:#18202a}
h1{font-size:1.8rem;margin-bottom:.3rem}h3{margin:.2rem 0}.intro{max-width:1000px}.grid{display:grid;grid-template-columns:repeat(4,minmax(220px,1fr));gap:1rem}
details{background:white;border:1px solid #ccd2da;border-radius:8px;margin:1.2rem 0;padding:1rem}summary{font-weight:650;cursor:pointer;margin-bottom:.8rem}
article{border-top:3px solid #34689b;padding:.7rem;background:#f7f9fc}video{width:100%;aspect-ratio:5/3;background:#101820}.branch{font-size:.85rem;margin:.8rem 0 .2rem}
.metrics{font-size:.9rem}footer{font-size:.85rem;color:#495463}@media(max-width:1050px){.grid{grid-template-columns:repeat(2,minmax(220px,1fr))}}@media(max-width:550px){.grid{grid-template-columns:1fr}}
</style><h1>Development study video review</h1><div class="intro"><p>November 28, 2026. Three original development windows, two seeds, and the same saved inputs across methods. Open each row and play the clips to inspect both predicted futures.</p>
<p>Lower background drift and pair disagreement are better for these metrics. Small pixel differences may be hard to see in compressed display videos. Quantitative measurements use saved image arrays and exclude the initial frame. Action accuracy is unmeasured; these videos have not been independently human rated.</p>
<p>The weight-zero control is omitted from the visual columns because the audit requires it to match anchoring exactly. Extract this study update over the original project backup before opening this local page; all media links are relative and require no network.</p></div>'''
page += "".join(sections)
page += f'<footer><p>Complete audit: {html.escape(args.audit.name)} · SHA256 {sha(args.audit)}. All 48 linked display clips were verified against their pair manifests.</p></footer></html>'
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(page)
manifest = dict(status="passed", audit_sha256=sha(args.audit), page_sha256=sha(args.output),
                script_sha256=sha(__file__), units=6, videos=48, all_relative_media_verified=True, media=media)
args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps({key: value for key, value in manifest.items() if key != "media"}, indent=2))
