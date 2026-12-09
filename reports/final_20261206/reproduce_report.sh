#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v pdflatex >/dev/null 2>&1; then
  if type module >/dev/null 2>&1; then module load GCC/12.2.0 texlive/20230313; fi
fi
for tool in pdflatex bibtex python3 pdfinfo pdftoppm; do
  command -v "$tool" >/dev/null 2>&1 || { printf 'Missing report tool: %s\n' "$tool" >&2; exit 2; }
done
# The FASTER module sets TEXMFHOME to the full shared distribution, causing
# recursive user-tree scans. Use a private empty user tree for this build only;
# normal system TEXMFDIST lookup and local bundled styles remain available.
report_texmf_home=$(mktemp -d "${TMPDIR:-/tmp}/cs689-final-texmf.XXXXXX")
trap 'rmdir "$report_texmf_home" 2>/dev/null || true' EXIT
export TEXMFHOME="$report_texmf_home"
mkdir -p build/rendered
python3 generate_tables.py "$@"
python3 - <<'PY'
from pathlib import Path
import hashlib,json,re
tex=Path('main.tex').read_text()
keys=set(re.findall(r'@\w+\{([^,]+)',Path('references.bib').read_text()))
cited={k for group in re.findall(r'\\cite\{([^}]+)\}',tex) for k in group.split(',')}
assert not cited-keys,'Undefined citation keys'
for item in json.loads(Path('cvpr_template_provenance.json').read_text())['files']:
    assert hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()==item['sha256'],'Official style changed'
paths=[Path('main.tex'),Path('references.bib'),Path('cvpr.sty'),Path('ieeenat_fullname.bst'),Path('generate_tables.py'),Path('numeric_provenance.json'),Path('evidence_selection.json')]+sorted(Path('tables').glob('*.tex'))+sorted(Path('figures').glob('*.pdf'))
Path('build/source_checks.json').write_text(json.dumps({'cited_keys':sorted(cited),'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}},indent=2)+'\n')
PY
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > build/latex-pass1.txt
BIBINPUTS="$PWD:${BIBINPUTS:-}" bibtex build/main > build/bibtex.txt
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > build/latex-pass2.txt
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex > build/latex-pass3.txt
python3 - <<'PY'
from pathlib import Path
import hashlib,json,re,subprocess
checks=json.loads(Path('build/source_checks.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in checks['input_sha256'].items()),'Report changed during build'
issues=[]
for name in ('build/main.log','build/main.blg'):
    issues += [name+': '+line for line in Path(name).read_text().splitlines() if re.search(r'undefined|LaTeX Error|Overfull|Warning--',line)]
if issues:raise SystemExit('\n'.join(issues))
info=subprocess.check_output(['pdfinfo','build/main.pdf']).decode()
pages=int(re.search(r'^Pages:\s+(\d+)',info,re.M).group(1))
checks.update(compiled_pages=pages,source_inputs_unchanged=True,latex_passes=3,human_review='unreviewed')
Path('build/source_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
Path('build/pdfinfo.txt').write_text(info)
Path('main.pdf').write_bytes(Path('build/main.pdf').read_bytes())
for old in Path('build/rendered').glob('page-*.png'):old.unlink()
PY
pdftoppm -scale-to 1600 -png main.pdf build/rendered/page
python3 - <<'PY'
from pathlib import Path
import hashlib,json
paths=[Path('main.pdf'),Path('main.tex'),Path('references.bib'),Path('cvpr.sty'),Path('ieeenat_fullname.bst'),Path('numeric_provenance.json'),Path('evidence_selection.json'),Path('claims.csv')]+sorted(Path('tables').glob('*.tex'))+sorted(Path('figures').glob('*.pdf'))
Path('report_manifest.json').write_text(json.dumps({'kind':'compiled final draft','human_review':'unreviewed','files':[{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]},indent=2)+'\n')
print('Compiled final report; see build/source_checks.json for page count and hashes.')
PY
