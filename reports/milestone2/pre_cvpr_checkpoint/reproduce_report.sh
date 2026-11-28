#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v pdflatex >/dev/null 2>&1; then
  if type module >/dev/null 2>&1; then
    module load GCC/12.2.0 texlive/20230313
  fi
fi
for tool in pdflatex bibtex python3 pdfinfo; do
  command -v "$tool" >/dev/null 2>&1 || {
    printf 'Report build blocked: missing %s. On FASTER load GCC/12.2.0 texlive/20230313.\n' "$tool" >&2
    exit 2
  }
done
mkdir -p build figures tables
python3 - <<'PY'
from pathlib import Path
import csv, hashlib, json, re
tex = Path('main.tex').read_text()
keys = set(re.findall(r'@\w+\{([^,]+)', Path('references.bib').read_text()))
cited = {key for group in re.findall(r'\\cite\{([^}]+)\}', tex) for key in group.split(',')}
with Path('claims.csv').open() as stream:
    claims = list(csv.DictReader(stream))
headings = re.findall(r'\\section\{([^}]+)\}', tex)
expected = ['Introduction and Project Overview', 'Literature Review', 'Proposed Method', 'Preliminary Investigations']
assert not (cited - keys), 'Undefined citation keys'
assert headings == expected, 'Missing required section headings'
assert len({row['claim_id'] for row in claims}) == len(claims), 'Duplicate claim IDs'
input_paths = [Path('main.tex'), Path('references.bib'), Path('control.bib')]
input_paths += sorted(Path('tables').glob('*.tex'))
input_paths += sorted(Path('figures').glob('*.png')) + sorted(Path('figures').glob('*.pdf'))
Path('build/source_checks.json').write_text(json.dumps({
    'kind': 'document_static_check_only', 'bibliography_records': len(keys),
    'cited_keys': len(cited), 'claims': len(claims),
    'unresolved_citation_keys': sorted(cited - keys),
    'required_headings_present': True,
    'input_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_paths},
}, indent=2) + '\n')
PY
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex >build/latex-pass1.txt
BIBINPUTS="$(pwd):${BIBINPUTS:-}" bibtex build/main >build/bibtex.txt
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex >build/latex-pass2.txt
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build main.tex >build/latex-pass3.txt
python3 - <<'PY'
from pathlib import Path
import hashlib, json, re, subprocess
checks = json.loads(Path('build/source_checks.json').read_text())
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest
           for p, digest in checks['input_sha256'].items()), 'Report inputs changed during compilation; rerun from stable sources'
info = subprocess.check_output(['pdfinfo', 'build/main.pdf']).decode()
pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))
assert pages == 4, 'Final report must contain exactly four pages including references; got %s' % pages
checks.update({'compiled_pages': pages, 'source_inputs_unchanged_during_build': True})
Path('build/source_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
issues = []
for path in (Path('build/main.log'), Path('build/main.blg')):
    issues.extend(f'{path}: {line}' for line in path.read_text().splitlines()
                  if re.search(r'undefined|LaTeX Error|Overfull|Warning--', line))
if issues:
    raise SystemExit('Report requires review:\n' + '\n'.join(issues))
PY
cp build/main.pdf main.pdf
if command -v pdfinfo >/dev/null 2>&1; then pdfinfo main.pdf >build/pdfinfo.txt; fi
if command -v pdftoppm >/dev/null 2>&1; then
  mkdir -p build/rendered
  python3 - <<'PY'
from pathlib import Path
for old in Path('build/rendered').glob('page-*.png'):
    old.unlink()
PY
  pdftoppm -scale-to 1600 -png main.pdf build/rendered/page
fi
python3 - <<'PY'
from pathlib import Path
import hashlib, json
paths = [Path('main.tex'), Path('references.bib'), Path('control.bib'), Path('main.pdf')]
paths += sorted(Path('tables').glob('*.tex'))
paths += sorted(Path('figures').glob('*.png'))
paths += sorted(Path('figures').glob('*.pdf'))
Path('build/report_manifest.json').write_text(json.dumps({
    'kind': 'compiled_report_artifact_hashes',
    'files': [{'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
              for p in paths],
    'human_review': 'unreviewed',
}, indent=2) + '\n')
PY
printf 'Built reports/milestone2/main.pdf. Rendering is not evidence of human review.\n'
