#!/usr/bin/env python3
"""Archive the Phase 2 handoff, verifying every stored file before publishing it."""
import argparse
import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='phase2_progress_20261031')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        parser.error('Use a simple archive name without directory components')
    root = Path(__file__).resolve().parents[1]
    output = root / 'artifacts' / (args.name + '.tar.gz')
    sidecar = output.with_name(args.name + '.json')
    temporary = output.with_suffix(output.suffix + '.tmp')
    if any(p.exists() for p in (output, sidecar, temporary)):
        raise SystemExit('Refusing to overwrite an existing snapshot or partial archive')
    report = root / 'reports/milestone2'
    report_manifest = json.loads((report / 'build/report_manifest.json').read_text())
    for item in report_manifest['files']:
        if sha(report / item['path']) != item['sha256']:
            raise SystemExit('Report changed after its verified build: ' + item['path'])
    accounting = json.loads((root / 'docs/environment/job_accounting.json').read_text())
    if not accounting['total_is_final']:
        raise SystemExit('Project job accounting is not final')
    ledger = [json.loads(line) for line in (root / 'manifests/experiment_ledger.jsonl').read_text().splitlines()]
    if len(ledger) != 2 or any(row['artifact_validation'] != 'passed' for row in ledger):
        raise SystemExit('Expected two verified diagnostic runs')
    entries = []
    for top in ('.gitignore', 'AGENTS.md', 'README.md', 'STATUS.md', 'codex_audit.md',
                'codex_verified.md', 'projectproposal.pdf', 'pyproject.toml',
                'requirements-runtime.txt', 'src', 'scripts', 'tests', 'configs',
                'slurm', 'protocols', 'manifests', 'annotations', 'docs', 'reports',
                'logs', 'artifacts', 'results/milestone2'):
        item = root / top
        candidates = [item] if item.is_file() else sorted(item.rglob('*'))
        for path in candidates:
            relative = path.relative_to(root)
            if not path.is_file() or path.is_symlink():
                continue
            if '__pycache__' in relative.parts or path.suffix in ('.pyc', '.pyo'):
                continue
            if relative.as_posix() == 'configs/local.yaml' or path.name.startswith('.'):
                if relative.as_posix() != '.gitignore':
                    continue
            if path in (output, sidecar, temporary):
                continue
            entries.append({'path': relative.as_posix(), 'bytes': path.stat().st_size,
                            'sha256': sha(path)})
    metadata = {
        'kind': 'blocked_phase2_progress_snapshot',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'run_ids': [row['run_id'] for row in ledger], 'human_review': 'unreviewed',
        'allocated_gpu_hours': accounting['total_allocated_gpu_hours_observed'],
        'report_pages': int(re.search(r'Pages:\s+(\d+)', (report / 'build/pdfinfo.txt').read_text()).group(1)),
        'excluded': ['model weights', 'environment', 'third_party checkout', '.git', 'configs/local.yaml', 'bytecode'],
        'files': entries,
    }
    payload = (json.dumps(metadata, indent=2) + '\n').encode()
    with tarfile.open(temporary, 'w:gz') as archive:
        for item in entries:
            archive.add(root / item['path'], arcname=item['path'], recursive=False)
        info = tarfile.TarInfo('SNAPSHOT.json')
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    expected = {item['path']: item for item in entries}
    with tarfile.open(temporary, 'r:gz') as archive:
        members = archive.getmembers()
        if len(members) != len(entries) + 1:
            raise RuntimeError('Archive member count differs')
        for member in members:
            if not member.isfile():
                raise RuntimeError('Unexpected non-file archive member')
            data = archive.extractfile(member).read()
            if member.name == 'SNAPSHOT.json':
                assert data == payload
            elif hashlib.sha256(data).hexdigest() != expected[member.name]['sha256']:
                raise RuntimeError('Archived content hash mismatch: ' + member.name)
    temporary.rename(output)
    metadata.update(archive=output.name, archive_bytes=output.stat().st_size,
                    archive_sha256=sha(output), archive_content_verification='passed')
    sidecar.write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({k: v for k, v in metadata.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
