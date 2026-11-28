#!/usr/bin/env python3
"""Archive verified Milestone 2 source, evidence and outputs without model assets."""
from __future__ import annotations
import argparse
import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name',default='milestone2_20261101');a=p.parse_args()
    if not re.fullmatch('[A-Za-z0-9_-]+',a.name):p.error('Use a simple archive name')
    output=ROOT/'artifacts'/(a.name+'.tar.gz');sidecar=output.with_name(a.name+'.json')
    temporary=output.with_name(output.name+'.tmp')
    if any(x.exists() for x in [output,sidecar,temporary]):raise FileExistsError('Snapshot already exists')
    accounting=json.loads((ROOT/'docs/environment/job_accounting.json').read_text())
    if not accounting['total_is_final']:raise ValueError('Wait for final project job accounting')
    ledger=[json.loads(x) for x in (ROOT/'manifests/experiment_ledger.jsonl').read_text().splitlines() if x.strip()]
    pilots=[r for r in ledger if r.get('evidence_type')=='model_locality_pilot' and r.get('artifact_validation')=='passed']
    if not pilots:raise ValueError('No verified completed locality pilot')
    report=ROOT/'reports/milestone2'
    for item in json.loads((report/'build/report_manifest.json').read_text())['files']:
        if sha(report/item['path'])!=item['sha256']:raise ValueError('Report changed after build')
    entries=[]
    for top in ['.gitignore','AGENTS.md','README.md','STATUS.md','codex_audit.md','codex_verified.md',
                'projectproposal.pdf','pyproject.toml','requirements-runtime.txt','src','scripts','tests',
                'configs','slurm','protocols','manifests','annotations','docs','reports','logs',
                'artifacts/README.md','results/milestone2']:
        item=ROOT/top
        for path in ([item] if item.is_file() else sorted(item.rglob('*'))):
            if not path.is_file() or path.is_symlink():continue
            rel=path.relative_to(ROOT)
            if '__pycache__' in rel.parts or path.suffix in ('.pyc','.pyo') or rel.as_posix()=='configs/local.yaml':continue
            if path.name.startswith('.') and rel.as_posix()!='.gitignore':continue
            entries.append(dict(path=rel.as_posix(),bytes=path.stat().st_size,sha256=sha(path)))
    metadata=dict(kind='milestone2_locality_only_pilot_snapshot',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        run_ids=[r['run_id'] for r in ledger],verified_pilot_ids=[r['run_id'] for r in pilots],
        allocated_gpu_hours=accounting['total_allocated_gpu_hours_observed'],author_review='pending',
        excluded=['model weights','environment','third_party checkout','.git','top-level configs/local.yaml','previous handoff archives','bytecode'],
        immutable_run_archives='Original per-run source snapshots retained unchanged, including their execution configurations',files=entries)
    payload=(json.dumps(metadata,indent=2)+'\n').encode()
    with tarfile.open(temporary,'w:gz') as archive:
        for item in entries:archive.add(ROOT/item['path'],arcname=item['path'],recursive=False)
        info=tarfile.TarInfo('SNAPSHOT.json');info.size=len(payload);archive.addfile(info,io.BytesIO(payload))
    expected={x['path']:x for x in entries}
    with tarfile.open(temporary,'r:gz') as archive:
        members=archive.getmembers()
        if len(members)!=len(entries)+1:raise RuntimeError('Archive member count mismatch')
        for member in members:
            if not member.isfile():raise RuntimeError('Unexpected archive member')
            stream=archive.extractfile(member);h=hashlib.sha256()
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
            target=hashlib.sha256(payload).hexdigest() if member.name=='SNAPSHOT.json' else expected[member.name]['sha256']
            if h.hexdigest()!=target:raise RuntimeError('Archived content mismatch: '+member.name)
    temporary.rename(output)
    metadata.update(archive=output.name,archive_bytes=output.stat().st_size,archive_sha256=sha(output),archive_content_verification='passed')
    sidecar.write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k!='files'},indent=2))

if __name__=='__main__':main()
