from pathlib import Path
import datetime,hashlib,json,os,stat,time,zipfile
ROOT=Path('/home/shig/CS689Zhengzhong')
OUT=Path('/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_20261128.zip')
PREFIX='CS689Zhengzhong/'
EXCLUDE_DIRS={'.git','__pycache__','.pytest_cache','.venv','node_modules','.mypy_cache'}
OUT.parent.mkdir(parents=True,exist_ok=True)
if OUT.exists() or OUT.with_suffix('.zip.partial').exists():raise FileExistsError(OUT)
files=[];skipped=[]
for top in sorted(ROOT.iterdir()):
 if top.name in EXCLUDE_DIRS:continue
 candidates=[top] if top.is_file() else sorted(top.rglob('*'))
 for path in candidates:
  rel=path.relative_to(ROOT)
  if any(part in EXCLUDE_DIRS for part in rel.parts) or path.suffix in ('.pyc','.pyo'):continue
  if rel.as_posix()=='configs/local.yaml' or path.name=='.env' or path.name.startswith('.submission'):continue
  if rel.parts[0]=='artifacts' and (path.name.endswith(('.tar.gz','.zip','.partial')) or path.name.startswith('CS689Zhengzhong_20261128')):continue
  if not path.is_file():continue
  if path.is_symlink():raise ValueError('Unexpected file symlink: '+str(path))
  if path.suffix.lower() in ('.safetensors','.ckpt'):raise ValueError('Unexpected model weights in scope: '+str(path))
  files.append((rel.as_posix(),path,path.stat()))
print(json.dumps({'status':'packing','files':len(files),'input_bytes':sum(x[2].st_size for x in files),'output':str(OUT)}),flush=True)
manifest=[]; temp=OUT.with_suffix('.zip.partial'); started=time.monotonic()
readme='''Project snapshot — November 28, 2026 (America/Chicago)

Start with README.md, STATUS.md, reports/milestone2/main.pdf, and
docs/continuation_findings_20261127.md. This ZIP captures the project BEFORE
resuming the study authorized on November 28. The old budget-blocked status
is historical; the user has now authorized continuation with about 9,000 SUs.

Included: project source/tests/configurations, reports and proposal, annotations,
all 13 saved result folders (including failed attempts and native tensors),
810 camera-video files in the 135-pair comparison campaigns, logs/manifests,
source snapshots, and the pinned Ctrl-World checkout with its small example data.
The results symlink has been replaced with actual files in this ZIP.

Excluded: Git internals, bytecode/caches, top-level configs/local.yaml,
model weights, installed Python environment, and duplicate handoff archive bundles.
Archive integrity sidecars are retained as historical provenance; their excluded
archive files are not broken research outputs. Fetch scripts, asset manifests,
package records and docs/runbook.md describe the external environment/model setup.
Original per-run metadata can contain machine-specific absolute paths and account
identifiers; these are provenance, not portable defaults. No credentials included.
No new training, final holdout evaluation, or coursework submission has occurred.

SNAPSHOT.json lists SHA256 and byte count for each original file. The adjacent
ZIP integrity JSON and .sha256 record verify the full archive. Keep failed-run
records and assistant-label provenance when reusing this study.
'''.encode()
with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
 for i,(rel,path,before) in enumerate(files):
  h=hashlib.sha256(); size=0
  info=zipfile.ZipInfo.from_file(path,arcname=PREFIX+rel)
  info.compress_type=zipfile.ZIP_DEFLATED
  with path.open('rb') as source,z.open(info,'w',force_zip64=True) as target:
   for block in iter(lambda:source.read(1024*1024),b''):
    target.write(block);h.update(block);size+=len(block)
  after=path.stat()
  if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or size!=before.st_size:raise RuntimeError('Input changed: '+rel)
  manifest.append({'path':rel,'bytes':size,'sha256':h.hexdigest()})
  if (i+1)%500==0:print(json.dumps({'packed':i+1,'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True)
 z.writestr(PREFIX+'PACKAGE_README.txt',readme)
 metadata={'client_date':'2026-11-28','timezone':'America/Chicago','kind':'project_before_resuming_study','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':manifest,'excluded':['git internals','bytecode/cache','private local allocation configuration','model weights','installed environment','duplicate top-level archive bundles'],'result_folders':sorted(p.name for p in (ROOT/'results/milestone2').iterdir() if p.is_dir()),'holdout_evaluated':False}
 payload=(json.dumps(metadata,indent=2,sort_keys=True)+'\n').encode();z.writestr(PREFIX+'SNAPSHOT.json',payload)
print(json.dumps({'status':'verifying','archive_bytes':temp.stat().st_size}),flush=True)
expected={PREFIX+x['path']:x['sha256'] for x in manifest};expected[PREFIX+'PACKAGE_README.txt']=hashlib.sha256(readme).hexdigest();expected[PREFIX+'SNAPSHOT.json']=hashlib.sha256(payload).hexdigest()
with zipfile.ZipFile(temp) as z:
 assert len(z.namelist())==len(expected) and set(z.namelist())==set(expected)
 for name,digest in expected.items():
  h=hashlib.sha256()
  with z.open(name) as f:
   for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
  if h.hexdigest()!=digest:raise RuntimeError('Archive member differs: '+name)
for rel,path,before in files:
 after=path.stat()
 if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise RuntimeError('Source changed during packaging: '+rel)
os.replace(temp,OUT)
h=hashlib.sha256()
with OUT.open('rb') as f:
 for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
record={'archive':OUT.name,'archive_bytes':OUT.stat().st_size,'archive_sha256':h.hexdigest(),'members':len(expected),'original_files':len(manifest),'input_bytes':sum(x['bytes'] for x in manifest),'all_members_sha256_verified':True,'inputs_unchanged':True,'client_date':'2026-11-28','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-started,'snapshot_boundary':'before November28 study continuation','files':manifest}
OUT.with_suffix('.json').write_text(json.dumps(record,indent=2,sort_keys=True)+'\n');OUT.with_suffix('.zip.sha256').write_text(h.hexdigest()+'  '+OUT.name+'\n')
for path in (OUT,OUT.with_suffix('.json'),OUT.with_suffix('.zip.sha256')):
 link=ROOT/'artifacts'/path.name
 if link.exists() or link.is_symlink():raise FileExistsError(link)
 link.symlink_to(path)
print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2),flush=True)
