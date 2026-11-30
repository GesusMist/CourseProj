from pathlib import Path
import datetime,hashlib,json,os,zipfile
ROOT=Path('/home/shig/CS689Zhengzhong'); OUT=Path('/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_study_update_20261128.zip'); PREFIX='CS689Zhengzhong/'
RUNS=['guidance_diagnostic_strict_retry_20261128_1db5cd58472334106183','guidance_diagnostic_strict_retry_20261128_d385a7dbf93c8be88a17']
def sha(data):return hashlib.sha256(data).hexdigest()
def main():
 if OUT.exists():raise FileExistsError(OUT)
 entries={}
 def add(path):
  candidates=[path] if path.is_file() else sorted(path.rglob('*'))
  for p in candidates:
   if not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc','.pyo') or p==ROOT/'configs/local.yaml':continue
   if p.is_symlink():raise ValueError('Unexpected input file symlink: '+str(p))
   entries[p.relative_to(ROOT).as_posix()]=p
 for name in ['.gitignore','README.md','STATUS.md','src','scripts','tests','configs','slurm/guidance_diagnostic.sbatch','docs/decisions.md','docs/blockers.md','docs/runbook.md','docs/study_continuation_20261128.md','docs/continuation_findings_20261128.md','docs/environment/continuation_20261128','artifacts/README.md','manifests/experiment_ledger.jsonl']:add(ROOT/name)
 for run in RUNS:
  p=ROOT/'results/milestone2'/run; r=json.loads((p/'run.json').read_text());assert r['status']=='completed' and r['sources_unchanged'] and r['frozen_state_unchanged'];add(p)
 for job in ('3285902','3285904'):
  p=ROOT/'manifests/jobs'/f'{job}.json'; r=json.loads(p.read_text());assert r['artifact_validation']=='passed';add(p);add(ROOT/'manifests/submission_attempts'/f"{r['attempt_id']}.json")
  for suffix in ('out','err'):add(ROOT/'logs/slurm'/f'cs689-grad-diagnostic-{job}.{suffix}')
 readme=b'''November 28 study update. Extract over CS689Zhengzhong from the full project ZIP.
Contains updated code/configs/docs, both completed strict fixed-state diagnostics,
full native tensor artifacts, independent audits,224-test CPU validation, precision
analyses, and accounting. Read docs/continuation_findings_20261128.md.
The earlier full ZIP remains the pre-continuation checkpoint. This update needs
its historical baseline/default diagnostic evidence for complete audit reproduction.
No model weights, installed environment, private local config, or final holdout.
Original absolute paths in records/audit scripts preserve provenance; adjust
explicit run arguments or paths when reproducing on another machine.
'''
 manifest=[];expected={};temp=OUT.with_suffix('.zip.partial')
 if temp.exists():raise FileExistsError(temp)
 with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
  for rel,p in sorted(entries.items()):
   data=p.read_bytes();archive.writestr(PREFIX+rel,data);digest=sha(data);manifest.append({'path':rel,'bytes':len(data),'sha256':digest});expected[PREFIX+rel]=digest
  archive.writestr(PREFIX+'STUDY_UPDATE_README.txt',readme);expected[PREFIX+'STUDY_UPDATE_README.txt']=sha(readme)
  payload=(json.dumps({'client_date':'2026-11-28','kind':'completed_study_update','files':manifest,'run_ids':RUNS,'software_tests':224,'gpu_seconds':585,'estimated_su':21.9375,'base_archive':'CS689Zhengzhong_20261128.zip','base_archive_sha256':'45a1049cd4dd738ef38bb650cbfbc17b62186d061b7d93c6dd372e60c65e1f44'},indent=2,sort_keys=True)+'\n').encode();archive.writestr(PREFIX+'STUDY_UPDATE_MANIFEST.json',payload);expected[PREFIX+'STUDY_UPDATE_MANIFEST.json']=sha(payload)
 with zipfile.ZipFile(temp) as archive:
  assert len(archive.namelist())==len(expected) and set(archive.namelist())==set(expected)
  for name,digest in expected.items():assert sha(archive.read(name))==digest,name
 for row in manifest:assert sha(entries[row['path']].read_bytes())==row['sha256'],row['path']
 os.replace(temp,OUT);result={'client_date':'2026-11-28','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'archive':OUT.name,'archive_bytes':OUT.stat().st_size,'archive_sha256':sha(OUT.read_bytes()),'members':len(expected),'all_members_verified':True,'files':manifest}
 OUT.with_suffix('.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');OUT.with_suffix('.zip.sha256').write_text(result['archive_sha256']+'  '+OUT.name+'\n')
 for p in (OUT,OUT.with_suffix('.json'),OUT.with_suffix('.zip.sha256')):
  link=ROOT/'artifacts'/p.name
  if link.exists() or link.is_symlink():raise FileExistsError(link)
  link.symlink_to(p)
 print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))
if __name__=='__main__':main()
