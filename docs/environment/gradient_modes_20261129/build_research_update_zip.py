#!/usr/bin/env python3
"""Build a verified research-only update after final documentation is ready.

No arguments prints instructions without building. Building requires both
--build and CS689_RESEARCH_DOCS_READY=20261129. This gate is a local coordination
marker for the parent agent, not a request for additional user approval.
The existing full and November28 update archives are never replaced.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,os,re,stat,time,zipfile

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
RUN_NAME='gradient_modes_20261129_c4ce4a6de443a721fcea'
JOB='3287175'
NAME='CS689Zhengzhong_research_update_20261129.zip'
OUT=Path('/scratch/user/shig/cs689_causal_guidance/exports')/NAME
PREFIX='CS689Zhengzhong/'
READY_VAR='CS689_RESEARCH_DOCS_READY'
EXCLUDED_PARTS={'.git','__pycache__','.pytest_cache','.venv','.mypy_cache','node_modules'}
OLD_ARCHIVES={
 'CS689Zhengzhong_20261128':'45a1049cd4dd738ef38bb650cbfbc17b62186d061b7d93c6dd372e60c65e1f44',
 'CS689Zhengzhong_further_study_20261128':'e5b13129fb5d086731343f77a72f6e2b0341a6a7b16219d3ac92298e02bedaf0'}
DIRECTORIES=['src','scripts','tests','configs','slurm',
 'docs/environment/presentation_study_20261129','docs/environment/gradient_modes_20261129',
 'results/milestone2/'+RUN_NAME]
DOCUMENTS=['README.md','STATUS.md','artifacts/README.md','docs/decisions.md','docs/blockers.md','docs/runbook.md',
 'docs/study_continuation_20261129.md','manifests/experiment_ledger.jsonl',
 'manifests/jobs/'+JOB+'.json','logs/slurm/cs689-gradient-modes-'+JOB+'.out',
 'logs/slurm/cs689-gradient-modes-'+JOB+'.err']


def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def signature(p):
 s=Path(p).stat();return (s.st_size,s.st_mtime_ns,s.st_ino)
def source_digest():
 h=hashlib.sha256()
 for prefix in ('src','scripts'):
  for p in sorted((ROOT/prefix).rglob('*.py')):h.update(p.relative_to(ROOT).as_posix().encode());h.update(p.read_bytes())
 return h.hexdigest()
def require(value,message):
 if not value:raise RuntimeError(message)
def safe_relative(name):
 p=Path(name)
 require(not p.is_absolute() and '..' not in p.parts,'Unsafe relative member: '+name)
 require(not name.startswith('reports/'),'Reports are excluded from this research-only archive')
 require(name!='configs/local.yaml' and '.env' not in p.parts,'Excluded local/private configuration: '+name)
 return p


def gates():
 """Read-only completion, provenance, accounting and test gates."""
 runpath=ROOT/'results/milestone2'/RUN_NAME/'run.json';run=read(runpath);runsha=sha(runpath)
 require(run['status']=='completed' and run['run_id']==RUN_NAME and str(run['slurm_job_id'])==JOB,'New native run is not completed with the expected identity')
 require(run['sources_unchanged'] and run['frozen_state_unchanged'] and run['holdout_consumed'] is False,'Run preservation/holdout gate failed')
 require(run['measurement_counts']=={'new_decoder_vjps':0,'new_denoiser_vjps':0,'model_forwards':18,'selected_view_decodes':18,'clone_responses':16,'paired_derived_rows':8},'Unexpected measurement scope')
 job=read(ROOT/'manifests/jobs'/f'{JOB}.json')
 require(job['status']=='completed_validated' and job['artifact_validation']=='passed' and job['run_record_sha256']==runsha and job['run_id']==RUN_NAME,'Final validated job receipt missing or stale')
 auditname=job['artifact_verification'];safe_relative(auditname)
 require(auditname.startswith('docs/environment/gradient_modes_20261129/'),'Expected isolated new-study audit')
 audit=read(ROOT/auditname)
 require(audit['status']=='passed' and not audit.get('problems') and audit['run_sha256']==runsha and audit['run_id']==RUN_NAME,'Independent native artifact audit is missing, failed or stale')
 require(audit['full_strength_precision_bridges']==4 and audit['measurement_counts']==run['measurement_counts'],'Independent audit has incomplete native controls')
 run_dir=runpath.parent
 require(read(run_dir/'summary.json')==run and read(run_dir/'source_manifest.json')==run['source_manifest'] and read(run_dir/'input_manifest.json')==run['specification'],'Native run metadata mirrors changed after audit')
 require(sha(run_dir/'source_snapshot.tar.gz')==audit['source_snapshot_sha256'],'Executed source snapshot changed after audit')
 native_metas=[run['state_snapshot']]+[b['saved_gradient_artifact'] for b in run['branches'].values()]+[q['artifact'] for q in run['probes']]
 require(len(native_metas)==19 and len({m['path'] for m in native_metas})==19 and {m['path'] for m in native_metas}=={p.name for p in run_dir.glob('*.pt')},'Native tensor inventory changed after audit')
 for meta in native_metas:
  require(Path(meta['path']).name==meta['path'] and meta['path'].endswith('.pt'),'Unexpected native tensor path')
  require(sha(run_dir/meta['path'])==meta['sha256'],'Native tensor artifact changed after audit: '+meta['path'])
 require(sha(run_dir/'observed_inputs.npz')==run['observed_inputs_sha256'],'Observed inputs changed after audit')
 accounting=read(HERE/'job_accounting.json');actual=accounting['jobs'][JOB]
 require(actual==job['accounting'],'Receipt and final accounting disagree')
 require(actual['accounting_final'] and actual['scheduler_state']=='COMPLETED' and actual['exit_code']=='0:0' and actual['elapsed_seconds']>0 and actual['allocated_gpus']==1,'Scheduler accounting is not successful and final')
 require(accounting['all_recorded_accounting_final'] and not accounting['active_project_jobs'],'Final accounting or no-active-project-job gate failed')
 require(accounting['conservative_reserved_gpu_hours']<=accounting['phase2_cap_gpu_hours']==14,'Recorded reservation cap exceeded')
 ledger=[json.loads(line) for line in (ROOT/'manifests/experiment_ledger.jsonl').read_text().splitlines() if line.strip()]
 found=[r for r in ledger if r.get('run_id')==RUN_NAME]
 require(len(found)==1 and found[0]['status']=='completed' and found[0]['artifact_validation']=='passed' and found[0]['source_record_sha256']==runsha and str(found[0]['slurm_job_id'])==JOB,'Final ledger row missing, duplicated or stale')
 attempt=job['attempt_id'];require(re.fullmatch('[0-9a-f]{29,36}',attempt) is not None,'Unexpected submission attempt identifier')
 journalname='manifests/submission_attempts/'+attempt+'.json';journal=read(ROOT/journalname)
 require(journal['status']=='resolved' and journal['resolution']=='accepted' and journal['returncode']==0 and str(journal['job_id'])==JOB and journal['submission_key']==job['submission_key'],'Submission journal disagrees with receipt')
 validation=read(HERE/'cpu_validation/validation.json');current=source_digest()
 require(validation['status']=='passed' and validation['total_tests']==255 and validation['sources_unchanged'] and validation['gpu_inference'] is False,'Current 255-test CPU evidence missing or failed')
 require(current==validation['source_digest_before']==validation['source_digest_after']==run['launch_source_digest']==audit['launch_source_digest'],'Current source differs from tested/launched/audited source')
 require([(s['suite'],s['tests'],s['exit_code']) for s in validation['suites']]==[('unit',90,0),('integration',165,0)],'Unexpected CPU-suite inventory')
 for suite in validation['suites']:
  safe_relative(suite['log']);log=(ROOT/suite['log']).read_text();matches=re.findall(r'Ran (\d+) tests?',log)
  require(matches and int(matches[-1])==suite['tests'] and re.search(r'^OK\s*$',log,re.M),'CPU test log does not support recorded success')
 finished=datetime.datetime.fromisoformat(validation['finished_utc']).timestamp()
 require(all(p.stat().st_mtime<=finished for p in (ROOT/'tests').rglob('*.py')),'Tests changed after recorded validation')
 for name in ('saved_gradient_geometry.json','camera_band_shares.json'):
  require(read(HERE/name)['status']=='passed','CPU saved-gradient study failed: '+name)
 require(read(ROOT/'docs/environment/presentation_study_20261129/robustness_independent_verification.json')['status']=='passed','Independent robustness audit has not passed')
 predecessors={};oldstats={}
 for name,digest in OLD_ARCHIVES.items():
  meta=read(ROOT/'artifacts'/f'{name}.json');checksum=(ROOT/'artifacts'/f'{name}.zip.sha256').read_text().split()
  require(meta['archive_sha256']==digest and checksum[0]==digest and meta['all_members_sha256_verified'],'Previously verified archive identity changed: '+name)
  old=ROOT/'artifacts'/f'{name}.zip';require(old.is_file(),'Predecessor archive unavailable: '+name)
  require(old.stat().st_size==meta['archive_bytes'],'Predecessor size changed: '+name)
  oldstats[str(old)]=signature(old)
  predecessors[name+'.zip']={'archive_sha256':digest,'archive_bytes':meta['archive_bytes'],'identity_basis':'Previously verified metadata and SHA sidecar; size checked again, prior archive bytes not rehashed or modified.'}
 return {'run_sha256':runsha,'independent_audit':auditname,'independent_audit_sha256':sha(ROOT/auditname),'source_digest':current,'cpu_tests':255,'cpu_validation_sha256':sha(HERE/'cpu_validation/validation.json'),
  'accounting_sha256':sha(HERE/'job_accounting.json'),'job':JOB,'journal':journalname,'predecessors':predecessors},oldstats


def members(journal):
 names=set(DOCUMENTS+[journal]);symlink_allow=set()
 for dirname in DIRECTORIES:
  directory=ROOT/dirname;require(directory.is_dir(),'Missing requested directory: '+dirname)
  for p in directory.rglob('*'):
   rel=p.relative_to(ROOT).as_posix();parts=Path(rel).parts
   if any(part in EXCLUDED_PARTS for part in parts) or p.suffix in ('.pyc','.pyo'):continue
   if rel=='configs/local.yaml' or p.name=='.env' or p.name.startswith('.submission'):continue
   require(p.suffix.lower() not in ('.zip','.partial'),'Unexpected nested ZIP or partial artifact: '+rel)
   if p.is_dir():
    require(not p.is_symlink(),'Unexpected nested directory symlink: '+rel);continue
   if p.is_file():names.add(rel)
 for name in OLD_ARCHIVES:
  for ending in ('.json','.zip.sha256'):
   rel='artifacts/'+name+ending;names.add(rel);symlink_allow.add(rel)
 result=[]
 for name in sorted(names):
  safe_relative(name);p=ROOT/name
  require(p.is_file(),'Missing required archive member: '+name)
  require(not p.is_symlink() or name in symlink_allow,'Unexpected file symlink: '+name)
  require(p.suffix.lower() not in ('.safetensors','.ckpt','.pem','.key'),'Unexpected model/key artifact: '+name)
  result.append((name,p,signature(p)))
 require(any(x[0]=='docs/study_continuation_20261129.md' for x in result),'Final research summary missing')
 return result


def build():
 require(os.environ.get(READY_VAR)=='20261129','Refusing build until the parent sets '+READY_VAR+'=20261129 after final docs are ready')
 partial=OUT.with_suffix('.zip.partial');destinations=[OUT,OUT.with_suffix('.json'),OUT.with_suffix('.zip.sha256'),partial]
 for p in destinations+[ROOT/'artifacts'/p.name for p in destinations[:-1]]:
  require(not p.exists() and not p.is_symlink(),'Refuse overwrite: '+str(p))
 gate,oldstats=gates();files=members(gate['journal']);OUT.parent.mkdir(parents=True,exist_ok=True)
 started=time.monotonic();manifest=[]
 readme=('Research update — November 29, 2026 (America/Chicago)\n\n'
  'This is an additive research backup, not a standalone replacement for the full project ZIP. Keep the original CS689Zhengzhong_20261128.zip and CS689Zhengzhong_further_study_20261128.zip. Their previously verified identities are pinned in RESEARCH_UPDATE_SNAPSHOT.json.\n\n'
  'Start with docs/study_continuation_20261129.md, README.md and STATUS.md. Included: current source, scripts, tests, public configurations and Slurm scripts; current study decisions, blockers and runbook; both November29 research-evidence directories; the full native fixed-state gradient-mode run; its job logs, validated receipt, submission journal and updated experiment ledger.\n\n'
  'The historical directory name docs/environment/presentation_study_20261129 is retained for evidence provenance. Its contents here are research diagnostics. Reports and final_presentation_20261129 materials are excluded. No presentation production is part of this backup.\n\n'
  'The new response study is one development case/seed/step, using existing saved native gradients. It is not a new final rollout, an action-correctness test or a holdout evaluation. Follow the final study summary and independent audit for outcomes and limitations. Assistant motion marks remain provisional and do not become human ground truth.\n\n'
  'Reproducing the offline robustness reanalysis requires a SEPARATE November28 source workspace. Its producer and independent checker intentionally pin source digest 9eee3268d7bbaf0e1e252c6a705415b61295d44deb2856b9d2faaef60de88b59. Reconstruct that workspace from the original full ZIP plus the November28 further-study ZIP, then copy only the November29 offline evidence/scripts into it. Retain the November28 archive integrity JSON sidecar, which this update also includes. Do not overwrite the current workspace with old source to satisfy this pin.\n\n'
  'The new gradient-mode diagnostic was tested and executed with source digest cc6f511e7fe79a84a4ac87ac4da9baeeafe5118218b4ca2120a9816d8b10d16c. Reexecuting it requires the current source and matching documented model/cache assets. The two source identities are intentionally different; the original numerical sampler files remain pinned by the audits.\n\n'
  'Model weights, installed environments, original result campaigns, third-party source trees, private configs/local.yaml, Git internals and caches are outside this compact update. They are supplied by predecessor archives or the documented environment. Original metadata retain machine-specific paths and allocation identifiers as provenance.\n\n'
  'Members use the CS689Zhengzhong/ prefix. Extract over a copy of the full snapshot plus the November28 further-study update to obtain the current research files. RESEARCH_UPDATE_SNAPSHOT.json lists every source member with SHA256 and size. Adjacent ZIP metadata verifies every member and the final ZIP.\n').encode()
 print(json.dumps({'status':'packing_research_update','files':len(files),'input_bytes':sum(x[2][0] for x in files),'output':str(OUT)}),flush=True)
 with zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
  for i,(name,p,before) in enumerate(files):
   require(signature(p)==before,'Input changed before read: '+name)
   info=zipfile.ZipInfo.from_file(p,arcname=PREFIX+name);info.compress_type=zipfile.ZIP_DEFLATED
   info.external_attr=(stat.S_IFREG|stat.S_IMODE(p.stat().st_mode))<<16
   h=hashlib.sha256();size=0
   with p.open('rb') as source,archive.open(info,'w',force_zip64=True) as target:
    for block in iter(lambda:source.read(1048576),b''):target.write(block);h.update(block);size+=len(block)
   require(signature(p)==before and size==before[0],'Input changed during read: '+name)
   manifest.append({'path':name,'bytes':size,'sha256':h.hexdigest()})
   if (i+1)%250==0:print(json.dumps({'packed':i+1,'elapsed_seconds':round(time.monotonic()-started,1)}),flush=True)
  snapshot={'kind':'research_only_additive_update','client_date':'2026-11-29','timezone':'America/Chicago','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
   'run_id':RUN_NAME,'gate_evidence':gate,'files':manifest,'holdout_evaluated':False,'presentation_materials_included':False,
   'excluded':['all reports, including final_presentation_20261129','configs/local.yaml','model weights and installed environments','git internals and caches','duplicate earlier archives','old result campaigns already in predecessor packages'],
   'source_directories':DIRECTORIES,'package_readme_sha256':hashlib.sha256(readme).hexdigest()}
  payload=(json.dumps(snapshot,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
  archive.writestr(PREFIX+'RESEARCH_UPDATE_README.txt',readme);archive.writestr(PREFIX+'RESEARCH_UPDATE_SNAPSHOT.json',payload)
 expected={PREFIX+x['path']:(x['bytes'],x['sha256']) for x in manifest}
 expected[PREFIX+'RESEARCH_UPDATE_README.txt']=(len(readme),hashlib.sha256(readme).hexdigest())
 expected[PREFIX+'RESEARCH_UPDATE_SNAPSHOT.json']=(len(payload),hashlib.sha256(payload).hexdigest())
 print(json.dumps({'status':'verifying_every_member','members':len(expected),'archive_bytes':partial.stat().st_size}),flush=True)
 with zipfile.ZipFile(partial,'r') as archive:
  names=archive.namelist();require(len(names)==len(set(names))==len(expected) and set(names)==set(expected),'ZIP inventory mismatch')
  for name,(size,digest) in expected.items():
   require(name.startswith(PREFIX),'Bad ZIP prefix');safe_relative(name[len(PREFIX):])
   info=archive.getinfo(name);require(info.file_size==size and not stat.S_ISLNK(info.external_attr>>16),'ZIP member size/type mismatch: '+name)
   h=hashlib.sha256();count=0
   with archive.open(name) as source:
    for block in iter(lambda:source.read(1048576),b''):h.update(block);count+=len(block)
   require(count==size and h.hexdigest()==digest,'ZIP member content mismatch: '+name)
 for item,(_,p,before) in zip(manifest,files):
  require(signature(p)==before and sha(p)==item['sha256'],'Source input changed during packaging: '+item['path'])
 for p,before in oldstats.items():require(signature(p)==before,'Earlier archive changed during packaging: '+p)
 final_inventory=members(gate['journal']);require([x[0] for x in final_inventory]==[x[0] for x in files],'Source member inventory changed during packaging')
 final_gate,_=gates();require(final_gate==gate,'Scientific/accounting/test gate evidence changed during packaging')
 os.link(partial,OUT);partial.unlink();digest=sha(OUT)
 record={'kind':'research_only_additive_update','archive':OUT.name,'archive_bytes':OUT.stat().st_size,'archive_sha256':digest,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'client_date':'2026-11-29',
  'members':len(expected),'original_files':len(manifest),'input_bytes':sum(x['bytes'] for x in manifest),'duplicate_members':0,
  'all_members_sha256_verified':True,'all_members_sizes_verified':True,'all_inputs_rehashed_unchanged':True,'earlier_archives_unchanged':True,'presentation_materials_included':False,
  'gate_evidence':gate,'files':manifest,'generated_members':{name:{'bytes':size,'sha256':h} for name,(size,h) in expected.items() if name.endswith(('RESEARCH_UPDATE_README.txt','RESEARCH_UPDATE_SNAPSHOT.json'))},
  'holdout_evaluated':False,'elapsed_seconds':time.monotonic()-started}
 with OUT.with_suffix('.json').open('x') as f:f.write(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')
 with OUT.with_suffix('.zip.sha256').open('x') as f:f.write(digest+'  '+OUT.name+'\n')
 for p in destinations[:3]:(ROOT/'artifacts'/p.name).symlink_to(p)
 print(json.dumps({k:v for k,v in record.items() if k not in ('files','generated_members','gate_evidence')},indent=2),flush=True)


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true',help='Build only after the explicit parent-ready environment gate and all completion checks pass')
 args=parser.parse_args()
 if not args.build:
  print(json.dumps({'status':'prepared_not_built','root':str(ROOT),'output':str(OUT),'required_environment':READY_VAR+'=20261129','command':'python -B docs/environment/gradient_modes_20261129/build_research_update_zip.py --build','scope':DIRECTORIES+DOCUMENTS,'excluded_reports':True},indent=2));return
 build()
if __name__=='__main__':main()
