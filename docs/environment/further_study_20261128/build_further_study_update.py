#!/usr/bin/env python3
"""Build the immutable final November28 supplement only after root confirms final docs.

Run explicitly with CS689_FURTHER_STUDY_FINAL_DOCS_READY=1 and --build.
No source, historical run, or earlier archive is modified. This script itself is
part of the supplement; all output files live in scratch exports, with home links.
"""
from pathlib import Path, PurePosixPath
import argparse,datetime,hashlib,json,os,re,stat,tarfile,time,zipfile

ROOT=Path('/home/shig/CS689Zhengzhong')
EXPORT=Path('/scratch/user/shig/cs689_causal_guidance/exports')
OUT=EXPORT/'CS689Zhengzhong_further_study_20261128.zip'
PREFIX='CS689Zhengzhong/'
BASE='CS689Zhengzhong_20261128.zip'
BASE_SHA='45a1049cd4dd738ef38bb650cbfbc17b62186d061b7d93c6dd372e60c65e1f44'
PREVIOUS='CS689Zhengzhong_study_update_20261128.zip'
PRIOR_ACCOUNTING='docs/environment/continuation_20261128/job_accounting.json'
NEW_ACCOUNTING='docs/environment/further_study_20261128/job_accounting.json'
EXPECTED_PRIOR_JOBS={'3285902','3285904'}
ENV_DIRS=('docs/environment/continuation_20261128','docs/environment/further_study_20261128')
SCOPES=('.gitignore','README.md','STATUS.md','src','scripts','tests','configs','slurm',
    'docs/decisions.md','docs/blockers.md','docs/runbook.md','docs/study_continuation_20261128.md',
    'docs/continuation_findings_20261128.md','docs/further_study_protocol_20261128.md',
    'docs/further_study_findings_20261128.md',*ENV_DIRS,'artifacts/README.md','manifests/experiment_ledger.jsonl')
EXCLUDED_DIRS={'.git','__pycache__','.pytest_cache','.mypy_cache','.venv','venv','node_modules'}
GENERATED_README='FURTHER_STUDY_UPDATE_README.txt'
GENERATED_MANIFEST='FURTHER_STUDY_UPDATE_MANIFEST.json'


def require(value,message):
    if not value:raise ValueError(message)

def read_json(path):return json.loads(Path(path).read_text())

def sha_file(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()

def sha_bytes(data):return hashlib.sha256(data).hexdigest()

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def source_digest():
    digest=hashlib.sha256()
    for prefix in ('src','scripts'):
        for path in sorted((ROOT/prefix).rglob('*.py')):
            digest.update(path.relative_to(ROOT).as_posix().encode());digest.update(path.read_bytes())
    return digest.hexdigest()

def signature(path):
    s=path.stat();return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)

def safe_relative(value):
    path=PurePosixPath(str(value))
    require(not path.is_absolute() and '..' not in path.parts and path.parts,'Unsafe project-relative path: '+str(value))
    return path.as_posix()

def excluded(relative):
    path=PurePosixPath(relative)
    return (relative=='configs/local.yaml' or any(part in EXCLUDED_DIRS for part in path.parts)
        or path.name=='.env' or path.name.startswith('.submission')
        or path.suffix.lower() in {'.pyc','.pyo','.zip','.partial','.safetensors','.ckpt'}
        or path.name in {'checkpoint-10000.pt','pytorch_model.bin','diffusion_pytorch_model.bin'})

def is_further_receipt(item):
    return item.get('name') in {'cs689-precision','cs689-strict-pilot','cs689-strict-weight'} and '20261128' in item.get('config','')

def audit_binds_run(obj,run_id,digest):
    """Recognize the saved audit schemas without treating scheduler success as validation."""
    if not isinstance(obj,dict) or obj.get('status',obj.get('audit_status'))!='passed':return False
    if obj.get('run_sha256')==digest:return True
    if obj.get('run_id')==run_id:
        if obj.get('record_sha256')==digest:return True
        if any(x.get('path')=='run.json' and x.get('sha256')==digest for x in obj.get('evidence_files',[])):return True
    return any(isinstance(row,dict) and row.get('run_sha256')==digest for row in obj.get('runs',{}).values())

def discover():
    """Read actual final accounting/receipts; never infer jobs from a proposed matrix."""
    prior,new=read_json(ROOT/PRIOR_ACCOUNTING),read_json(ROOT/NEW_ACCOUNTING)
    require(prior.get('all_accounting_final') is True and new.get('all_recorded_accounting_final') is True,'Accounting is not final')
    require(not prior.get('active_project_jobs') and not new.get('active_project_jobs'),'Accounting still records active project jobs')
    old_jobs=prior.get('continuation_jobs',{});new_jobs=new.get('jobs',{})
    require(set(old_jobs)==EXPECTED_PRIOR_JOBS,'The two prior completed strict jobs must remain present')
    require(new_jobs and not(set(old_jobs)&set(new_jobs)),'Further-study accounting is empty or double-counts prior jobs')
    receipts={p.stem:read_json(p) for p in (ROOT/'manifests/jobs').glob('*.json')}
    actual_further={job for job,row in receipts.items() if is_further_receipt(row)}
    require(actual_further==set(new_jobs),'Final accounting omits/adds accepted further-study jobs: '+str(sorted(actual_further^set(new_jobs))))
    ledger=[json.loads(line) for line in (ROOT/'manifests/experiment_ledger.jsonl').read_text().splitlines() if line.strip()]
    entries={};excluded_paths=[]
    def add(path):
        path=Path(path);require(path.exists(),'Required input missing: '+str(path))
        candidates=[path] if path.is_file() else sorted(path.rglob('*'))
        for p in candidates:
            relative=safe_relative(p.relative_to(ROOT).as_posix())
            if excluded(relative):
                if p.is_file():excluded_paths.append(relative)
                continue
            require(not p.is_symlink(),'Unexpected nested input symlink: '+relative)
            if not p.is_file():continue
            if relative in entries:require(entries[relative]==p,'Conflicting archive member: '+relative)
            entries[relative]=p
    for scope in SCOPES:add(ROOT/scope)
    jobs={};run_ids=set();declared_hashes={};selected_configs=set();attempt_ids=set();keys=set()
    for job,actual in sorted({**old_jobs,**new_jobs}.items()):
        require(str(actual.get('job_id'))==job and actual.get('accounting_final') is True,'Non-final job accounting: '+job)
        require(actual.get('scheduler_state')=='COMPLETED' and actual.get('exit_code')=='0:0','Selected job is not completed successfully: '+job)
        receipt=receipts[job]
        require(str(receipt.get('job_id'))==job and receipt.get('status')=='completed_validated' and receipt.get('artifact_validation')=='passed','Job lacks completed artifact validation: '+job)
        for field in ('job_id','scheduler_state','exit_code','elapsed_seconds','allocated_gpus','accounting_final'):
            require(receipt.get('accounting',{}).get(field)==actual.get(field),'Receipt/accounting mismatch '+job+'/'+field)
        run_id=receipt.get('run_id')
        if not run_id:
            evidence=ROOT/safe_relative(receipt['diagnostic_evidence']);run_id=read_json(evidence/'run.json')['run_id']
            audit_path=evidence/'independent_verification.json'
        else:audit_path=ROOT/safe_relative(receipt['artifact_verification'])
        require(safe_relative(run_id)==run_id and Path(run_id).name==run_id and run_id not in run_ids,'Invalid/duplicate run identity: '+str(run_id));run_ids.add(run_id)
        directory=ROOT/'results/milestone2'/run_id;run_path=directory/'run.json';run=read_json(run_path);run_sha=sha_file(run_path)
        require(run.get('run_id')==run_id and str(run.get('slurm_job_id'))==job,'Run/job identity mismatch: '+job)
        require(run.get('status')=='completed' and run.get('sources_unchanged') is True and run.get('frozen_state_unchanged') is True and run.get('holdout_consumed') is False,'Run is not validated complete/frozen/development: '+run_id)
        if receipt.get('run_record_sha256'):require(receipt['run_record_sha256']==run_sha,'Registered run changed: '+run_id)
        audit=read_json(audit_path);require(audit_binds_run(audit,run_id,run_sha),'Audit does not bind completed run: '+run_id)
        # Preserve each historical executable snapshot against its recorded manifest,
        # while current top-level source may intentionally be a later revision.
        archived_manifest=read_json(directory/'source_manifest.json')
        require(archived_manifest==run['source_manifest'],'Archived source manifest changed: '+run_id)
        with tarfile.open(directory/'source_snapshot.tar.gz','r:gz') as snapshot:
            members=snapshot.getmembers();names=[item.name for item in members]
            require(all(item.isfile() for item in members) and len(names)==len(set(names)) and set(archived_manifest)<=set(names),'Unsafe or inconsistent source snapshot inventory: '+run_id)
            for item in members:
                safe_relative(item.name)
                if item.name in archived_manifest:
                    require(sha_bytes(snapshot.extractfile(item).read())==archived_manifest[item.name],'Archived source content changed: '+run_id+'/'+item.name)
        source_snapshot_sha=sha_file(directory/'source_snapshot.tar.gz')
        declared_hashes[(directory/'source_snapshot.tar.gz').relative_to(ROOT).as_posix()]=source_snapshot_sha
        for item in audit.get('evidence_files',[]):
            if isinstance(item,dict) and {'path','sha256'}<=set(item):
                declared_hashes[(directory/safe_relative(item['path'])).relative_to(ROOT).as_posix()]=item['sha256']
        for row in audit.get('runs',{}).values():
            if isinstance(row,dict) and row.get('run_sha256')==run_sha:
                pinned_snapshot=row.get('artifact_validation',{}).get('source_snapshot_sha256')
                if pinned_snapshot:require(source_snapshot_sha==pinned_snapshot,'Audited source snapshot changed: '+run_id)
        recorded=[row for row in ledger if row.get('run_id')==run_id]
        require(len(recorded)==1 and recorded[0].get('source_record_sha256')==run_sha and str(recorded[0].get('slurm_job_id'))==job,'Ledger does not bind exactly one completed run: '+run_id)
        add(directory);add(ROOT/'manifests/jobs'/f'{job}.json');add(audit_path)
        selected_configs.add(receipt['config']);attempt_ids.add(receipt['attempt_id']);keys.add(receipt['submission_key'])
        pair_ids=run.get('pairs',[]);require(len(pair_ids)==len(set(pair_ids)),'Duplicate completed pair identities: '+run_id)
        pair_files=list(directory.glob('*/pair.json'));require(len(pair_files)==len(pair_ids),'Unregistered or missing pair records: '+run_id)
        for name in pair_ids:
            require(Path(name).name==name,'Unsafe pair identity');pair=read_json(directory/name/'pair.json')
            require(pair.get('status')=='completed' and pair.get('split')=='dev','Incomplete/nondevelopment pair: '+name)
            for artifact in pair.get('artifacts',[]):
                rel=(directory/name/safe_relative(artifact['path'])).relative_to(ROOT).as_posix();declared_hashes[rel]=artifact['sha256']
        def tensor_pins(obj):
            if isinstance(obj,dict):
                if {'path','sha256','tensors'}<=set(obj):
                    path=safe_relative(obj['path']);require(Path(path).name==path,'Tensor artifact is not direct child')
                    declared_hashes[(directory/path).relative_to(ROOT).as_posix()]=obj['sha256']
                for value in obj.values():tensor_pins(value)
            elif isinstance(obj,list):
                for value in obj:tensor_pins(value)
        tensor_pins(run)
        if run.get('observed_inputs_sha256'):declared_hashes[(directory/'observed_inputs.npz').relative_to(ROOT).as_posix()]=run['observed_inputs_sha256']
        for provenance_path in directory.glob('inputs/*/provenance.json'):
            provenance=read_json(provenance_path);declared_hashes[provenance_path.with_name('inputs.npz').relative_to(ROOT).as_posix()]=provenance['inputs_sha256']
        log_pattern=re.compile(r'(?:^|[-_.])'+re.escape(job)+r'(?:[_.-]|$)')
        logs=[p for p in (ROOT/'logs/slurm').rglob('*') if p.is_file() and log_pattern.search(p.name)]
        require(any(p.suffix=='.out' for p in logs) and any(p.suffix=='.err' for p in logs),'Missing matching Slurm stdout/stderr: '+job)
        for path in logs:add(path)
        jobs[job]={'run_id':run_id,'run_record_sha256':run_sha,'source_snapshot_sha256':source_snapshot_sha,'audit':audit_path.relative_to(ROOT).as_posix(),'audit_sha256':sha_file(audit_path),'config':receipt['config'],'elapsed_seconds':actual['elapsed_seconds'],'allocated_gpus':actual['allocated_gpus'],'allocated_gpu_seconds':actual['elapsed_seconds']*actual['allocated_gpus'],'completed_pairs':len(pair_ids),'tensor_files':len(list(directory.glob('*.pt'))),'camera_videos':len(list(directory.rglob('*.mp4'))),'measurement_counts':run.get('measurement_counts'),'slurm_logs':[p.relative_to(ROOT).as_posix() for p in logs]}
    selected_job_ids=set(jobs);attempt_records=[]
    for path in sorted((ROOT/'manifests/submission_attempts').glob('*.json')):
        item=read_json(path)
        matching=(item.get('attempt_id') in attempt_ids or item.get('submission_key') in keys or item.get('config') in selected_configs or is_further_receipt(item))
        if not matching:continue
        require(item.get('status')=='resolved','Unresolved matching submission attempt: '+path.name)
        for field in ('job_id','candidate_job_id'):
            value=item.get(field)
            if value:require(str(value) in selected_job_ids,'Matching attempt points to unaccounted job: '+str(value))
        add(path);attempt_records.append(item.get('attempt_id'))
    require(attempt_ids<=set(attempt_records),'A selected job is missing its submission attempt')
    old_seconds=sum(row['elapsed_seconds']*row['allocated_gpus'] for row in old_jobs.values());new_seconds=sum(row['elapsed_seconds']*row['allocated_gpus'] for row in new_jobs.values())
    require(old_seconds==prior['continuation_gpu_seconds'] and new_seconds==new['further_study_gpu_seconds'],'Accounting GPU-second totals differ')
    current_digest=source_digest();test_records=[]
    for scope in ENV_DIRS:
        for path in sorted((ROOT/scope).rglob('validation.json')):
            value=read_json(path);suites=value.get('suites',[])
            if value.get('status')!='passed' or not value.get('sources_unchanged') or not isinstance(suites,list):continue
            if {x.get('suite') for x in suites}!={'unit','integration'}:continue
            require(all(x.get('exit_code')==0 for x in suites) and sum(x['tests'] for x in suites)==value['total_tests'],'Passing test record has inconsistent counts: '+str(path))
            require(value['source_digest_before']==value['source_digest_after'],'Passing tests changed source')
            test_records.append({'path':path.relative_to(ROOT).as_posix(),'sha256':sha_file(path),'total_tests':value['total_tests'],'source_digest':value['source_digest_after'],'finished_utc':value.get('finished_utc'),'matches_current_source':value['source_digest_after']==current_digest})
            for suite in suites:add(ROOT/safe_relative(suite['log']))
    current_tests=[x for x in test_records if x['matches_current_source']]
    require(current_tests,'No complete passing CPU suite matches the final source digest')
    previous=read_json(EXPORT/Path(PREVIOUS).with_suffix('.json'));base=read_json(EXPORT/Path(BASE).with_suffix('.json'))
    require(base['archive_sha256']==BASE_SHA and (EXPORT/BASE).is_file(),'Original full archive identity missing/changed')
    require((EXPORT/PREVIOUS).is_file(),'Prior study-update archive missing')
    previous_files={row['path'] for row in previous['files']}
    require(previous_files<=set(entries),'New overlay omits prior study-update source files: '+str(sorted(previous_files-set(entries))))
    info={'created_utc':utc(),'client_date':'2026-11-28','kind':'further_study_overlay_superseding_prior_update','base_archive':BASE,'base_archive_sha256':BASE_SHA,'supersedes_archive':PREVIOUS,'supersedes_archive_sha256':previous['archive_sha256'],'base_and_prior_archive_hashes':'Identities pinned from their previously verified sidecars; earlier archives are never modified.','run_ids':sorted(run_ids),'jobs':jobs,'accounting_files':[PRIOR_ACCOUNTING,NEW_ACCOUNTING],'included_gpu_seconds':old_seconds+new_seconds,'prior_strict_gpu_seconds':old_seconds,'further_study_gpu_seconds':new_seconds,'further_study_estimated_su':new['estimated_further_study_su'],'estimated_su_is_not_posted_billing':True,'all_project_gpu_seconds':new['total_gpu_seconds'],'current_source_digest':current_digest,'software_validation':test_records,'latest_current_source_cpu_validation':max(current_tests,key=lambda x:x.get('finished_utc') or ''),'completed_pairs':sum(x['completed_pairs'] for x in jobs.values()),'camera_videos':sum(x['camera_videos'] for x in jobs.values()),'tensor_files':sum(x['tensor_files'] for x in jobs.values()),'submission_attempt_ids':sorted(set(attempt_records)),'excluded_paths':sorted(set(excluded_paths)),'exclusions':['top-level configs/local.yaml','model weights and installed environments','git internals, caches and bytecode','nested ZIP archives and partial exports'],'source_scope':'Current source/config/tests/docs plus all selected immutable completed runs; no assumed/proposed run is added.'}
    return entries,declared_hashes,info


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true');args=parser.parse_args()
    require(args.build and os.environ.get('CS689_FURTHER_STUDY_FINAL_DOCS_READY')=='1','Root must confirm final docs first; then set CS689_FURTHER_STUDY_FINAL_DOCS_READY=1 and pass --build')
    started=time.monotonic();sidecar=OUT.with_suffix('.json');checksum=OUT.with_suffix('.zip.sha256');partial=OUT.with_suffix('.zip.partial')
    publications=(OUT,sidecar,checksum);partials=(partial,sidecar.with_suffix('.json.partial'),checksum.with_suffix('.sha256.partial'))
    for path in (*publications,*partials):require(not path.exists() and not path.is_symlink(),'Refusing to overwrite an existing output: '+str(path))
    for path in publications:
        link=ROOT/'artifacts'/path.name;require(not link.exists() and not link.is_symlink(),'Refusing existing home artifact link: '+str(link))
    entries,pins,info=discover();before={name:signature(path) for name,path in entries.items()}
    require(all(name in entries for name in pins),'A scientific artifact pin is not included in the archive')
    EXPORT.mkdir(parents=True,exist_ok=True)
    readme=('Further development study update, November28,2026.\n\n'
        'Extract the original '+BASE+' first, then extract this ZIP into the same parent directory.\n'
        'This supplement supersedes '+PREVIOUS+'; that earlier update is not required.\n'
        'All original archives remain immutable. Complete reproduction still requires historical\n'
        'baseline/default artifacts and upstream example data already included in the original full ZIP.\n\n'
        'This archive contains current source/configuration/tests/documentation, both November28\n'
        'environment-evidence folders, the two earlier completed strict diagnostics, and every\n'
        'validated further-study job/run listed in final accounting, with native artifacts,\n'
        'display videos, audits, job receipts, matching submission attempts and Slurm logs.\n'
        'Counts and test totals are read from final records; see FURTHER_STUDY_UPDATE_MANIFEST.json.\n'
        'Read docs/further_study_findings_20261128.md and the preserved study protocols.\n\n'
        'No model weights, installed environment, top-level private allocation config, git internals,\n'
        'caches or nested ZIPs are included. Immutable historical records preserve original absolute\n'
        'paths and allocation identifiers for this private owner download; adapt explicit path\n'
        'arguments when reproducing elsewhere. No newly consumed final holdout is included.\n').encode()
    manifest=[];expected={}
    with zipfile.ZipFile(partial,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as archive:
        for index,(name,path) in enumerate(sorted(entries.items()),1):
            require(signature(path)==before[name],'Input changed before packing: '+name)
            digest=hashlib.sha256();count=0;zi=zipfile.ZipInfo.from_file(path,PREFIX+name);zi.compress_type=zipfile.ZIP_DEFLATED;zi._compresslevel=6
            with path.open('rb') as source,archive.open(zi,'w',force_zip64=True) as target:
                for block in iter(lambda:source.read(1024*1024),b''):target.write(block);digest.update(block);count+=len(block)
            value=digest.hexdigest();require(signature(path)==before[name] and count==before[name][2],'Input changed while packing: '+name)
            if name in pins:require(value==pins[name],'Saved scientific artifact differs from its declared hash: '+name)
            row={'path':name,'bytes':count,'sha256':value};manifest.append(row);expected[PREFIX+name]=row
            if index%500==0:print(json.dumps({'packed_original_files':index}),flush=True)
        readme_record={'path':GENERATED_README,'bytes':len(readme),'sha256':sha_bytes(readme)};archive.writestr(PREFIX+GENERATED_README,readme);expected[PREFIX+GENERATED_README]=readme_record
        payload=(json.dumps({**info,'original_files':len(manifest),'input_bytes':sum(x['bytes'] for x in manifest),'readme':readme_record,'files':manifest},indent=2,sort_keys=True)+'\n').encode()
        manifest_record={'path':GENERATED_MANIFEST,'bytes':len(payload),'sha256':sha_bytes(payload)};archive.writestr(PREFIX+GENERATED_MANIFEST,payload);expected[PREFIX+GENERATED_MANIFEST]=manifest_record
    with zipfile.ZipFile(partial) as archive:
        names=archive.namelist();require(len(names)==len(set(names))==len(expected) and set(names)==set(expected),'ZIP member inventory/duplicate check failed')
        for index,item in enumerate(archive.infolist(),1):
            path=PurePosixPath(item.filename);require(item.filename.startswith(PREFIX) and not path.is_absolute() and '..' not in path.parts and not stat.S_ISLNK(item.external_attr>>16),'Unsafe ZIP member: '+item.filename)
            digest=hashlib.sha256();count=0
            with archive.open(item) as source:
                for block in iter(lambda:source.read(1024*1024),b''):digest.update(block);count+=len(block)
            row=expected[item.filename];require(digest.hexdigest()==row['sha256'] and count==row['bytes'],'ZIP member hash/size mismatch: '+item.filename)
            if index%500==0:print(json.dumps({'verified_members':index}),flush=True)
    after_entries,_,after_info=discover();require(set(after_entries)==set(entries),'Input selection changed during packaging')
    require({k:v for k,v in after_info.items() if k!='created_utc'}=={k:v for k,v in info.items() if k!='created_utc'},'Derived accounting, audit, source, or test metadata changed during packaging')
    for row in manifest:
        name=row['path'];require(signature(entries[name])==before[name] and sha_file(entries[name])==row['sha256'],'Input changed after packing: '+name)
    require(after_info['current_source_digest']==info['current_source_digest'],'Final source changed during packaging')
    digest=sha_file(partial);result={**info,'archive':OUT.name,'archive_bytes':partial.stat().st_size,'archive_sha256':digest,'members':len(expected),'original_files':len(manifest),'input_bytes':sum(row['bytes'] for row in manifest),'all_members_sha256_verified':True,'all_members_sizes_verified':True,'inputs_unchanged':True,'input_selection_unchanged':True,'duplicate_members':0,'zip_symlinks':0,'files':manifest,'generated_members':[readme_record,manifest_record],'elapsed_seconds':time.monotonic()-started}
    partials[1].write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');partials[2].write_text(digest+'  '+OUT.name+'\n')
    # Hard-link publication fails if another writer has created an immutable destination.
    for temp,destination in zip(partials,publications):os.link(temp,destination);temp.unlink()
    for path in publications:(ROOT/'artifacts'/path.name).symlink_to(path)
    print(json.dumps({key:value for key,value in result.items() if key not in {'files','excluded_paths'}},indent=2),flush=True)


if __name__=='__main__':main()
