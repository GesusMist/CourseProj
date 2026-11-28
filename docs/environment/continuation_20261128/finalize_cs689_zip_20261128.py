"""Run only after the primary ZIP builder finishes and the parent authorizes it.

Add two unique historical source archives and update SNAPSHOT/integrity records.
Existing compressed members are copied by zip; original project files are read-only.
"""
from pathlib import Path, PurePosixPath
import datetime, hashlib, json, os, shutil, stat, subprocess, tempfile, time, zipfile

ROOT = Path('/home/shig/CS689Zhengzhong')
OUT = Path('/scratch/user/shig/cs689_causal_guidance/exports/CS689Zhengzhong_20261128.zip')
PREFIX = 'CS689Zhengzhong/'
ADDITIONS = ['artifacts/native_source_2bd76594ca8e5b086ea8.tar.gz',
             'artifacts/paired_source_ea79c011d7c106f54e63.tar.gz']
CAMPAIGNS = {
    'pilot_a7a01624017344a5e44d':18, 'pilot_d423ed55c70ad62139ce':12,
    'pilot_a2d00e0b7627c30764be':12, 'pilot_d113f4377475af3cc0c2':42,
    'pilot_df65187a49d6b9719443':15, 'pilot_0bf51c4b98cda6481e88':18,
    'pilot_0663059a0dd859e13d45':18,
}
DEFAULT_DIAGNOSTIC = 'guidance_diagnostic_20261127_89ed5fbd821f44120b3a'
STRICT_DIAGNOSTIC = 'guidance_diagnostic_strict_20261127_0ef3464485cbfdd23c1c'
EXPECTED_FOLDERS = set(CAMPAIGNS) | {'2bd76594ca8e5b086ea8','ea79c011d7c106f54e63',
    'pilot_51a013d45ce306eb7205','pilot_9d82e52831bacca0332e',DEFAULT_DIAGNOSTIC,STRICT_DIAGNOSTIC}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def structure_audit(z, metadata):
    names=z.namelist(); nameset=set(names)
    if len(names)!=len(nameset): raise RuntimeError('Duplicate ZIP member names')
    for item in z.infolist():
        path=PurePosixPath(item.filename)
        if not item.filename.startswith(PREFIX) or path.is_absolute() or '..' in path.parts:
            raise RuntimeError('Unsafe archive path: '+item.filename)
        if stat.S_ISLNK(item.external_attr>>16):raise RuntimeError('ZIP contains a symlink')
        if any(part in ('.git','__pycache__','.pytest_cache','.venv','node_modules') for part in path.parts):
            raise RuntimeError('Excluded internals in ZIP: '+item.filename)
    if PREFIX+'configs/local.yaml' in nameset:raise RuntimeError('Top-level private config included')
    if any(name.endswith(('.safetensors','.ckpt','checkpoint-10000.pt')) for name in names):
        raise RuntimeError('Model weight artifact in ZIP')
    for rel in ADDITIONS:
        if PREFIX+rel not in nameset:raise RuntimeError('Unique source snapshot missing')
    base=PREFIX+'results/milestone2/'
    folders={name[len(base):].split('/')[0] for name in names if name.startswith(base)}
    if folders!=EXPECTED_FOLDERS:raise RuntimeError('Result folder inventory differs')
    comparisons={}; cases=set(); units=set(); campaign_units=set()
    for run,count in CAMPAIGNS.items():
        start=base+run+'/'
        pairs=[name for name in names if name.startswith(start) and name.endswith('/pair.json')]
        videos=[name for name in names if name.startswith(start) and name.endswith('.mp4')]
        if len(pairs)!=count or len(videos)!=count*6:
            raise RuntimeError('Comparison pair/video count differs: '+run)
        if json.loads(z.read(start+'run.json'))['status']!='completed':
            raise RuntimeError('Comparison campaign is not completed')
        for name in pairs:
            pair=json.loads(z.read(name))
            if pair['status']!='completed' or pair['split']!='dev' or pair['decoder_policy']!='sequence_safe':
                raise RuntimeError('Invalid included comparison pair')
            cases.add(pair['case_id']); units.add((pair['case_id'],pair['seed']))
            campaign_units.add((run,pair['case_id'],pair['seed']))
        comparisons[run]={'pairs':len(pairs),'camera_videos':len(videos)}
    if len(cases)!=15 or len(units)!=25 or len(campaign_units)!=49:
        raise RuntimeError('Distinct development identity counts differ')
    default=json.loads(z.read(base+DEFAULT_DIAGNOSTIC+'/run.json'))
    strict=json.loads(z.read(base+STRICT_DIAGNOSTIC+'/run.json'))
    default_tensors=sum(name.startswith(base+DEFAULT_DIAGNOSTIC+'/') and name.endswith('.pt') for name in names)
    strict_tensors=sum(name.startswith(base+STRICT_DIAGNOSTIC+'/') and name.endswith('.pt') for name in names)
    if default['status']!='completed' or default_tensors!=27 or not default['sources_unchanged'] or not default['frozen_state_unchanged']:
        raise RuntimeError('Completed default diagnostic evidence differs')
    if strict['status']!='failed' or strict_tensors or strict['branches'] or strict['completed_stages']:
        raise RuntimeError('Failed strict attempt scope differs')
    for needed in ['README.md','STATUS.md','docs/environment/requirements.lock.txt','manifests/assets.jsonl',
                   'reports/milestone2/main.pdf','reports/milestone2/case_atlas/index.html',
                   'annotations/motion_review_20261127/assistant_review.json','third_party/Ctrl-World/LICENSE.txt',
                   'third_party/Ctrl-World/config.py']:
        if PREFIX+needed not in nameset:raise RuntimeError('Required project file missing: '+needed)
    return {'status':'passed','members':len(names),'result_folders':len(folders),
            'comparison_campaigns':len(comparisons),'comparison_pairs':sum(x['pairs'] for x in comparisons.values()),
            'comparison_camera_videos':sum(x['camera_videos'] for x in comparisons.values()),
            'distinct_development_inputs':len(cases),'case_seed_units':len(units),'campaign_case_seed_units':len(campaign_units),
            'completed_default_diagnostic_tensor_files':default_tensors,'failed_strict_diagnostic_tensor_files':strict_tensors,
            'unique_native_paired_source_archives_included':True,'top_level_local_config_excluded':True,
            'immutable_nested_execution_configs_retained':True,'symlinks':0,'duplicate_names':0,'campaigns':comparisons}


def main():
    if os.environ.get('CS689_ZIP_FINALIZE_AUTHORIZED')!='1':
        raise RuntimeError('Parent confirmation required: set CS689_ZIP_FINALIZE_AUTHORIZED=1 only after builder completion')
    started=time.monotonic(); sidecar=OUT.with_suffix('.json')
    if not OUT.is_file() or OUT.with_suffix('.zip.partial').exists() or not sidecar.is_file():
        raise RuntimeError('Primary builder has not published the completed archive and sidecar')
    old=json.loads(sidecar.read_text())
    if not old.get('all_members_sha256_verified') or not old.get('inputs_unchanged'):
        raise RuntimeError('Primary builder integrity checks did not pass')
    with zipfile.ZipFile(OUT) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise RuntimeError('Primary archive has duplicate names')
        metadata=json.loads(z.read(PREFIX+'SNAPSHOT.json'))
        readme=z.read(PREFIX+'PACKAGE_README.txt')
        if metadata['files']!=old['files']:raise RuntimeError('Internal/external file manifests differ')
        if any(PREFIX+rel in names for rel in ADDITIONS):raise RuntimeError('Archive already includes an addition; refusing ambiguous repeat')
        if len(names)!=len(metadata['files'])+2:raise RuntimeError('Primary member inventory differs')
    stage=Path(tempfile.mkdtemp(prefix='cs689_zip_finalize_20261128_',dir='/tmp'))
    manifest=list(metadata['files']); addition_records=[]
    for rel in ADDITIONS:
        source=ROOT/rel; target=stage/PREFIX/rel
        if not source.is_file() or source.is_symlink():raise RuntimeError('Unique original source archive missing')
        target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target)
        item={'path':rel,'bytes':source.stat().st_size,'sha256':sha(source)}
        if sha(target)!=item['sha256']:raise RuntimeError('Staged source differs')
        manifest.append(item); addition_records.append(item)
    manifest.sort(key=lambda x:x['path'])
    metadata['files']=manifest
    metadata['excluded']=['git internals','bytecode/cache','top-level local allocation config; immutable historical execution configs retained',
                          'model weights','installed environment','duplicate top-level handoff archive bundles']
    metadata['finalized_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    metadata['finalization_note']='Added two unique historical native/paired execution-source archives, preserving their exact original bytes. Nested historical allocation settings remain intact for the owner download; top-level configs/local.yaml remains excluded.'
    payload=(json.dumps(metadata,indent=2,sort_keys=True)+'\n').encode()
    snapshot=stage/PREFIX/'SNAPSHOT.json';snapshot.write_bytes(payload)
    relative=[PREFIX+rel for rel in ADDITIONS]+[PREFIX+'SNAPSHOT.json']
    # Normal zip update copies all existing compressed members, replacing only the staged snapshot and adding two small archives.
    subprocess.run(['/usr/bin/zip','-q',str(OUT),*relative],cwd=stage,check=True)
    expected={PREFIX+x['path']:x['sha256'] for x in manifest}
    expected[PREFIX+'PACKAGE_README.txt']=hashlib.sha256(readme).hexdigest()
    expected[PREFIX+'SNAPSHOT.json']=hashlib.sha256(payload).hexdigest()
    with zipfile.ZipFile(OUT) as z:
        names=z.namelist()
        if len(names)!=len(expected) or set(names)!=set(expected):raise RuntimeError('Final member inventory or duplicates differ')
        for i,(name,digest) in enumerate(expected.items()):
            h=hashlib.sha256()
            with z.open(name) as f:
                for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
            if h.hexdigest()!=digest:raise RuntimeError('Final member hash mismatch: '+name)
            if (i+1)%1000==0:print(json.dumps({'verified_members':i+1}),flush=True)
        structure=structure_audit(z,metadata)
    for item in addition_records:
        if sha(ROOT/item['path'])!=item['sha256']:raise RuntimeError('Original added source changed during finalization')
    digest=sha(OUT)
    record={**old,'archive_bytes':OUT.stat().st_size,'archive_sha256':digest,'members':len(expected),
            'original_files':len(manifest),'input_bytes':sum(x['bytes'] for x in manifest),
            'all_members_sha256_verified':True,'files':manifest,'finalized_utc':metadata['finalized_utc'],
            'finalization':{'previous_archive_sha256':old['archive_sha256'],'added_original_files':addition_records,
                'updated_member':'SNAPSHOT.json','archive_method':'normal zip update; existing compressed members copied',
                'original_project_files_modified':False,'all_members_reverified_after_update':True,
                'elapsed_seconds':time.monotonic()-started},'structure_validation':structure}
    temp=sidecar.with_name(sidecar.name+'.finalizing');temp.write_text(json.dumps(record,indent=2,sort_keys=True)+'\n');os.replace(temp,sidecar)
    checksum=OUT.with_suffix('.zip.sha256');temp=checksum.with_name(checksum.name+'.finalizing');temp.write_text(digest+'  '+OUT.name+'\n');os.replace(temp,checksum)
    print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2),flush=True)

if __name__=='__main__':main()
