#!/usr/bin/env python3
"""Package the checked standalone editor and human-readable instructions."""
from pathlib import Path
import datetime
import hashlib
import json
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'artifacts/CS689Zhengzhong_background_region_editor_20261130'

def sha(data):
    return hashlib.sha256(data).hexdigest()

def main():
    html = BASE.with_suffix('.html')
    archive = BASE.with_suffix('.zip')
    manifest = json.loads((HERE/'build_manifest.json').read_text())
    assert sha(html.read_bytes()) == manifest['html_sha256']
    browser = json.loads((HERE/'browser_checks/browser_test_v2.json').read_text())
    assert browser['status'] == 'passed' and browser['html_sha256'] == manifest['html_sha256']
    assert not archive.exists(), 'Refuse to overwrite a published package'
    members = {'background_region_editor.html':html.read_bytes(), 'README.txt':(HERE/'README.txt').read_bytes()}
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for name, raw in members.items():
            info=zipfile.ZipInfo(name, date_time=(2026,11,30,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644 << 16
            z.writestr(info, raw)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and set(z.namelist()) == set(members)
        for name, raw in members.items():
            assert z.read(name) == raw
    record={
        'kind':'self_contained_background_region_editor',
        'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'pack_id':manifest['pack_id'], 'catalog_sha256':manifest['catalog_sha256'],
        'case_count':15, 'external_camera_image_count':30,
        'html':{'path':str(html.relative_to(ROOT)),'bytes':html.stat().st_size,'sha256':sha(html.read_bytes())},
        'zip':{'path':str(archive.relative_to(ROOT)),'bytes':archive.stat().st_size,'sha256':sha(archive.read_bytes())},
        'members':[{'name':n,'bytes':len(raw),'sha256':sha(raw)} for n,raw in members.items()],
        'member_bytes_verified':True, 'gpu_jobs_launched':0, 'human_annotations_created':False,
        'historical_masks_replaced':False, 'final_holdout_used':False,
        'annotations_status':'blank_new_masks_until_user_reviews',
    }
    checks={}
    for path in sorted(HERE.rglob('*.json')):
        if path.name not in {'catalog.json','source_inventory.json'}:
            checks[str(path.relative_to(ROOT))]=sha(path.read_bytes())
    record['build_and_check_records']=checks
    BASE.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    BASE.with_suffix('.zip.sha256').write_text(record['zip']['sha256']+'  '+archive.name+'\n')
    print(json.dumps({'html':record['html'],'zip':record['zip'],'zip_members':len(members)},indent=2))

if __name__=='__main__':
    main()
