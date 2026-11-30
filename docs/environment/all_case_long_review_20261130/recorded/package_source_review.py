#!/usr/bin/env python3
"""Package the verified local source review, requiring an independent audit."""
import argparse, hashlib, json, zipfile
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
PREFIX='CS689Zhengzhong_5second_source_videos_20261130'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--audit',type=Path,required=True);ap.add_argument('--build',action='store_true');args=ap.parse_args()
 if not args.build:raise SystemExit('Add --build after the independent audit has passed.')
 review=HERE/'review';manifest=json.loads((review/'manifest.json').read_text());audit_path=args.audit.resolve();audit=json.loads(audit_path.read_text())
 assert manifest['status']=='passed' and manifest['source_inputs_unchanged'] is True
 assert audit['status']=='passed' and not audit.get('problems',[])
 assert audit['output_manifest_sha256']==sha(review/'manifest.json')
 archive=ROOT/'artifacts'/f'{PREFIX}.zip';partial=archive.with_suffix('.zip.partial');sidecar=archive.with_suffix('.integrity.json')
 if any(p.exists() for p in [archive,partial,sidecar]):raise SystemExit('Refusing to replace any existing archive, partial, or integrity record.')
 expected={m['path']:m for m in manifest['members']}
 present={str(p.relative_to(review)) for p in review.rglob('*') if p.is_file()}
 assert present==set(expected)|{'manifest.json'}
 for name,row in expected.items():
  p=review/name;assert not p.is_symlink() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],name
 for name,digest in manifest['inputs'].items():assert sha(Path(name))==digest,('source changed',name)
 files={str(p.relative_to(review)):p for p in review.rglob('*') if p.is_file()}
 files['evidence/independent_media_verification.json']=audit_path
 files['evidence/context_scope.json']=HERE.parent/'context_scope.json'
 files['evidence/catalog.json']=ROOT/'annotations/background_review_20261130/catalog.json'
 files['evidence/source_inventory.json']=ROOT/'annotations/background_review_20261130/source_inventory.json'
 files['evidence/package_source_review.py']=Path(__file__)
 files['evidence/visual_review.json']=HERE/'visual_review.json'
 files['evidence/check_browser_review.py']=HERE/'check_browser_review.py'
 browser=HERE/'browser_check/result.json'
 if browser.exists():
  b=json.loads(browser.read_text());assert b['status']=='passed' and b['manifest_sha256']==sha(review/'manifest.json')
  files['evidence/browser_check.json']=browser
  files['evidence/desktop_1440.png']=HERE/'browser_check/desktop_1440.png'
 pins={name:{'sha256':sha(p),'bytes':p.stat().st_size} for name,p in files.items()}
 notes=('Open index.html or any MP4 directly. All 15 contexts play for five seconds at the source frame rate.\n'
        'Case 2 contains the editor image at1.4s; case6 at3.4s. See README.txt for provenance and timing.\n'
        'This is a standalone viewing archive, not a replacement for the project/source dataset backup.\n'
        'The included builder is a provenance copy; exact re-execution requires its original repository\n'
        'path and the pinned original source files listed in manifest.json.\n').encode()
 pins['BUNDLE_NOTES.txt']={'sha256':hashlib.sha256(notes).hexdigest(),'bytes':len(notes)}
 with zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for name,p in sorted(files.items()):
   assert not p.is_symlink() and '..' not in Path(name).parts and not name.endswith(('.zip','.partial'))
   z.write(p,f'{PREFIX}/{name}')
  z.writestr(f'{PREFIX}/BUNDLE_NOTES.txt',notes)
 with zipfile.ZipFile(partial) as z:
  assert z.testzip() is None
  assert set(z.namelist())=={f'{PREFIX}/{name}' for name in pins}
  for name,row in pins.items():
   data=z.read(f'{PREFIX}/{name}');assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256'],name
 for name,p in files.items():assert p.stat().st_size==pins[name]['bytes'] and sha(p)==pins[name]['sha256'],name
 assert {str(p.relative_to(review)) for p in review.rglob('*') if p.is_file()}==present
 for name,digest in manifest['inputs'].items():assert sha(Path(name))==digest,('source changed during packaging',name)
 partial.rename(archive)
 record={'status':'passed','kind':'verified_source_video_context_archive','created_utc':datetime.now(timezone.utc).isoformat(),
         'archive_path':str(archive),'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
         'members':pins,'member_count':len(pins),'all_members_verified_after_write':True,
         'inputs_unchanged':True,'output_manifest_sha256':sha(review/'manifest.json'),
         'independent_audit_path':str(audit_path),'independent_audit_sha256':sha(audit_path),
         'package_script_sha256':sha(Path(__file__))}
 sidecar.write_text(json.dumps(record,indent=2)+'\n')
 print(json.dumps({k:v for k,v in record.items() if k!='members'},indent=2))
if __name__=='__main__':main()
