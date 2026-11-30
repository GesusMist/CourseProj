"""CPU pixel/source integrity audit; does not validate anatomical judgments."""
import hashlib,json,datetime
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]; OUT=Path(__file__).resolve().parent

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()

def main():
 e=json.loads((OUT/'motion_feasibility_export.json').read_text()); p=json.loads((OUT/'motion_feasibility_protocol.json').read_text())
 assert e['protocol_sha256']==sha(OUT/'motion_feasibility_protocol.json')
 assert e['script_sha256']==sha(OUT/'build_motion_feasibility.py')
 assert len(e['frames'])==60 and len(e['sheets'])==12 and len(e['source_pairs'])==24
 assert len({x['path'] for x in e['frames']})==60
 assert Counter(x['source_kind'] for x in e['frames'])=={'observed_initial':3,'recorded_future_evaluation_only':9,'generated_endpoint_evaluation_only':48}
 for path,digest in p['source_audit_pins'].items():assert sha(ROOT/path)==digest,path
 for path,digest in e['source_run_pins'].items():assert sha(ROOT/path)==digest,path
 for path,digests in e['source_pairs'].items():
  q=ROOT/path
  assert sha(q/'pair.json')==digests['pair_sha256']
  assert sha(q/'arrays.npz')==digests['arrays_sha256']
 for path,digest in e['sheets'].items():assert sha(OUT/path)==digest,path
 grouped=defaultdict(list)
 for f in e['frames']:grouped[f['source_arrays']].append(f)
 for source,frames in grouped.items():
  with np.load(ROOT/source,allow_pickle=False) as z:
   for f in frames:
    a=z[f['array_key']][f['view']]
    if f['array_key']!='initial':a=a[f['slot']]
    assert a.shape==(3,192,320) and a.dtype==np.float32
    assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==f['native_bytes_sha256']
    actual=np.asarray(Image.open(OUT/f['path']).convert('RGB'))
    # Reconstruct the declared float32-to-uint8 display conversion.
    expected_native=(a.transpose(1,2,0)*np.float32(255)).round().astype(np.uint8)
    assert actual.shape==(192,320,3) and np.array_equal(actual,expected_native)
    assert sha(OUT/f['path'])==f['image_sha256']
 for c in p['choices']:
  observed=next(f for f in e['frames'] if f['case_id']==c['case_id'] and f['source_kind']=='observed_initial')
  assert np.array_equal(np.asarray(Image.open(ROOT/c['initial_image'])),np.asarray(Image.open(OUT/observed['path'])))
 tasks=json.loads((ROOT/'annotations/motion_review_20261127/review_tasks.json').read_text())['tasks']
 assert len(tasks)==30 and all(t['review_status']=='unreviewed' for t in tasks)
 result={'schema_version':'offline_motion_feasibility_integrity_v1','status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'verifier_sha256':sha(Path(__file__)),'protocol_sha256':sha(OUT/'motion_feasibility_protocol.json'),'export_sha256':sha(OUT/'motion_feasibility_export.json'),'checks':{'frame_sources_and_png_pixels_exact':60,'source_pair_hashes_verified':24,'source_array_hashes_verified':24,'source_run_hashes_verified':2,'sheet_hashes_verified':12,'initial_images_identical_to_prespecified_camera_images':3,'old_human_tasks_still_unreviewed':30,'landmark_or_action_accuracy_validated':False},'scope':'Integrity only; anatomical visibility judgments and human reliability not validated.'}
 with (OUT/'motion_feasibility_integrity.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(result['checks']))
if __name__=='__main__':main()
