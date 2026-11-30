#!/usr/bin/env python3
"""Independent CPU arithmetic audit; never imports the producing evaluator."""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
RAW=ROOT/'artifacts/CS689_marked_background_regions.json'
MASK_MANIFEST=ROOT/'annotations/user_background_20261130/manifest.json'
RAW_SHA='60e5defa734e95b197aa7b887e89c6d426e361787d8bb9d7cd349378e12802cd'
MASK_MANIFEST_SHA='fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
PROPAGATE={'official_899_start18':'official_899_start8','official_899_start113':'official_899_start8','official_1799_start6':'official_1799_start23','official_1799_start14':'official_1799_start23','official_18599_start1':'official_18599_start14','official_18599_start10':'official_18599_start14'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
class Audit:
 def __init__(self):self.checks=0;self.problems=[];self.inputs={};self.max_numeric_error=0.
 def check(self,ok,label):
  self.checks+=1
  if not bool(ok):self.problems.append(label)
 def equal(self,x,y,label):self.check(np.array_equal(x,y),label)
 def near(self,x,y,label,atol=1e-12):
  if x is None or y is None:self.check(x is None and y is None,label);return
  x=float(x);y=float(y);error=abs(x-y);self.max_numeric_error=max(self.max_numeric_error,error)
  self.check(math.isfinite(x) and math.isfinite(y) and error<=atol,label)
 def pin(self,p,expected=None):
  p=Path(p);d=sha(p);self.inputs[str(p)]=d
  if expected is not None:self.check(d==expected,'input hash '+str(p))
  return d
 def unchanged(self):
  for p,d in self.inputs.items():self.check(sha(p)==d,'input unchanged '+p)

def independent_masks(a):
 a.pin(RAW,RAW_SHA);a.pin(MASK_MANIFEST,MASK_MANIFEST_SHA)
 raw=read(RAW);manifest=read(MASK_MANIFEST)
 originals={}
 for t in raw['tasks']:
  r=t['mask_rle'];counts=r['counts'];a.check(r['order']=='row-major-yx' and r['start_value']==0,'RLE order '+t['task_id'])
  a.check(all(type(n) is int and n>=0 for n in counts) and sum(counts)==192*320,'RLE lengths '+t['task_id'])
  # Independent expansion: alternating runs directly into a flattened native raster.
  flat=np.repeat(np.arange(len(counts),dtype=np.uint64)%2,np.asarray(counts,dtype=np.int64)).astype(np.uint8)
  mask=flat.reshape(192,320);a.check(int(mask.sum())==t['selected_pixels'],'raw pixel count '+t['task_id'])
  originals[t['task_id']]=mask
 a.check(len(originals)==30 and len(manifest['tasks'])==30,'30 task identities')
 a.check(manifest['propagation_map']==PROPAGATE,'explicit authorized same-episode mapping')
 a.check(manifest['old_cohorts_rewritten'] is False and manifest['old_masks_overwritten'] is False,'historical nonreplacement declarations')
 result={};direct=inherited=0
 for t in manifest['tasks']:
  cid=t['case_id'];view=t['view_index'];source=PROPAGATE.get(cid,cid);sid=f'{source}__view{view}'
  a.check(t['source_task_id']==sid and t['source_case_id']==source,'source lineage '+t['task_id'])
  a.check(t['same_coordinate_copy']==(source!=cid),'copy status '+t['task_id'])
  a.check(t['erosion_pixels']==0 and not t['registration_performed'] and not t['subset_selection_performed'],'no mask alteration '+t['task_id'])
  expected=originals[sid]
  a.check(int(expected.sum())>0,'authorized nonempty source '+t['task_id'])
  a.pin(ROOT/t['mask_path'],t['mask_sha256']);actual=np.load(ROOT/t['mask_path'],allow_pickle=False)
  a.equal(actual,expected,'exact authorized raster '+t['task_id'])
  a.check(actual.dtype==np.uint8 and actual.shape==(192,320),'raster type '+t['task_id'])
  a.pin(ROOT/t['mask_png_path'],t['mask_png_sha256']);png=np.asarray(Image.open(ROOT/t['mask_png_path']))
  a.equal(png,expected*255,'exact PNG '+t['task_id'])
  a.check(t['selected_pixels']==int(expected.sum()),'manifest pixel count '+t['task_id'])
  a.near(t['coverage'],float(expected.mean()),'manifest coverage '+t['task_id'])
  a.check(hashlib.sha256(expected.tobytes()).hexdigest()==t['native_binary_raster_sha256'],'native raster digest '+t['task_id'])
  result[(cid,view)]=expected.astype(bool)
  if source==cid:direct+=1
  else:inherited+=1
 a.check((direct,inherited)==(18,12),'18 direct +12 authorized inherited masks')
 return result,manifest

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--masks-only',action='store_true');args=ap.parse_args()
 a=Audit();masks,manifest=independent_masks(a)
 if not args.masks_only:raise SystemExit('Historical-score schema integration pending; use --masks-only for the completed exact-raster stage.')
 a.unchanged();out=HERE/'independent_mask_raster_verification.json'
 if out.exists():raise SystemExit('Preserve existing verification output')
 result={'kind':'independent_returned_mask_raster_verification','status':'passed' if not a.problems else 'failed','created_utc':datetime.now(timezone.utc).isoformat(),'checks':a.checks,'problems':a.problems,'raw_return_sha256':RAW_SHA,'mask_manifest_sha256':MASK_MANIFEST_SHA,'masks':len(masks),'all_selected_pixels_preserved':not a.problems,'inputs':a.inputs,'max_numeric_error':a.max_numeric_error,'script_sha256':sha(__file__)}
 out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='inputs'},indent=2))
 if a.problems:raise SystemExit(1)
if __name__=='__main__':main()
