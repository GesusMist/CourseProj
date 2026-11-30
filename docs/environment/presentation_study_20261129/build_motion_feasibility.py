"""Export frozen observational feasibility sheets; CPU only, no model or labels."""
from pathlib import Path
import json, hashlib, datetime
import numpy as np
from PIL import Image, ImageDraw
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
PROTOCOL=OUT/'motion_feasibility_protocol.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def native_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()

def main():
    protocol=json.loads(PROTOCOL.read_text()); records=[]; pairs={}; runs={}; checks=[]
    frames=OUT/'motion_frames'; sheets=OUT/'motion_sheets'
    frames.mkdir(exist_ok=False);sheets.mkdir(exist_ok=False)
    cache={}
    def get(case,seed,campaign,method):
        key=(case,seed,campaign,method)
        if key not in cache:
            p=ROOT/'results/milestone2'/campaign/f'{case}_seed{seed}_{method}'
            record=json.loads((p/'pair.json').read_text()); ap=p/'arrays.npz'; digest=sha(ap)
            assert digest==record['arrays_sha256'],str(ap)
            assert record['case_id']==case and record['seed']==seed and record['method']==method
            assert record['status']=='completed' and record['split']=='dev'
            with np.load(ap,allow_pickle=False) as z:
                data={k:z[k] for k in ['initial','factual_reference','generated_a','generated_b']}
            assert data['initial'].shape==(3,3,192,320)
            assert all(data[k].shape==(3,5,3,192,320) for k in ['factual_reference','generated_a','generated_b'])
            assert all(a.dtype==np.float32 and np.isfinite(a).all() and a.min()>=0 and a.max()<=1 for a in data.values())
            pairs[str(p.relative_to(ROOT))]={'pair_sha256':sha(p/'pair.json'),'arrays_sha256':digest,'matched_inputs':record['matched_inputs']}
            rp=p.parent/'run.json';runs[str(rp.relative_to(ROOT))]=sha(rp)
            cache[key]=(data,ap)
        return cache[key]
    def save_frame(array,name,source,key,view,slot,meta):
        p=frames/f'{name}.png'; assert not p.exists()
        rgb=np.rint(np.transpose(array,(1,2,0)).clip(0,1)*255).astype(np.uint8)
        Image.fromarray(rgb).save(p)
        rec={'path':str(p.relative_to(OUT)),'image_sha256':sha(p),'source_arrays':str(source.relative_to(ROOT)),'array_key':key,'view':view,'slot':slot,'native_dtype':str(array.dtype),'native_shape':list(array.shape),'native_bytes_sha256':native_sha(array),**meta}
        records.append(rec);return rec
    def panel(path,crop=None):
        with Image.open(OUT/path) as img:img=img.convert('RGB')
        if crop is not None:img=img.crop(crop).resize((240,240),Image.Resampling.NEAREST)
        return img
    for choice in protocol['choices']:
        case,view=choice['case_id'],choice['view']; crop=choice['crop_xyxy']; initial=None; factual=None; ref_records=[]
        for seed in protocol['seeds']:
            entries=[]
            for label,location in protocol['methods'].items():
                campaign,method=location.split('/');data,path=get(case,seed,campaign,method)
                if initial is None:
                    initial=data['initial'].copy();factual=data['factual_reference'].copy()
                    for slot in protocol['reference_slots']:
                        key='initial' if slot==0 else 'factual_reference'
                        arr=data[key][view] if slot==0 else data[key][view,slot]
                        ref_records.append(save_frame(arr,f'{case}_view{view}_recorded_slot{slot}',path,key,view,slot,{'case_id':case,'source_kind':'observed_initial' if slot==0 else 'recorded_future_evaluation_only'}))
                assert np.array_equal(initial,data['initial']) and np.array_equal(factual,data['factual_reference'])
                checks.append({'case_id':case,'seed':seed,'method':label,'initial_and_factual_exact_to_case_reference':True})
                for branch,key in [('replay','generated_a'),('hold','generated_b')]:
                    slot=protocol['generated_endpoint_slot']
                    rec=save_frame(data[key][view,slot],f'{case}_view{view}_seed{seed}_{label}_{branch}_slot{slot}',path,key,view,slot,{'case_id':case,'seed':seed,'method':label,'branch':branch,'source_kind':'generated_endpoint_evaluation_only'})
                    entries.append((f'{label} {branch} / slot{slot}',rec))
            refs={r['slot']:r for r in ref_records}
            arranged=[('observed initial / slot0',refs[0]),('recorded endpoint / slot4',refs[4]),('recorded future / slot1',refs[1]),('recorded future / slot2',refs[2])]+entries
            for kind in ['full','crop']:
                pw,ph=(320,192) if kind=='full' else (240,240)
                canvas=Image.new('RGB',(pw*2+24,(ph+24)*6+58),'white');draw=ImageDraw.Draw(canvas)
                draw.text((8,6),f'{case} view{view} seed{seed} / {kind} / unblinded assistant feasibility',fill='black')
                draw.text((8,23),'No human labels, calibration, action accuracy or method ranking',fill='black')
                for i,(label,rec) in enumerate(arranged):
                    x=8+(i%2)*(pw+8);y=52+(i//2)*(ph+24)
                    draw.text((x,y),label,fill='black');canvas.paste(panel(rec['path'],crop if kind=='crop' else None),(x,y+17))
                dest=sheets/f'{case}_view{view}_seed{seed}_{kind}.png';canvas.save(dest)
        cache.clear()
    result={'schema_version':'offline_motion_feasibility_export_v1','status':'completed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(PROTOCOL),'frame_count':len(records),'unique_frame_sources':len({(r['source_arrays'],r['array_key'],r['view'],r['slot']) for r in records}),'case_seed_units':6,'sheets':{str(p.relative_to(OUT)):sha(p) for p in sorted(sheets.glob('*.png'))},'source_run_pins':runs,'source_pairs':pairs,'shared_initial_reference_checks':checks,'frames':records,'reviewer_type':'assistant','human_labels_created':0,'landmark_coordinates_created':0,'action_scores_created':0,'immutable_old_artifacts':True,'heldout_consumed':False}
    with (OUT/'motion_feasibility_export.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'status':result['status'],'frames':len(records),'sheets':len(result['sheets']),'pairs':len(pairs),'shared_input_checks':len(checks)}))
if __name__=='__main__':main()
