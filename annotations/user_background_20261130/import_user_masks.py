#!/usr/bin/env python3
"""Import exact user rasters and explicitly requested same-camera propagation.

No historical mask/cohort edits; no morphology, registration, or model work.
The original UI statuses remain unchanged. Separate conversation authorization
permits all nonempty returned masks, including drafts, for the revised study.
"""
from __future__ import annotations
import collections
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
RAW = ROOT / 'artifacts/CS689_marked_background_regions.json'
CATALOG = ROOT / 'annotations/background_review_20261130/catalog.json'
VALIDATOR = ROOT / 'annotations/background_review_20261130/validate_return.py'
EXPECTED_RAW = '60e5defa734e95b197aa7b887e89c6d426e361787d8bb9d7cd349378e12802cd'
EXPECTED_CATALOG = '6f80e13c10f062862da83ea7b3157f1be20278dc677f9272ebcd37edf138b6f1'
PROPAGATION = {
    'official_899_start18':'official_899_start8',
    'official_899_start113':'official_899_start8',
    'official_1799_start6':'official_1799_start23',
    'official_1799_start14':'official_1799_start23',
    'official_18599_start1':'official_18599_start14',
    'official_18599_start10':'official_18599_start14',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rawsha(value):
    return hashlib.sha256(value).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def rel(path):
    return str(Path(path).relative_to(ROOT))


def overlay(image, mask):
    a = np.asarray(image.convert('RGB')).copy()
    chosen = mask.astype(bool)
    a[chosen] = np.rint(.65*a[chosen] + .35*np.array([0,210,160])).astype(np.uint8)
    # Boundary is a visual display layer only; the exact binary raster is saved separately.
    edge = chosen.copy()
    interior = chosen.copy()
    interior[1:] &= chosen[:-1]; interior[:-1] &= chosen[1:]
    interior[:,1:] &= chosen[:,:-1]; interior[:,:-1] &= chosen[:,1:]
    edge &= ~interior
    a[edge] = [255,220,0]
    return Image.fromarray(a)


def sheets(tasks, catalog_cases):
    font = ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans.ttf',13)
    bold = ImageFont.truetype('/usr/share/fonts/dejavu/DejaVuSans.ttf',16)
    by_task = {x['task_id']:x for x in tasks}
    outputs = []
    for origin in ('direct','inherited'):
        cases = [c for c in catalog_cases if by_task[c['case_id']+'__view0']['mask_origin'] == origin]
        for page in range((len(cases)+2)//3):
            subset = cases[page*3:page*3+3]
            canvas = Image.new('RGB',(672,60+len(subset)*254),'#f2f5f8')
            d = ImageDraw.Draw(canvas)
            d.text((12,10),f'User masks: {origin} regions, page {page+1}',font=bold,fill='#163443')
            d.text((12,34),'Green = selected pixels; yellow = display boundary. Native coordinates.',font=font,fill='#163443')
            ids = []
            for row,c in enumerate(subset):
                for view in (0,1):
                    task = by_task[c['case_id']+f'__view{view}'];ids.append(task['task_id'])
                    x=12+view*332;y=60+row*254
                    d.text((x,y),task['task_id'],font=font,fill='#163443')
                    d.text((x,y+18),f"{task['selected_pixels']} px ({task['coverage']:.1%}); from frame {task['source_frame_index']}",font=font,fill='#163443')
                    d.text((x,y+36),f"Target frame {task['target_frame_index']}; source UI {task['source_ui_status']}",font=font,fill='#163443')
                    canvas.paste(Image.open(ROOT/task['overlay_path']).convert('RGB'),(x,y+54))
            path = OUT/'contact_sheets'/f'{origin}_{page+1:02d}.png'
            canvas.save(path)
            outputs.append({'path':rel(path),'sha256':sha(path),'task_ids':ids,'origin':origin})
    return outputs


def main():
    if (OUT/'manifest.json').exists() or (OUT/'masks').exists():
        raise RuntimeError('Refusing to overwrite an existing user-mask import')
    checks=0;protected={}
    def require(ok,label):
        nonlocal checks
        checks+=1
        if not bool(ok):
            raise AssertionError(label)
    def pin(path,expected=None):
        digest=sha(path)
        if expected is not None:
            require(digest==expected,'Protected input hash: '+str(path))
        protected[rel(path)]=digest
        return digest
    pin(RAW,EXPECTED_RAW);pin(CATALOG,EXPECTED_CATALOG);pin(VALIDATOR)
    spec=importlib.util.spec_from_file_location('prior_return_validator',VALIDATOR)
    validator=importlib.util.module_from_spec(spec);spec.loader.exec_module(validator)
    data,raw=validator.read_json(RAW)
    catalog,catalog_raw=validator.read_json(CATALOG,32*1024*1024)
    report,rasters=validator.validate_return(data,catalog,EXPECTED_CATALOG)
    report.update(return_sha256=EXPECTED_RAW,validator_sha256=sha(VALIDATOR),validated_at=datetime.now(timezone.utc).isoformat())
    trusted={t['task_id']:t for t in catalog['tasks']}
    returned={t['task_id']:t for t in data['tasks']}
    preferred={r['case_id']:r['view_index'] for r in data['preferred_views']}
    require(len(trusted)==len(returned)==30,'Thirty exact task identities')
    require(sum(bool(sum(r)) for r in rasters.values())==18,'Eighteen nonempty directly drawn masks')
    previous=json.loads((ROOT/'annotations/background_review_20261130/source_audit.json').read_text())
    for path,digest in catalog['source_cohort_hashes'].items():pin(ROOT/path,digest)
    for path,digest in previous['historical_mask_hashes'].items():pin(ROOT/path,digest)
    pin(ROOT/'artifacts/CS689Zhengzhong_background_region_editor_20261130.html','ac6e0680f99c188429999448025f5d2996a26750f287eacd0930d9fd1d90ad5c')
    for p in ('annotations/review_tasks.json','annotations/review_tasks.jsonl','annotations/reviewed_tasks.json',
              'docs/environment/all_case_long_review_20261130/recorded/review/manifest.json'):
        pin(ROOT/p)
    for t in catalog['tasks']:pin(ROOT/t['image_path'],t['image_sha256'])
    for d in ('masks','overlays','contact_sheets'):(OUT/d).mkdir(exist_ok=False)
    (OUT/'returned_review.json').write_bytes(raw)
    (OUT/'catalog.json').write_bytes(catalog_raw)
    require((OUT/'returned_review.json').read_bytes()==RAW.read_bytes(),'Raw return copied byte-exact')
    require((OUT/'catalog.json').read_bytes()==CATALOG.read_bytes(),'Catalog copied byte-exact')
    dump(OUT/'return_validation.json',report)
    authorization={
        'kind':'current_user_conversation_authorization',
        'recorded_utc':datetime.now(timezone.utc).isoformat(),
        'instruction_summary':'The user supplied CS689_marked_background_regions.json, stated all backgrounds were marked, directed reuse of the first marked frame across repeated-scene windows, and requested evaluation with updated numbers and continued study.',
        'source':'Current user instruction as relayed by the coordinating assistant; summary, not a fabricated verbatim quote.',
        'nonempty_draft_masks_authorized':True,
        'raw_ui_statuses_rewritten':False,
        'propagation':'Use the explicit first marked case for the same episode and camera at unchanged native pixel coordinates.',
        'first_means':'First marked editor case, not the chronologically earliest frame in the recording.',
        'post_output_exploratory':True,
        'human_identity_authenticated':False,
        'scientific_mask_eligibility_approved':False,
        'horizon_validated':False,
        'raw_return_sha256':EXPECTED_RAW,
    }
    dump(OUT/'authorization.json',authorization)
    tasks=[]
    for target in catalog['tasks']:
        tid=target['task_id'];cid=target['case_id'];view=target['view_index']
        inherited=cid in PROPAGATION
        source_case=PROPAGATION.get(cid,cid);source_id=f'{source_case}__view{view}'
        source=returned[source_id];target_return=returned[tid];native=rasters[source_id]
        require(source['view_index']==view,'Same camera propagation')
        require(sum(native)>0,'Nonempty authorized source')
        require(source['status'] in ('reviewed','draft'),'Explicitly authorized nonempty review/draft')
        require(not inherited or source_case.split('_start')[0]==cid.split('_start')[0],'Same episode propagation')
        require(not inherited or sum(rasters[tid])==0,'Propagation cannot overwrite another user drawing')
        require(inherited or source_id==tid,'Direct source identity')
        mask=np.frombuffer(native,dtype=np.uint8).reshape(192,320).copy()
        mask_path=OUT/'masks'/f'{tid}.npy';png_path=OUT/'masks'/f'{tid}.png'
        np.save(mask_path,mask,allow_pickle=False);Image.fromarray(mask*255).save(png_path)
        stored=np.load(mask_path,allow_pickle=False);png=np.asarray(Image.open(png_path))
        require(stored.shape==(192,320) and stored.dtype==np.uint8 and stored.tobytes()==native,'NPY exact source raster')
        require(png.shape==(192,320) and png.dtype==np.uint8 and np.array_equal(png,mask*255),'PNG exact source raster')
        original=Image.open(ROOT/target['image_path']).convert('RGB')
        require(rawsha(np.asarray(original).tobytes())==target['image_rgb_sha256'],'Target image native pixels')
        overlay_path=OUT/'overlays'/f'{tid}.png';overlay(original,mask).save(overlay_path)
        row={
            'task_id':tid,'case_id':cid,'view_index':view,'mask_origin':'inherited' if inherited else 'direct',
            'source_task_id':source_id,'source_case_id':source_case,'source_frame_index':source['source_frame_index'],
            'target_frame_index':target['source_frame_index'],'source_kind':target['source_kind'],
            'source_ui_status':source['status'],'target_ui_status':target_return['status'],
            'source_ui_metadata':{k:source[k] for k in ('status','selected_pixels','notes','reviewed_at','updated_at','reviewer_name','confirmation','old_mask_overlay_seen','revision_context','horizon_validated')},
            'target_ui_metadata':{k:target_return[k] for k in ('status','selected_pixels','notes','reviewed_at','updated_at','reviewer_name','confirmation','old_mask_overlay_seen','revision_context','horizon_validated')},
            'mask_path':rel(mask_path),'mask_sha256':sha(mask_path),'mask_png_path':rel(png_path),'mask_png_sha256':sha(png_path),
            'native_binary_raster_sha256':rawsha(native),'raw_raster_sha256':rawsha(native),
            'mask_dtype':'uint8','mask_shape_hw':[192,320],'mask_values':[0,1],
            'selected_pixels':int(mask.sum()),'coverage':float(mask.mean()),
            'source_selected_pixels':source['selected_pixels'],'target_original_selected_pixels':target_return['selected_pixels'],
            'target_original_raster_sha256':rawsha(rasters[tid]),
            'target_image_path':target['image_path'],'target_image_sha256':target['image_sha256'],
            'target_image_rgb_sha256':target['image_rgb_sha256'],
            'source_image_path':trusted[source_id]['image_path'],'source_image_sha256':source['image_sha256'],
            'preferred_for_case':preferred[cid]==view,
            'authorization_note':'Current user explicitly authorizes this submitted raster and same-camera propagation where applicable; UI draft/reviewed metadata is preserved.',
            'authorization_path':rel(OUT/'authorization.json'),
            'same_coordinate_copy':inherited,'erosion_pixels':0,'registration_performed':False,'subset_selection_performed':False,
            'horizon_validated':False,'scientific_mask_eligibility_approved':False,
            'usage':'user_authorized_post_output_exploratory_revised_mask_evaluation',
            'overlay_path':rel(overlay_path),'overlay_sha256':sha(overlay_path),
        }
        require(row['selected_pixels']==source['selected_pixels'],'Source pixel count retained')
        tasks.append(row)
    require(collections.Counter(t['mask_origin'] for t in tasks)=={'direct':18,'inherited':12},'Exact direct/propagated counts')
    by_id={t['task_id']:t for t in tasks}
    for t in tasks:
        require(t['native_binary_raster_sha256']==by_id[t['source_task_id']]['native_binary_raster_sha256'],'Direct/copied raster hashes exact')
        require((ROOT/t['mask_path']).read_bytes()==(ROOT/by_id[t['source_task_id']]['mask_path']).read_bytes(),'Direct/copied NPY bytes exact')
        require((ROOT/t['mask_png_path']).read_bytes()==(ROOT/by_id[t['source_task_id']]['mask_png_path']).read_bytes(),'Direct/copied PNG bytes exact')
    contacts=sheets(tasks,catalog['cases'])
    warnings=[]
    for t in tasks:
        if t['coverage']<.01 or t['coverage']>.8:
            warnings.append({'task_id':t['task_id'],'coverage':t['coverage'],'meaning':'Outside historical 1%-80% configured range; explicit user raster retained unchanged, no scientific validity inferred.'})
    for p,digest in protected.items():require(sha(ROOT/p)==digest,'Protected input remains unchanged: '+p)
    manifest={
        'kind':'user_authorized_native_background_masks','schema_version':1,'status':'completed',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'raw_return_path':rel(OUT/'returned_review.json'),'raw_return_original_path':rel(RAW),'raw_return_sha256':EXPECTED_RAW,
        'catalog_path':rel(OUT/'catalog.json'),'catalog_sha256':EXPECTED_CATALOG,'pack_id':catalog['pack_id'],
        'return_validation_path':rel(OUT/'return_validation.json'),'return_validation_sha256':sha(OUT/'return_validation.json'),
        'authorization_path':rel(OUT/'authorization.json'),'authorization_sha256':sha(OUT/'authorization.json'),'authorization':authorization,
        'original_reviewer_declaration':data['reviewer'],'original_exported_at':data['exported_at'],
        'raw_ui_status_counts':report['status_counts'],
        'counts':{'cases':15,'tasks':30,'direct_masks':18,'inherited_masks':12,'direct_nonempty_drafts':sum(t['mask_origin']=='direct' and t['source_ui_status']=='draft' for t in tasks)},
        'preferred_views':data['preferred_views'],'propagation_map':PROPAGATION,
        'propagation_interpretation':'First marked editor window per episode, same camera, exact native image coordinates. This is requested reuse, not independently established temporal invariance.',
        'mask_semantics':{'shape_hw':[192,320],'dtype':'uint8','values':[0,1],'selected_value':1,'png_selected_value':255,'order':'row-major-yx'},
        'post_output_exploratory':True,'horizon_validated':False,'old_cohorts_rewritten':False,'old_masks_overwritten':False,
        'contact_sheets':contacts,'coverage_warnings':warnings,'tasks':tasks,
        'protected_input_sha256':protected,'import_script_path':rel(Path(__file__)),'import_script_sha256':sha(Path(__file__)),
    }
    dump(OUT/'manifest.json',manifest)
    validation={'status':'passed','checks':checks,'manifest_sha256':sha(OUT/'manifest.json'),
                'counts':manifest['counts'],'raw_ui_status_counts':report['status_counts'],
                'all_rasters_equal_authorized_source':True,'all12_inherited_masks_exact_source_npy_and_png':True,
                'no_morphology_registration_or_subsetting':True,'original_ui_metadata_preserved':True,
                'raw_return_copy_byte_exact':True,'protected_inputs_unchanged':True,
                'coverage_warnings':warnings,'import_script_sha256':sha(Path(__file__))}
    dump(OUT/'import_validation.json',validation)
    print(json.dumps({'status':'passed','checks':checks,'manifest':rel(OUT/'manifest.json'),
                      'manifest_sha256':sha(OUT/'manifest.json'),'counts':manifest['counts'],
                      'status_counts':report['status_counts'],'coverage_warnings':warnings}),flush=True)


if __name__=='__main__':
    main()
