#!/usr/bin/env python3
"""Actual-catalog CLI/raster interoperability tests using synthetic returns only."""
from pathlib import Path
import copy,datetime,hashlib,json,subprocess,sys,tempfile
import numpy as np
from PIL import Image
import validate_return as v
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    catalog_path=HERE/'catalog.json';catalog,raw=v.read_json(catalog_path)
    digest=sha(catalog_path)
    assert digest=='6f80e13c10f062862da83ea7b3157f1be20278dc677f9272ebcd37edf138b6f1'
    checked=[]
    def check(ok,name):
        assert ok,name
        checked.append(name)
    v.validate_catalog(catalog)
    check(len(catalog['tasks'])==30,'all30 real external views accepted')
    protected={ROOT/p:h for p,h in catalog['source_cohort_hashes'].items()}
    for task in catalog['tasks']:
        image=ROOT/task['image_path'];protected[image]=task['image_sha256']
        rgb=np.asarray(Image.open(image).convert('RGB'))
        check(rgb.shape==(192,320,3) and rgb.dtype==np.uint8 and hashlib.sha256(rgb.tobytes()).hexdigest()==task['image_rgb_sha256'],'native RGB identity '+task['task_id'])
        if task['previous_mask']:
            protected[ROOT/task['previous_mask']['path']]=task['previous_mask']['sha256']
    for p,h in protected.items():check(sha(p)==h,'protected input hash before '+str(p.relative_to(ROOT)))
    date=datetime.datetime.now(datetime.timezone.utc).isoformat()
    data={'kind':'cs689_background_region_review','schema_version':1,'pack_id':catalog['pack_id'],
        'catalog_sha256':digest,'annotation_purpose':'post_output_exploratory_mask_proposal',
        'exported_at':date,'reviewer':{'type':'human_declared','name_or_id':''},
        'preferred_views':[{'case_id':case['case_id'],'view_index':case['default_view_index']} for case in catalog['cases']],
        'tasks':[{**{k:copy.deepcopy(task[k]) for k in v.IDENTITY},'status':'unreviewed',
            'mask_rle':{'order':'row-major-yx','start_value':0,'counts':[61440]},'selected_pixels':0,
            'notes':'','reviewed_at':None,'updated_at':None,'reviewer_name':None,'confirmation':False,
            'old_mask_overlay_seen':False,'revision_context':'after_viewing_prior_model_outputs','horizon_validated':False}
            for task in catalog['tasks']]}
    with tempfile.TemporaryDirectory(prefix='cs689_SYNTHETIC_return_integration_') as temporary:
        folder=Path(temporary);blank=folder/'SYNTHETIC_blank.json';blank.write_text(json.dumps(data))
        def cli(path,stage=None):
            command=[sys.executable,'-B',str(HERE/'validate_return.py'),str(path),'--catalog',str(catalog_path)]
            if stage is not None:command+=['--stage',str(stage)]
            return subprocess.run(command,capture_output=True,text=True)
        outcome=cli(blank);check(outcome.returncode==0,'actual CLI accepts all-unreviewed real catalog export')
        report=json.loads(outcome.stdout)
        check(report['status_counts']['unreviewed']==30 and report['status_counts']['reviewed']==0,'blank export creates no human-completed decisions')
        mixed=copy.deepcopy(data);mixed['reviewer']['name_or_id']='SYNTHETIC_FIXTURE_NOT_HUMAN'
        mixed['tasks'][0].update(status='reviewed',mask_rle={'order':'row-major-yx','start_value':0,'counts':[321,1000,60119]},selected_pixels=1000,
            notes='SYNTHETIC FIXTURE ONLY; not a human annotation',reviewed_at=date,updated_at=date,reviewer_name='SYNTHETIC_FIXTURE_NOT_HUMAN',confirmation=True)
        mixed['tasks'][1].update(status='draft',mask_rle={'order':'row-major-yx','start_value':1,'counts':[1,61439]},selected_pixels=1,
            notes='SYNTHETIC DRAFT ONLY',updated_at=date)
        mixed['tasks'][2].update(status='unsuitable',notes='SYNTHETIC reason only; not an actual suitability judgment',reviewed_at=date,updated_at=date,reviewer_name='SYNTHETIC_FIXTURE_NOT_HUMAN',confirmation=True)
        path=folder/'SYNTHETIC_mixed.json';path.write_text(json.dumps(mixed))
        stage=folder/'synthetic_staging';outcome=cli(path,stage)
        check(outcome.returncode==0,'actual CLI accepts and stages mixed reviewed/draft/unsuitable return')
        report=json.loads(outcome.stdout)
        check(report['status_counts']=={'draft':1,'reviewed':1,'unreviewed':27,'unsuitable':1},'all statuses retained separately')
        npy=stage/'reviewed_masks'/(mixed['tasks'][0]['task_id']+'.npy')
        native=v.decode_rle(mixed['tasks'][0]['mask_rle'])
        check(np.load(npy,allow_pickle=False).tobytes()==native,'staged native NPY exactly equals returned raster')
        check(np.asarray(Image.open(npy.with_suffix('.png'))).tobytes()==bytes(x*255 for x in native),'staged PNG exactly encodes returned binary raster')
        check(len(list((stage/'reviewed_masks').glob('*.npy')))==1,'draft and unsuitable decisions do not become mask files')
        check((stage/'returned_review.json').read_bytes()==path.read_bytes() and (stage/'catalog.json').read_bytes()==raw,'return and trusted catalog copied byte-exactly')
        before={str(p):sha(p) for p in stage.rglob('*') if p.is_file()};outcome=cli(path,stage)
        check(outcome.returncode!=0,'actual CLI refuses existing staging path')
        check(before=={str(p):sha(p) for p in stage.rglob('*') if p.is_file()},'refusal preserves existing staged files')
        damaged=copy.deepcopy(mixed);damaged['tasks'][0]['image_sha256']='0'*64
        bad=folder/'SYNTHETIC_wrong_image.json';bad.write_text(json.dumps(damaged));reject=folder/'must_not_exist'
        outcome=cli(bad,reject);check(outcome.returncode!=0 and not reject.exists(),'wrong image binding rejected before any staging directory is created')
    for p,h in protected.items():check(sha(p)==h,'protected input hash after '+str(p.relative_to(ROOT)))
    result={'status':'passed','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'kind':'synthetic_cli_catalog_integration_not_human_annotations','checks':len(checked),'check_names':checked,
        'catalog_sha256':digest,'pack_id':catalog['pack_id'],'validator_sha256':sha(HERE/'validate_return.py'),
        'fixture_script_sha256':sha(Path(__file__)),'temporary_fixture_data_removed':True,
        'real_human_labels_created':False,'historical_masks_or_cohorts_changed':False,'new_model_calls':0,
        'protected_source_file_count':len(protected)}
    (HERE/'validator_catalog_integration.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:x for k,x in result.items() if k!='check_names'},indent=2))
if __name__=='__main__':main()
