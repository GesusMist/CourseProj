#!/usr/bin/env python3
"""Check actual browser-generated SYNTHETIC exports with the Python importer."""
from pathlib import Path
import copy,datetime,hashlib,json,subprocess,sys,tempfile
import numpy as np
from PIL import Image
import validate_return as v
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    browser_path=HERE/'browser_checks/browser_test_v2.json';browser=json.loads(browser_path.read_text())
    html=ROOT/'artifacts/CS689Zhengzhong_background_region_editor_20261130.html'
    catalog_path=HERE/'catalog.json';catalog,raw=v.read_json(catalog_path);digest=sha(catalog_path)
    pins={str(p):sha(p) for p in (browser_path,html,catalog_path,HERE/'validate_return.py',HERE/'editor_template.html',HERE/'test_browser_editor.py')}
    checks=[]
    def check(ok,label):
        assert ok,label
        checks.append(label)
    check(browser['status']=='passed' and browser['checks_passed']==34 and browser['synthetic_only'] is True and not browser['human_annotations_created'],'actual browser fixture is completed and explicitly synthetic')
    check(sha(html)==browser['html_sha256'],'current HTML equals actual-browser tested bytes')
    exports={};summaries=[]
    for entry in browser['downloads']:
        p=Path(entry['path']);check(sha(p)==entry['sha256'],'download SHA '+entry['label'])
        data,return_raw=v.read_json(p);report,rasters=v.validate_return(data,catalog,digest)
        check(report['status']=='valid_proposal_return' and len(rasters)==30,'Python accepts all30 task identities and exact RLEs '+entry['label'])
        exports[entry['label']]={'path':p,'data':data,'raw':return_raw,'report':report,'rasters':rasters}
        summaries.append({'label':entry['label'],'return_sha256':sha(p),'status_counts':report['status_counts'],
            'nonempty_native_rasters':[{'task_id':key,'selected_pixels':sum(value),'sha256':v.sha_bytes(value)} for key,value in rasters.items() if any(value)]})
    key='official_899_start8__view1';rectangle=np.zeros((192,320),dtype=np.uint8);rectangle[20:45,30:70]=1
    for name in ('rectangle_zoom1','rectangle_zoom2','rectangle_zoom4','undo'):
        check(exports[name]['rasters'][key]==rectangle.tobytes(),'independent native pixel-center rectangle '+name)
    union=rectangle.copy();union[70:90,100:130]=1
    for name in ('two_regions','redo'):
        check(exports[name]['rasters'][key]==union.tobytes(),'independent native region union '+name)
    erased=union.copy();erased[25:35,40:50]=0
    check(exports['erased']['rasters'][key]==erased.tobytes(),'independent native erasure rectangle')
    yy,xx=np.indices((192,320));triangle=((xx+.5>=10.25)&(yy+.5>=10.25)&(xx+yy+1<50.5)).astype(np.uint8)
    polykey='official_1799_start23__view0'
    check(exports['finished_polygon']['rasters'][polykey]==triangle.tobytes(),'independent triangle pixel-center raster')
    def normalized(data):
        value=copy.deepcopy(data);value.pop('exported_at');return value
    drawn=exports['DRAWN_SYNTHETIC_RETURN'];roundtrip=exports['ROUNDTRIP_SYNTHETIC_RETURN']
    check(normalized(drawn['data'])==normalized(roundtrip['data']),'fresh-browser import/reexport preserves every field except export timestamp')
    for task_id,raster in drawn['rasters'].items():check(raster==roundtrip['rasters'][task_id],'Python native raster roundtrip '+task_id)
    check(exports['blank']['report']['status_counts']['unreviewed']==30,'blank browser download creates no completed annotations')
    for label in ('blank','DRAWN_SYNTHETIC_RETURN','ROUNDTRIP_SYNTHETIC_RETURN'):
        outcome=subprocess.run([sys.executable,'-B',str(HERE/'validate_return.py'),str(exports[label]['path']),'--catalog',str(catalog_path)],capture_output=True,text=True)
        check(outcome.returncode==0 and json.loads(outcome.stdout)['status']=='valid_proposal_return','actual Python CLI '+label)
    with tempfile.TemporaryDirectory(prefix='cs689_SYNTHETIC_browser_import_') as temporary:
        stage=Path(temporary)/'reviewed';entry=exports['marked_reviewed']
        outcome=subprocess.run([sys.executable,'-B',str(HERE/'validate_return.py'),str(entry['path']),'--catalog',str(catalog_path),'--stage',str(stage)],capture_output=True,text=True)
        check(outcome.returncode==0,'actual CLI stages browser-marked synthetic reviewed export')
        check(len(list((stage/'reviewed_masks').glob('*.npy')))==1,'only explicit reviewed browser mask is staged')
        mask=np.load(stage/'reviewed_masks'/f'{polykey}.npy',allow_pickle=False)
        check(mask.dtype==np.uint8 and np.array_equal(mask,triangle),'staged NPY exactly matches independent browser gesture geometry')
        png=np.asarray(Image.open(stage/'reviewed_masks'/f'{polykey}.png'))
        check(np.array_equal(png,triangle*255),'staged PNG exactly matches native binary mask')
        check((stage/'returned_review.json').read_bytes()==entry['raw'],'staging retains original browser JSON bytes')
    fixture_folder=drawn['path'].parent
    for label in ('wrong_pack','short_rle','wrong_image','missing_task','duplicate_key','broken_json'):
        rejected=False
        try:
            data,_=v.read_json(fixture_folder/f'BAD_{label}.json');v.validate_return(data,catalog,digest)
        except (v.InvalidReturn,TypeError,ValueError,KeyError):rejected=True
        check(rejected,'Python also rejects browser malformed fixture '+label)
    for p,h in pins.items():check(sha(p)==h,'input unchanged through cross-language check '+Path(p).name)
    report={'status':'passed','checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'kind':'actual_browser_to_python_synthetic_interoperability','checks':len(checks),'check_names':checks,
        'browser_checks':34,'browser_exports_validated':len(exports),'native_task_rasters_validated':30*len(exports),
        'exact_roundtrip_task_rasters':30,'independent_geometry_checks':8,'malformed_returns_rejected':6,
        'synthetic_only':True,'real_human_annotations_created':False,'temporary_staged_fixtures_removed':True,
        'historical_masks_or_cohorts_changed':False,'new_model_calls':0,'production_source_changes':False,
        'catalog_sha256':digest,'html_sha256':sha(html),'validator_sha256':sha(HERE/'validate_return.py'),
        'fixture_script_sha256':sha(Path(__file__)),'input_hashes':pins,'exports':summaries,
        'static_review':{'resolved_issue':'Import replacement now asks when restored/current work exists, not only when dirty; the actual browser test verifies decline preserves restored work.',
            'findings':'No remaining data-loss, native-coordinate or source-misbinding blocker identified in reviewed flow. Pending shapes, stale image callbacks and edit-to-draft transitions are handled explicitly.'}}
    (HERE/'validator_browser_integration.json').write_text(json.dumps(report,indent=2)+'\n')
    summary=json.loads((HERE/'validator_test_result.json').read_text());summary['browser_export_integration']='validator_browser_integration.json';summary['browser_exports_validated']=len(exports);summary['browser_integration_checks']=len(checks)
    (HERE/'validator_test_result.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:value for k,value in report.items() if k not in ['check_names','input_hashes','exports','static_review']},indent=2))
if __name__=='__main__':main()
