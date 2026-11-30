"""Separate first-frame appearance discrepancy from within-video RGB change.

This is a descriptive CPU diagnostic on already saved outputs. The quantities
are distinct absolute differences, not an additive error decomposition.
"""
from __future__ import annotations
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HIST = ROOT/'results/analysis/user_background_20261130'
OUT = HIST/'temporal_diagnostic'
EXPECTED_SUMMARY = 'fa7274a244e3f991b9265d236b70ec8becda4f563ad23ac9510095db63436ab0'
EXPECTED_MASKS = 'fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
KEYS = ('R0','Dobs','Dself')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def measure(video, initial, mask):
    """One view and branch; native video layout[T,C,H,W], RGB normalized0..1."""
    mask=np.asarray(mask,dtype=bool)
    if video.ndim!=4 or initial.shape!=video.shape[1:] or not mask.any():
        raise ValueError('Video, own-case initial and nonempty mask required')
    x=video[:,:,mask].astype(np.float64);i=initial[:,mask].astype(np.float64)
    r0=float(np.mean(np.abs(x[0]-i),dtype=np.float64))
    dobs=np.mean(np.abs(x[1:]-i[None]),axis=(1,2),dtype=np.float64)
    dself=np.mean(np.abs(x[1:]-x[0][None]),axis=(1,2),dtype=np.float64)
    return {'R0':np.full(len(dobs),r0,dtype=np.float64),'Dobs':dobs,'Dself':dself}


def formula_fixture():
    # Hand-worked one selected RGB pixel: I=(0,0,0),V0=(.4,.2,0),
    # V1=(.2,.4,0),V2=(.4,0,.2). Each has Dobs=.2 while Dself=.4/3.
    initial=np.zeros((3,1,2),dtype=np.float64)
    video=np.zeros((3,3,1,2),dtype=np.float64)
    video[:,:,0,0]=np.array([[.4,.2,0],[.2,.4,0],[.4,0,.2]])
    video[:,:,0,1]=99. # unselected values must have no contribution
    mask=np.array([[1,0]],dtype=np.uint8)
    measured=measure(video,initial,mask)
    expected={'R0':np.array([.2,.2]),'Dobs':np.array([.2,.2]),'Dself':np.array([.4/3,.4/3])}
    for key in KEYS:np.testing.assert_allclose(measured[key],expected[key],rtol=0,atol=1e-15)
    static=measure(np.repeat(video[:1],3,axis=0),initial,mask)
    np.testing.assert_allclose(static['Dobs'],static['R0'],rtol=0,atol=0)
    assert np.count_nonzero(static['Dself'])==0
    assert not np.allclose(measured['Dobs'],measured['R0']+measured['Dself'])
    # Swapping future ordering leaves aggregate values but exchanges frame rows.
    rev=measure(video[[0,2,1]],initial,mask)
    for key in KEYS:np.testing.assert_allclose(measured[key].mean(),rev[key].mean(),rtol=0,atol=0)
    return {'status':'passed','hand_derived_expected':{k:v.tolist() for k,v in expected.items()},
            'calculated':{k:v.tolist() for k,v in measured.items()},
            'static_generated_frame0':{k:v.tolist() for k,v in static.items()},
            'non_additivity_demonstrated':True,'unselected_pixel_value':99.,
            'checks':['R0handcalculation','DobsfutureRGBdenominator','Dselfownfirstframe','selectedmaskonly',
                      'staticgeneratedframe0baseline','notadditivedecomposition','futureorderingmeaninvariance']}


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT/'summary.json').exists():raise FileExistsError('Preserve existing diagnostic')
    checks=0;pins={}
    def check(ok,msg):
        nonlocal checks
        checks+=1
        if not ok:raise ValueError(msg)
    def pin(path,expected=None):
        rel=str(path.relative_to(ROOT));actual=pins.get(rel)
        if actual is None:actual=sha(path);pins[rel]=actual
        if expected is not None:check(actual==expected,'SHA '+rel)
        return actual
    fixture=formula_fixture()
    pin(HIST/'summary.json',EXPECTED_SUMMARY)
    historical=json.loads((HIST/'summary.json').read_text())
    checksum=json.loads((HIST/'output_hashes.json').read_text());pin(HIST/'output_hashes.json')
    pin(HIST/'records.json',checksum['records.json']);pin(HIST/'pair_metrics.csv',checksum['pair_metrics.csv'])
    records=json.loads((HIST/'records.json').read_text())
    chosen=[r for r in records if r['campaign']=='strict_matrix' or r['record_type']=='long_rollout']
    check(len(chosen)==27,'Exactly24strict pairs and3long rollouts')
    masks_path=ROOT/'annotations/user_background_20261130/manifest.json';pin(masks_path,EXPECTED_MASKS)
    manifest=json.loads(masks_path.read_text());masks={}
    for task in manifest['tasks']:
        path=ROOT/task['mask_path'];pin(path,task['mask_sha256']);m=np.load(path,allow_pickle=False)
        check(int(m.sum())==task['selected_pixels'] and m.shape==(192,320) and np.isin(m,[0,1]).all(),'Exact user raster')
        masks[(task['case_id'],task['view_index'])]=m.astype(bool)
    old_rows={(r['record_id'],r['view_scope']):r for r in csv.DictReader((HIST/'pair_metrics.csv').open()) if r['mask_version']=='user'}
    summaries=[];frames=[];bridge_errors=[]
    for r in chosen:
        path=ROOT/r['arrays_path'];pin(path,r['arrays_sha256'])
        with np.load(path,allow_pickle=False) as z:
            initial=z['initial'];videos={'a':z['generated_a'],'b':z['generated_b']}
        pin(ROOT/r['initial_cache_path'],r['initial_cache_sha256'])
        with np.load(ROOT/r['initial_cache_path'],allow_pickle=False) as z:check(np.array_equal(initial,z['initial']),'Own-case initial pixels')
        per={}
        for branch,video in videos.items():
            for view in (0,1):
                per[(branch,'external_'+str(view))]=measure(video[view],initial[view],masks[(r['case_id'],view)])
            per[(branch,'both_external_equal')]={k:.5*(per[(branch,'external_0')][k]+per[(branch,'external_1')][k]) for k in KEYS}
        for scope in ('external_0','external_1','both_external_equal'):
            per[('branch_mean',scope)]={k:.5*(per[('a',scope)][k]+per[('b',scope)][k]) for k in KEYS}
        for (branch,scope),values in per.items():
            base={k:r[k] for k in ('record_id','case_id','seed','method_label','campaign','record_type')}
            base.update(branch=branch,view_scope=scope,future_frames=len(values['Dobs']))
            means={k:float(values[k].mean()) for k in KEYS}
            check(np.all(values['Dobs']<=values['R0']+values['Dself']+2e-15),'Triangle upper bound')
            check(np.all(np.abs(values['R0']-values['Dself'])<=values['Dobs']+2e-15),'Triangle lower bound')
            prior=old_rows[(r['record_id'],scope)]
            metric={'a':'drift_a','b':'drift_b','branch_mean':'drift_mean'}[branch]
            error=abs(means['Dobs']-float(prior[metric]));bridge_errors.append(error)
            check(error<=2e-12,'Dobs reproduces frozen rescoring')
            summaries.append(dict(base,**means,static_generated_frame0_Dobs=means['R0'],static_generated_frame0_Dself=0.,
                                  baseline_interpretation='Repeated generated frame0 is non-action-responsive; no video created'))
            for t in range(len(values['Dobs'])):
                frames.append(dict(base,slot=t+1,source_frame_index=r['frame_indices'][t+1],
                    **{k:float(values[k][t]) for k in KEYS},static_generated_frame0_Dobs=float(values['R0'][t]),static_generated_frame0_Dself=0.))
    grouped=collections.defaultdict(list)
    for r in summaries:grouped[(r['campaign'],r['method_label'],r['branch'],r['view_scope'])].append(r)
    aggregates=[]
    for (campaign,method,branch,scope),rr in grouped.items():
        cases=collections.defaultdict(list)
        for row in rr:cases[row['case_id']].append(row)
        means={k:float(np.mean([np.mean([x[k] for x in rows]) for rows in cases.values()])) for k in KEYS}
        aggregates.append(dict(campaign=campaign,method_label=method,branch=branch,view_scope=scope,cases=len(cases),case_seed_units=len(rr),
            aggregation='equal cases after equal seeds, with equal external-camera means',**means,
            static_generated_frame0_Dobs=means['R0'],static_generated_frame0_Dself=0.))
    for rel,digest in pins.items():check(sha(ROOT/rel)==digest,'End content hash '+rel)
    summary={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checks':checks,
        'script_sha256':sha(__file__),'source_rescoring_summary_sha256':EXPECTED_SUMMARY,'mask_manifest_sha256':EXPECTED_MASKS,
        'native_records':len(chosen),'strict_pairs':24,'long_pairs':3,'metric_rows':len(summaries),'frame_rows':len(frames),
        'Dobs_bridge_max_abs_difference':max(bridge_errors),'input_hashes':pins,'input_files_unchanged':True,
        'aggregates':aggregates,'definitions':{
            'R0':'Mean selected-pixel/channel absolute difference between generated frame0 and real initial image.',
            'Dobs':'Mean future selected-pixel/channel absolute difference from real initial image.',
            'Dself':'Mean future selected-pixel/channel absolute difference from the video own generated frame0.',
            'static_generated_frame0_baseline':'Repeat generated frame0 conceptually: Dobs=R0, Dself=0. Non-action-responsive, no new rendered footage.'},
        'limitations':['R0,Dobs,Dself are separate absolute-difference statistics, not additive error components.',
            'Do not subtractR0 to obtain a corrected score or action-accuracy estimate.',
            'Low within-video change can reflect a static prediction and is not proof of better dynamics.',
            'All predictions were generated with historical masks; user masks only change this retrospective measurement.',
            'Strict sample remains3developmentwindows×2seeds; long sample1window×1seed.'],
        'formula_fixture':fixture,'gpu_jobs':0,'model_calls':0,'new_videos':0}
    write_csv(OUT/'per_record.csv',summaries);write_csv(OUT/'per_frame.csv',frames);write_csv(OUT/'aggregates.csv',aggregates)
    for name,value in [('formula_fixture.json',fixture),('summary.json',summary)]:
        with (OUT/name).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
    with (OUT/'output_hashes.json').open('x') as f:json.dump({p.name:sha(p) for p in OUT.iterdir() if p.is_file()},f,indent=2);f.write('\n')
    print(json.dumps({k:summary[k] for k in ('status','checks','native_records','metric_rows','frame_rows','Dobs_bridge_max_abs_difference')},indent=2))
    for row in aggregates:
        if row['branch']=='branch_mean' and row['view_scope']=='both_external_equal':print(json.dumps(row))
    print('summary_sha256',sha(OUT/'summary.json'))


if __name__=='__main__':main()
