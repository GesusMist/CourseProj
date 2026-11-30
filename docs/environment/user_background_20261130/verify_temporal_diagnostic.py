#!/usr/bin/env python3
"""Independent CPU recomputation of R0, Dobs and Dself from frozen native arrays."""
from __future__ import annotations
import collections
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
HIST=ROOT/'results/analysis/user_background_20261130'
TARGET=HIST/'temporal_diagnostic'
EXPECTED_SUMMARY='8e1fff9dcb8438713342aa4ec2af53e7c789f03950c49df8df1c0b69e3f3978d'
RAW_SHA='60e5defa734e95b197aa7b887e89c6d426e361787d8bb9d7cd349378e12802cd'
MASK_SHA='fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
CASES=['official_899_start8','official_1799_start23','official_18599_start14']
BASELINE='strict_pilot_e345fbd3e50a20b3d9c4'
QUARTER='strict_pilot_d50b0002ee26201b1656'
LONG='long_rollout_20261130_4bafd92baebb9851a5e6'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def csvrows(path):
    with Path(path).open(newline='') as stream:return list(csv.DictReader(stream))


def main():
    checks=0;problems=[];pins={};max_error=0.
    def check(ok,label):
        nonlocal checks
        checks+=1
        if not bool(ok):problems.append(label)
    def near(left,right,label):
        nonlocal max_error
        error=abs(float(left)-float(right));max_error=max(max_error,error)
        check(np.isfinite(left) and np.isfinite(right) and error<=1e-12,label)
    def pin(path,expected=None):
        digest=sha(path);pins[str(Path(path).relative_to(ROOT))]=digest
        if expected is not None:check(digest==expected,'hash: '+str(path))
        return digest
    summary=read(TARGET/'summary.json');pin(TARGET/'summary.json',EXPECTED_SUMMARY)
    check(summary['status']=='passed','producer completed')
    check(summary['native_records']==27 and summary['strict_pairs']==24 and summary['long_pairs']==3,'27 prespecified records')
    check(summary['gpu_jobs']==summary['model_calls']==summary['new_videos']==0,'no new model/video work')
    raw_path=ROOT/'artifacts/CS689_marked_background_regions.json';pin(raw_path,RAW_SHA);raw=read(raw_path)
    manifest_path=ROOT/'annotations/user_background_20261130/manifest.json';pin(manifest_path,MASK_SHA);manifest=read(manifest_path)
    supplied={t['task_id']:t for t in raw['tasks']};mask_rows={t['task_id']:t for t in manifest['tasks']};masks={}
    for case in CASES:
        for view in (0,1):
            tid=f'{case}__view{view}';task=supplied[tid];runs=task['mask_rle'];count=np.asarray(runs['counts'],np.int64)
            check(runs['order']=='row-major-yx' and int(count.sum())==61440 and np.all(count>0),'valid independently decoded RLE '+tid)
            values=(np.arange(len(count))+runs['start_value'])%2
            native=np.repeat(values,count).astype(np.uint8).reshape(192,320)
            row=mask_rows[tid];path=ROOT/row['mask_path'];pin(path,row['mask_sha256']);stored=np.load(path,allow_pickle=False)
            check(np.array_equal(stored,native) and stored.dtype==np.uint8,'exact directly authorized mask '+tid)
            check(int(native.sum())==task['selected_pixels']==row['selected_pixels'],'exact support '+tid)
            masks[(case,view)]=native.astype(bool)
    old_index=read(TARGET/'output_hashes.json')
    pin(TARGET/'output_hashes.json','c236f3dcc9bb5ca6a0b9d4415324849f325a4b5bed1e5012b44475f8f8e60240')
    check(old_index.get('output_hashes.json')==hashlib.sha256(b'').hexdigest(),'known preserved original self-checksum indexing error')
    output_hashes=read(TARGET/'output_hashes_v2.json')
    pin(TARGET/'output_hashes_v2.json','d315efc1110263838ee99133701b0e6fa3202b89945fe75598c46656cc44475b')
    check(set(output_hashes)=={'aggregates.csv','per_frame.csv','per_record.csv','summary.json','formula_fixture.json'},'corrected checksum index covers finalized datafiles only')
    pin(HERE/'temporal_hash_manifest_correction.json')
    for filename,digest in output_hashes.items():pin(TARGET/filename,digest)
    historical_hashes=read(HIST/'output_hashes.json');pin(HIST/'output_hashes.json')
    pin(HIST/'records.json',historical_hashes['records.json'])
    records=read(HIST/'records.json');selected=[r for r in records if r['campaign']=='strict_matrix' or r['record_type']=='long_rollout']
    expected={f'{BASELINE}/{c}_seed{s}_{m}' for c in CASES for s in (0,1) for m in ('M0','B_anchor','M2')}
    expected|={f'{QUARTER}/{c}_seed{s}_M2' for c in CASES for s in (0,1)}
    expected|={f'{LONG}/{m}/rollout' for m in ('M0','B_anchor','M2')}
    check({r['record_id'] for r in selected}==expected and len(selected)==27,'exact independent native record population')
    actual_records=csvrows(TARGET/'per_record.csv');actual_frames=csvrows(TARGET/'per_frame.csv')
    actual_aggregates=csvrows(TARGET/'aggregates.csv')
    ri={(r['record_id'],r['branch'],r['view_scope']):r for r in actual_records}
    fi={(r['record_id'],r['branch'],r['view_scope'],int(r['slot'])):r for r in actual_frames}
    check(len(ri)==len(actual_records)==243,'all243 unique record summaries')
    check(len(fi)==len(actual_frames)==1512,'all1512 unique future-frame rows')
    recomputed=[];frame_count=0;nonadditive=[]
    for record in selected:
        rid=record['record_id'];case=record['case_id'];long=record['record_type']=='long_rollout';n=25 if long else 5
        path=ROOT/record['arrays_path'];pin(path,record['arrays_sha256'])
        with np.load(path,allow_pickle=False) as archive:
            initial=archive['initial'].copy();videos={b:archive['generated_'+b].copy() for b in ('a','b')}
        cache=ROOT/record['initial_cache_path'];pin(cache,record['initial_cache_sha256'])
        with np.load(cache,allow_pickle=False) as archive:
            check(np.array_equal(initial,archive['initial']) and initial.dtype==archive['initial'].dtype,'own-case native initial '+rid)
        check(record['future_frame_count']==n-1 and record['future_slots']==list(range(1,n)),'unambiguous future slots '+rid)
        start=int(case.rsplit('start',1)[1]);check(record['frame_indices']==list(range(start,start+n)),'source frame timeline '+rid)
        values={}
        for branch,video in videos.items():
            check(video.shape==(3,n,3,192,320) and video.dtype==np.float32 and np.isfinite(video).all(),'native clamped video '+rid+branch)
            check(video.min()>=0 and video.max()<=1,'clamped range '+rid+branch)
            for view in (0,1):
                chosen=masks[(case,view)].reshape(-1)
                # Independent flattened RGB sums divided by explicit3*selected_pixels.
                x=video[view].astype(np.float64).reshape(n,3,-1)[:,:,chosen]
                target=initial[view].astype(np.float64).reshape(3,-1)[:,chosen]
                denominator=3*int(chosen.sum())
                r0=float(np.abs(x[0]-target).sum(dtype=np.float64)/denominator)
                dobs=np.array([np.abs(frame-target).sum(dtype=np.float64)/denominator for frame in x[1:]])
                dself=np.array([np.abs(frame-x[0]).sum(dtype=np.float64)/denominator for frame in x[1:]])
                # Evaluate actual conceptual static V0 values, not only reported equations.
                static=np.broadcast_to(x[0],x[1:].shape)
                static_obs=np.array([np.abs(frame-target).sum(dtype=np.float64)/denominator for frame in static])
                static_self=np.array([np.abs(frame-x[0]).sum(dtype=np.float64)/denominator for frame in static])
                check(np.all(static_obs==r0) and np.all(static_self==0),'static generatedV0 baseline exact '+rid+branch+str(view))
                values[(branch,'external_'+str(view))]={'R0':np.repeat(r0,n-1),'Dobs':dobs,'Dself':dself}
            values[(branch,'both_external_equal')]={k:(values[(branch,'external_0')][k]+values[(branch,'external_1')][k])/2 for k in ('R0','Dobs','Dself')}
        for scope in ('external_0','external_1','both_external_equal'):
            values[('branch_mean',scope)]={k:(values[('a',scope)][k]+values[('b',scope)][k])/2 for k in ('R0','Dobs','Dself')}
        for (branch,scope),numbers in values.items():
            row=ri[(rid,branch,scope)]
            check((row['case_id'],int(row['seed']),row['method_label'],row['campaign'],row['record_type'])==(case,record['seed'],record['method_label'],record['campaign'],record['record_type']),'metric identity '+rid+branch+scope)
            check(int(row['future_frames'])==n-1,'future denominator '+rid+branch+scope)
            means={k:float(v.sum(dtype=np.float64)/(n-1)) for k,v in numbers.items()}
            for key,value in means.items():near(float(row[key]),value,'record metric '+rid+branch+scope+key)
            near(float(row['static_generated_frame0_Dobs']),means['R0'],'record staticDobs '+rid+branch+scope)
            near(float(row['static_generated_frame0_Dself']),0.,'record staticDself '+rid+branch+scope)
            for slot in range(1,n):
                frame=fi[(rid,branch,scope,slot)];frame_count+=1
                check(int(frame['source_frame_index'])==start+slot,'frame mapping '+rid+branch+scope+str(slot))
                for key,number in numbers.items():near(float(frame[key]),number[slot-1],'frame metric '+rid+branch+scope+str(slot)+key)
                near(float(frame['static_generated_frame0_Dobs']),numbers['R0'][slot-1],'frame staticDobs '+rid+str(slot))
                near(float(frame['static_generated_frame0_Dself']),0.,'frame staticDself '+rid+str(slot))
            check(np.all(numbers['Dobs']<=numbers['R0']+numbers['Dself']+1e-12),'triangle upper '+rid+branch+scope)
            check(np.all(np.abs(numbers['R0']-numbers['Dself'])<=numbers['Dobs']+1e-12),'triangle lower '+rid+branch+scope)
            nonadditive.append(abs(means['Dobs']-means['R0']-means['Dself']))
            recomputed.append({'record_id':rid,'case_id':case,'seed':record['seed'],'campaign':record['campaign'],
                               'method_label':record['method_label'],'branch':branch,'view_scope':scope,**means})
    grouped=collections.defaultdict(list)
    for row in recomputed:grouped[tuple(row[k] for k in ('campaign','method_label','branch','view_scope'))].append(row)
    agg_idx={tuple(r[k] for k in ('campaign','method_label','branch','view_scope')):r for r in actual_aggregates}
    summary_idx={tuple(r[k] for k in ('campaign','method_label','branch','view_scope')):r for r in summary['aggregates']}
    check(set(grouped)==set(agg_idx)==set(summary_idx) and len(agg_idx)==len(actual_aggregates),'all aggregate groups')
    concise=[]
    for key,rows in grouped.items():
        bycase=collections.defaultdict(list)
        for r in rows:bycase[r['case_id']].append(r)
        results={metric:sum(sum(r[metric] for r in rs)/len(rs) for rs in bycase.values())/len(bycase) for metric in ('R0','Dobs','Dself')}
        for stored in (agg_idx[key],summary_idx[key]):
            check(int(stored['cases'])==len(bycase) and int(stored['case_seed_units'])==len(rows),'aggregate independent-unit counts '+str(key))
            for metric,number in results.items():near(float(stored[metric]),number,'aggregate '+str(key)+metric)
            near(float(stored['static_generated_frame0_Dobs']),results['R0'],'aggregate staticDobs '+str(key))
            near(float(stored['static_generated_frame0_Dself']),0.,'aggregate staticDself '+str(key))
        if key[2:] == ('branch_mean','both_external_equal'):
            concise.append({'campaign':key[0],'method':key[1],'cases':len(bycase),'case_seed_units':len(rows),**results})
    check(frame_count==1512 and len(recomputed)==243,'all requested native computations complete')
    check(max(nonadditive)>1e-3,'observed nonadditivity, no decomposition equality')
    check(any('not additive' in text for text in summary['limitations']),'explicit nonadditivity limitation')
    check(any('Do not subtract' in text for text in summary['limitations']),'no correctedscore subtraction claim')
    # Independent arithmetic counterexample: scalar I=0,V0=1,Vfuture=.5.
    # Absolute distancesR0=1,Dobs=.5,Dself=.5 violateDobs=R0+Dself.
    fixture={'I':0.,'V0':1.,'Vfuture':.5,'R0':1.,'Dobs':.5,'Dself':.5,
             'static_generated_frame0_Dobs':1.,'static_generated_frame0_Dself':0.}
    check(fixture['Dobs']!=fixture['R0']+fixture['Dself'],'independent counterexample excludes additive interpretation')
    for path,digest in pins.items():check(sha(ROOT/path)==digest,'unchanged audited input '+path)
    report={'status':'passed' if not problems else 'failed','created_utc':datetime.now(timezone.utc).isoformat(),
            'checks':checks,'problems':problems,'checksum_index_correction':{'original_error':'Original checksum index included its own newly opened empty-file SHA; all five datafile entries were correct.', 'original_file_preserved':True,'original_audit_failure_preserved':'independent_temporal_verification_initial_selfhash_issue.json','authoritative_index':'results/analysis/user_background_20261130/temporal_diagnostic/output_hashes_v2.json','authoritative_index_sha256':'d315efc1110263838ee99133701b0e6fa3202b89945fe75598c46656cc44475b','numerical_files_changed':False},
            'source_summary_sha256':EXPECTED_SUMMARY,'mask_manifest_sha256':MASK_SHA,
            'native_records':27,'strict_pairs':24,'long_pairs':3,'metric_rows_checked':243,'frame_rows_checked':1512,
            'aggregate_groups_checked':len(grouped),'maximum_absolute_arithmetic_error':max_error,
            'all_static_generatedV0_controls_recomputed':True,'non_additive_components_claimed':False,
            'maximum_observed_absolute_nonadditivity_residual':max(nonadditive),'independent_counterexample':fixture,
            'equal_camera_branch_mean_results':concise,'interpretation':'R0 measures generated starting-frame discrepancy. Dself measures subsequent within-video change. Dobs remains drift from the observed input. These separate L1 statistics satisfy triangle inequalities, not an additive decomposition; a static video can minimize Dself without following actions.',
            'scope':'Independent exact raw-RLE/native-NPZ CPU recomputation only, no producer evaluator imports, no model calls, no masks or old outputs changed. Seed means first, then equal case means; equal branch/camera means kept explicit.',
            'input_sha256':pins,'script_sha256':sha(__file__)}
    destination=HERE/'independent_temporal_verification.json'
    if destination.exists():raise RuntimeError('Preserve prior independent temporal audit')
    destination.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='input_sha256'},indent=2),flush=True)
    if problems:raise SystemExit(1)


if __name__=='__main__':main()
