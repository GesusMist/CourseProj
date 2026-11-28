#!/usr/bin/env python3
"""Independently recompute saved pilot metrics with NumPy and separable SSIM.

This script deliberately imports neither the evaluator nor its metric functions.
It requires a completed, independently validated campaign and verifies the hashes
of the run, pair metadata, and float arrays before recomputing future-slot values.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

METRICS=("background_drift_a", "background_drift_b", "background_drift_mean",
    "pair_background_difference", "outside_mask_change_a", "outside_mask_change_b",
    "outside_mask_change_mean", "outside_mask_temporal_a", "outside_mask_temporal_b",
    "outside_mask_pair_difference", "factual_replay_mse", "factual_replay_psnr_db",
    "factual_replay_ssim", "recorded_outside_mask_change")


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def independent_ssim(x,y):
    """RGB Gaussian SSIM using explicit 11-tap separable signal convolution."""
    from scipy.signal import sepfir2d
    x,y=np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    if x.shape!=y.shape or x.ndim!=4 or x.shape[1]!=3 or min(x.shape[-2:])<11:
        raise ValueError('SSIM requires matching T,3,H,W images of at least 11 pixels')
    coordinates=np.arange(-5,6,dtype=np.float64)
    kernel=np.exp(-coordinates**2/(2*1.5**2));kernel/=kernel.sum()
    values=[]
    for frame_x,frame_y in zip(x,y):
        for a,b in zip(frame_x,frame_y):
            ux,uy=sepfir2d(a,kernel,kernel),sepfir2d(b,kernel,kernel)
            vx=np.maximum(sepfir2d(a*a,kernel,kernel)-ux*ux,0)
            vy=np.maximum(sepfir2d(b*b,kernel,kernel)-uy*uy,0)
            cov=sepfir2d(a*b,kernel,kernel)-ux*uy
            s=((2*ux*uy+.0001)*(2*cov+.0009))/((ux*ux+uy*uy+.0001)*(vx+vy+.0009))
            values.append(float(np.mean(s[5:-5,5:-5])))
    return float(np.mean(values))


def recompute(arrays,view,factual_validated):
    a,b=(np.asarray(arrays[name],dtype=np.float64)[view] for name in ('generated_a','generated_b'))
    initial=np.asarray(arrays['initial'],dtype=np.float64)[view]
    raw_mask=np.asarray(arrays['mask'])
    if a.ndim!=4 or a.shape[:2]!=(5,3) or a.shape!=b.shape or initial.shape!=a.shape[1:]:
        raise ValueError('Unexpected measurement-array layout')
    if raw_mask.shape!=a.shape[-2:] or not np.isin(raw_mask,[0,1]).all():
        raise ValueError('Metric mask must be binary and image-sized')
    mask=raw_mask.astype(bool)
    if not mask.any() or mask.all():raise ValueError('Both mask regions must contain pixels')
    for values in (a,b,initial):
        if not np.isfinite(values).all() or values.min()<0 or values.max()>1:
            raise ValueError('Measurement pixels must be finite RGB in [0,1]')
    af,bf=a[1:5],b[1:5]
    def l1(left,right,region):
        # Explicit sum and count, independently from evaluator mean/index order.
        difference=np.abs(left-right)*region[None,None,:,:]
        return float(difference.sum(dtype=np.float64)/(difference.shape[0]*3*int(region.sum())))
    values={
        'background_drift_a':l1(af,initial,mask),
        'background_drift_b':l1(bf,initial,mask),
        'pair_background_difference':l1(af,bf,mask),
        'outside_mask_change_a':l1(af,initial,~mask),
        'outside_mask_change_b':l1(bf,initial,~mask),
        'outside_mask_temporal_a':l1(af[1:],af[:-1],~mask),
        'outside_mask_temporal_b':l1(bf[1:],bf[:-1],~mask),
        'outside_mask_pair_difference':l1(af,bf,~mask),
        'factual_replay_mse':None,'factual_replay_psnr_db':None,'factual_replay_ssim':None,
        'recorded_outside_mask_change':None}
    values['background_drift_mean']=(values['background_drift_a']+values['background_drift_b'])/2
    values['outside_mask_change_mean']=(values['outside_mask_change_a']+values['outside_mask_change_b'])/2
    if not factual_validated:
        if any(key in arrays for key in ('factual_reference','reference_original_uint8')):
            raise ValueError('Unvalidated snapshot unexpectedly supplies factual reference arrays')
    else:
        if 'factual_reference' not in arrays:raise ValueError('Validated reference is missing')
        reference=np.asarray(arrays['factual_reference'],dtype=np.float64)[view]
        if reference.shape!=a.shape or not np.isfinite(reference).all() or reference.min()<0 or reference.max()>1:
            raise ValueError('Invalid factual reference')
        mse=float(np.sum((af-reference[1:5])**2,dtype=np.float64)/af.size)
        values.update(factual_replay_mse=mse,factual_replay_psnr_db=None if mse==0 else -10*math.log10(mse),
            factual_replay_ssim=independent_ssim(af,reference[1:5]),
            recorded_outside_mask_change=l1(reference[1:5],initial,~mask))
    return values


def compare_value(expected,actual,metric):
    if expected is None or actual is None:
        if expected is not actual:raise ValueError('Unavailable-value mismatch for '+metric)
        return None
    tolerance=1e-8 if metric=='factual_replay_psnr_db' else 1e-9 if metric=='factual_replay_ssim' else 1e-12
    error=abs(float(expected)-float(actual))
    if not math.isfinite(error) or error>tolerance:
        raise ValueError(f'Independent {metric} difference {error} exceeds {tolerance}')
    return error


def crosscheck(summary_path,validation_path):
    summary_path,validation_path=Path(summary_path).resolve(),Path(validation_path).resolve()
    summary=json.loads(summary_path.read_text());validation=json.loads(validation_path.read_text())
    run_path=Path(summary['source_runs']).resolve();run=json.loads((run_path/'run.json').read_text())
    if (run.get('status')!='completed' or validation.get('artifact_validation')!='passed'
            or validation.get('run_id')!=run['run_id'] or validation.get('run_record_sha256')!=digest(run_path/'run.json')):
        raise ValueError('Crosscheck requires a matching completed campaign and passed artifact validation')
    if summary.get('unmatched_units') or summary.get('malformed_records'):
        raise ValueError('Crosscheck refuses incomplete evaluation matrices')
    declared={(case,seed,method) for case in run['config']['case_ids'] for seed in run['config']['seeds'] for method in run['config']['methods']}
    rows={}
    for row in summary['rows']:
        key=(row['case_id'],row['seed'],row['method'])
        if row['analysis_status']!='valid' or key in rows:raise ValueError('Invalid or duplicate evaluation unit')
        rows[key]=row
    if set(rows)!=declared or validation['pairs']!=len(rows):raise ValueError('Evaluation does not cover the declared scientific matrix')
    checked=[];seen=set();errors=defaultdict(list)
    for source in summary['provenance']:
        path=Path(source['metadata_path']).resolve()
        if run_path not in path.parents or digest(path)!=source['metadata_sha256']:
            raise ValueError('Pair metadata changed or belongs to a different campaign')
        metadata=json.loads(path.read_text())
        if metadata.get('stage')=='equivalence':continue
        key=(metadata['case_id'],metadata['seed'],metadata['method'])
        if key not in rows or key in seen:raise ValueError('Unexpected or duplicate source pair')
        seen.add(key)
        if metadata['source_digest']!=run['source_digest'] or source['source_digest']!=run['source_digest']:
            raise ValueError('Pair source digest differs from executed campaign')
        archive=(path.parent/metadata.get('arrays_file','arrays.npz')).resolve()
        if path.parent not in archive.parents or digest(archive)!=metadata['arrays_sha256'] or source['arrays_sha256']!=metadata['arrays_sha256']:
            raise ValueError('Pair arrays changed or escaped their directory')
        factual=metadata.get('factual_reference_validated',True)
        if type(factual) is not bool or rows[key].get('factual_reference_validated',True)!=factual:
            raise ValueError('Factual-source eligibility differs from analysis')
        with np.load(archive,allow_pickle=False) as arrays:
            measured=recompute(arrays,metadata['selected_view'],factual)
        differences={metric:compare_value(rows[key].get(metric),value,metric) for metric,value in measured.items()}
        if rows[key].get('action_endpoint_error_pixels') is not None:raise ValueError('No calibrated action endpoint exists')
        for metric,error in differences.items():
            if error is not None:errors[metric].append(error)
        checked.append({'case_id':key[0],'seed':key[1],'method':key[2],'scene_id':metadata['scene_id'],
            'source_role':metadata.get('source_role','legacy_recorded_validation'),
            'factual_reference_validated':factual,'metadata_sha256':source['metadata_sha256'],
            'arrays_sha256':source['arrays_sha256'],'recomputed':measured,'absolute_errors':differences})
    if seen!=declared:raise ValueError('Hash-pinned sources do not cover the declared matrix')
    # Independently confirm the evaluator's within-campaign equal-scene weighting.
    aggregates={}
    for method in run['config']['methods']:
        aggregates[method]={}
        for metric in ('background_drift_mean','pair_background_difference','outside_mask_change_mean','factual_replay_mse','factual_replay_psnr_db','factual_replay_ssim'):
            groups=defaultdict(list)
            for row in checked:
                if row['method']==method and row['recomputed'][metric] is not None:groups[row['scene_id']].append(row['recomputed'][metric])
            recomputed=float(np.mean([np.mean(values) for values in groups.values()])) if groups else None
            expected=summary['methods'][method]['scene_equal_weight_metrics'][metric]['mean']
            aggregates[method][metric]={'recomputed':recomputed,'evaluator':expected,'absolute_error':compare_value(expected,recomputed,metric)}
    return {'kind':'independent_numpy_and_separable_ssim_metric_recomputation','status':'passed',
        'observed_utc':datetime.now(timezone.utc).isoformat(),'run_id':run['run_id'],'run_path':str(run_path),
        'source_digest':run['source_digest'],'run_record_sha256':digest(run_path/'run.json'),
        'summary_path':str(summary_path),'summary_sha256':digest(summary_path),
        'validation_path':str(validation_path),'validation_sha256':digest(validation_path),
        'crosscheck_code_sha256':digest(__file__),'pairs':len(checked),'factual_reference_pairs':sum(r['factual_reference_validated'] for r in checked),
        'source_roles':sorted({r['source_role'] for r in checked}),'case_windows':len({r['case_id'] for r in checked}),
        'scope':'All declared method/case/seed pairs; selected external view; float future slots 1–4; slot 0 excluded',
        'metric_tolerances':{'RGB_L1_and_MSE':1e-12,'PSNR_dB':1e-8,'Gaussian_RGB_SSIM':1e-9},
        'maximum_absolute_errors':{metric:max(values) for metric,values in errors.items()},
        'method_aggregate_checks':aggregates,'rows':checked,
        'interpretation':'Confirms arithmetic and source eligibility; does not establish physical invariance, action adherence, or independent scenes'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,required=True);parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args(argv)
    try:result=crosscheck(args.summary,args.validation)
    except (ValueError,OSError,KeyError,TypeError) as error:
        result={'status':'failed','reason':str(error)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({key:value for key,value in result.items() if key in ('status','run_id','pairs','maximum_absolute_errors','reason')}))
    return 0 if result['status']=='passed' else 2


if __name__=='__main__':raise SystemExit(main())
