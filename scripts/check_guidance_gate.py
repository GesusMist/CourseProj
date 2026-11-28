#!/usr/bin/env python3
"""Independently check persisted real-model locality smoke evidence.

Array equality, artifact hashes, gradient finiteness/norms and source snapshot
hashes are recomputed. Runtime-only checks are explicitly distinguished when the
original runner did not retain their full tensors. Synthetic tests are not model
experiment evidence. This script performs no model inference or run mutation.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from causal_guidance.utils.provenance import atomic_json


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def require(condition,message):
    if not condition:raise ValueError(message)


def finite_number(value,name,nonnegative=True):
    require(type(value) in (int,float) and math.isfinite(value),f'{name} is not a finite number')
    require(not nonnegative or value>=0,f'{name} is negative')
    return float(value)


def verify_snapshot(path,expected_digest,cohort_path,cohort_digest):
    """Recompute source_digest using archive bytes, never the now-edited tree."""
    with tarfile.open(path,'r:gz') as archive:
        members={m.name:m for m in archive.getmembers() if m.isfile()}
        require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in members),'Unsafe archive path')
        h=hashlib.sha256();count=0
        for prefix in ('src','scripts'):
            for name in sorted(n for n in members if n.startswith(prefix+'/') and n.endswith('.py')):
                stream=archive.extractfile(members[name]);data=stream.read()
                h.update(name.encode());h.update(data);count+=1
        require(count>0 and h.hexdigest()==expected_digest,'Source snapshot differs from executed source digest')
        require(cohort_path in members,'Cohort not retained in source snapshot')
        data=archive.extractfile(members[cohort_path]).read()
        require(hashlib.sha256(data).hexdigest()==cohort_digest,'Snapshot cohort checksum mismatch')
    return dict(source_files=count,source_digest=h.hexdigest(),snapshot_sha256=sha(path),cohort_sha256=cohort_digest)


def verify_artifacts(folder,record):
    checked={}
    for item in record.get('artifacts',[]):
        rel=Path(item['path']);path=(folder/rel).resolve()
        require(not rel.is_absolute() and path.parent==folder.resolve(),'Artifact path escapes pair directory')
        require(item['path'] not in checked,'Duplicate artifact entry')
        require(path.is_file() and path.stat().st_size==item['bytes'] and item['bytes']>0,f'Missing/truncated {path.name}')
        digest=sha(path);require(digest==item['sha256'],f'Artifact hash mismatch: {path.name}')
        checked[item['path']]=digest
    needed={'arrays.npz','guidance_diagnostics.json'}|{f'{branch}_view{view}.mp4' for branch in ('a','b') for view in range(3)}
    require(needed<=set(checked),'Required output artifact missing from completion record')
    require(checked['arrays.npz']==record['arrays_sha256'],'Array hash disagrees with pair record')
    return checked


def load_arrays(folder):
    with np.load(folder/'arrays.npz',allow_pickle=False) as archive:
        arrays={k:archive[k].copy() for k in archive.files}
    shapes={'generated_a':(3,5,3,192,320),'generated_b':(3,5,3,192,320),
        'raw_vae_a':(3,5,3,192,320),'raw_vae_b':(3,5,3,192,320),
        'latents_a':(3,5,4,24,40),'latents_b':(3,5,4,24,40),
        'initial':(3,3,192,320),'mask':(192,320),'factual_reference':(3,5,3,192,320)}
    for key,shape in shapes.items():
        require(key in arrays and arrays[key].shape==shape,f'Invalid {key} shape')
        require(np.isfinite(arrays[key]).all(),f'Nonfinite {key}')
    require(np.isin(arrays['mask'],[0,1]).all() and arrays['mask'].mean()>=.01,'Invalid mask')
    for branch in ('a','b'):
        require(np.array_equal(arrays[f'generated_{branch}'],np.clip(arrays[f'raw_vae_{branch}']/2+.5,0,1)),
            'Saved display-float arrays differ from raw decoder outputs')
    return arrays


def compare_arrays(a,b,atol=1e-5,rtol=1e-5):
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),'Invalid comparison arrays')
    return dict(max_abs=float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64)))),
        exact_equal=bool(np.array_equal(a,b)),within_tolerance=bool(np.allclose(a,b,atol=atol,rtol=rtol)),atol=atol,rtol=rtol)


def verify_solver(diag):
    require(diag.get('solver_advances')==[50,50],'Not exactly 50 solver advances per branch')
    expected=[{'before':i,'after':i+1} for i in range(50)]
    require(diag.get('scheduler_step_trace')==[expected,expected],'Invalid scheduler advance trace')
    require(diag.get('future_slots')==[1,2,3,4],'Current slot entered guidance objective')
    require(diag.get('guidance_decode_policy')=='sequence_safe_5_frames_per_view','Unexpected guidance decoder policy')
    sigmas=np.asarray(diag.get('sigmas',[]))
    require(sigmas.shape==(51,) and np.isfinite(sigmas).all() and np.all(sigmas>=0),'Invalid Euler sigma sequence')
    require(np.all(np.diff(sigmas)<=0),'Euler sigmas are not monotonically decreasing')


def verify_gradient_artifact(path,diag):
    records=diag.get('guidance_records',[])
    require(records,'No real guidance steps were recorded')
    require(diag.get('gradient_mode')=='exact_current_step','Gate requires exact current-step gradient evidence')
    configured=diag.get('guidance_steps')
    require([r['step'] for r in records]==configured,'Guidance trace differs from configured selected steps')
    applied=[0,0]
    for record in records:
        require(len(record.get('branches',[]))==2,'Missing branch guidance records')
        require(record.get('gradient_mode')=='exact_current_step','Mixed or approximate gradient mode')
        for loss in ('loss_before','loss_after'):
            require(set(record.get(loss,{}))=={'anchor_a','anchor_b','anchor','pair','total'},'Incomplete loss trace')
            for key,value in record[loss].items():finite_number(value,f'{loss}.{key}')
        for branch,d in enumerate(record['branches']):
            norm=finite_number(d.get('gradient_rms'),'gradient_rms')
            finite_number(d.get('clean_gradient_rms'),'clean_gradient_rms')
            actual=finite_number(d.get('realized_delta_rms'),'realized_delta_rms')
            limit=finite_number(d.get('trust_bound'),'trust_bound')
            require(actual<=limit*(1+1e-6)+1e-12,'Realized update exceeds trust region')
            changed=finite_number(d.get('fraction_latents_changed'),'fraction_latents_changed')
            require(changed<=1,'Invalid changed-latent fraction')
            if d.get('status')=='applied':
                require(norm>0 and actual>0 and changed>0,'Applied correction has zero gradient/update')
                applied[branch]+=1
    require(min(applied)>0,'No actual nonzero applied correction for one or both branches')
    with np.load(path,allow_pickle=False) as evidence:
        checks=[]
        for branch in range(2):
            require(int(evidence[f'branch{branch}_step'])==records[0]['step'],'Gradient evidence step mismatch')
            item={'branch':branch,'step':records[0]['step']}
            for kind,field in (('latent_gradient','gradient_rms'),('clean_gradient','clean_gradient_rms')):
                key=f'branch{branch}_{kind}'
                require(key in evidence,'Missing gradient array')
                array=evidence[key]
                require(array.shape==(1,5,4,72,40),'Invalid saved gradient shape')
                require(np.isfinite(array).all() and np.any(array!=0),'Saved real gradient is nonfinite or identically zero')
                norm=float(np.sqrt(np.mean(array.astype(np.float64)**2)))
                recorded=records[0]['branches'][branch][field]
                require(math.isclose(norm,recorded,rel_tol=2e-5,abs_tol=1e-12),'Saved gradient norm differs from trace')
                item[kind+'_rms']=norm
            checks.append(item)
    expected_calls=50+2*len(records)
    require(diag.get('denoiser_evaluations')==[expected_calls,expected_calls],'Unexpected exact-VJP forward count')
    return dict(applied_updates_per_branch=applied,gradient_arrays=checks,
                gradient_artifact_sha256=sha(path),update_bound_evidence='rechecked runtime scalar traces; per-step latent deltas not saved')


def verify_run(run_dir):
    run_dir=Path(run_dir).resolve();record=json.loads((run_dir/'run.json').read_text())
    require(record.get('status')=='completed',f"Smoke is {record.get('status')}: {record.get('reason','no terminal success')}")
    config=record['config']
    require(config.get('stage')=='smoke' and config.get('active_phase')==2 and config.get('split')=='dev','Wrong experiment stage')
    require(record.get('holdout_consumed') is False,'Holdout consumption not excluded')
    require(record.get('slurm_job_id') and record.get('gpu'),'Missing real allocated-GPU provenance')
    frozen=record.get('frozen_state_sha256','')
    require(len(frozen)==64 and all(c in '0123456789abcdef' for c in frozen),'Missing frozen-model state digest')
    require(record.get('frozen_state_unchanged') is True,'Runtime frozen-weight check failed/missing')
    snapshot=verify_snapshot(run_dir/'source_snapshot.tar.gz',record['source_digest'],config['cohort'],record['cohort_sha256'])
    pairs={};summaries={}
    for folder in sorted(run_dir.iterdir()):
        if not folder.is_dir() or not (folder/'pair.json').is_file():continue
        pair=json.loads((folder/'pair.json').read_text())
        require(pair.get('status')=='completed',f"Attempt {folder.name} failed/incomplete: {pair.get('reason')}")
        require(pair.get('source_digest')==record['source_digest'],'Pair source version mismatch')
        require(pair.get('slurm_job_id')==record['slurm_job_id'],'Pair job mismatch')
        require(pair.get('selected_view') in (0,1),'Wrist guidance is invalid')
        artifacts=verify_artifacts(folder,pair)
        arrays=load_arrays(folder)
        diag=json.loads((folder/'guidance_diagnostics.json').read_text());verify_solver(diag)
        key=(pair['case_id'],pair['seed'],pair['method'],pair['stage'])
        require(key not in pairs,'Duplicate completed experiment key')
        pairs[key]=(pair,arrays,diag)
        summary=dict(method=pair['method'],stage=pair['stage'],case_id=pair['case_id'],seed=pair['seed'],
                     artifacts_verified=len(artifacts),arrays_sha256=artifacts['arrays.npz'])
        if pair['stage']=='smoke' and pair['method'] in ('B_anchor','M2'):
            require('gradient_evidence.npz' in artifacts,'Gradient evidence absent from hashed artifacts')
            summary['gradients']=verify_gradient_artifact(folder/'gradient_evidence.npz',diag)
        else:
            require(not diag.get('guidance_records'),'Zero/native path unexpectedly applied guidance')
            require(diag.get('denoiser_evaluations')==[50,50],'Zero/native path has extra denoiser calls')
        summaries[folder.name]=summary
    units={(k[0],k[1]) for k in pairs if k[3]=='smoke'}
    require(units,'No real smoke cases')
    comparisons=[]
    for case,seed in sorted(units):
        for method in ('M0','B_anchor','M2'):
            require((case,seed,method,'smoke') in pairs,f'Missing {method} real comparison')
        require((case,seed,'M2','equivalence') in pairs,'Missing saved zero-strength comparison')
        baseline=pairs[(case,seed,'M0','smoke')]
        zero=pairs[(case,seed,'M2','equivalence')]
        for key in [(case,seed,m,'smoke') for m in ('B_anchor','M2')]+[(case,seed,'M2','equivalence')]:
            require(pairs[key][0]['matched_inputs']==baseline[0]['matched_inputs'],'Methods did not use matching inputs')
            for shared in ('initial','mask','factual_reference'):
                require(np.array_equal(pairs[key][1][shared],baseline[1][shared]),'Saved shared inputs differ')
        checked={k:compare_arrays(baseline[1][k],zero[1][k]) for k in ('latents_a','latents_b','generated_a','generated_b')}
        require(all(v['within_tolerance'] for v in checked.values()),'Recomputed zero-strength equivalence failed')
        comparisons.append(dict(case_id=case,seed=seed,zero_strength=checked))
    native=record.get('checks',{}).get('native_vs_guided_M0',{})
    maximum=finite_number(native.get('max_abs'),'native_vs_M0.max_abs')
    atol=finite_number(native.get('atol'),'native_vs_M0.atol')
    rtol=finite_number(native.get('rtol'),'native_vs_M0.rtol')
    require(native.get('within_tolerance') is True and (native.get('exact_equal') is True or maximum<=atol),
        'Runtime native equivalence did not establish exact/absolute-tolerance agreement')
    # Original smoke preserves the numerical comparison, but not its native tensor.
    # Do not pretend that this comparison was recomputed from absent arrays.
    native_check=dict(native,evidence='runtime numeric comparison; native reference tensor not retained')
    return dict(status='passed',gate='G3',scope='real exact-gradient locality smoke; no efficacy/action-quality claim',
        run_id=record['run_id'],run_path=str(run_dir),run_metadata_sha256=sha(run_dir/'run.json'),
        slurm_job_id=record['slurm_job_id'],gpu=record['gpu'],snapshot=snapshot,
        pair_checks=summaries,recomputed_comparisons=comparisons,native_equivalence=native_check,
        frozen_model=dict(before_sha256=frozen,unchanged=True,evidence='runtime before/after model-state comparison in archived runner'),
        synthetic_test_evidence='Separate tests/unit/test_guided.py; not counted as model experiments',
        limitations=['Native-reference tensor and per-step corrected latent states were not retained by this smoke runner; their runtime numeric checks cannot be independently reconstructed.',
                     'A valid guidance gradient and equivalence do not demonstrate improved final videos or calibrated action adherence.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    try:result=verify_run(args.run)
    except Exception as error:
        result=dict(status='failed',gate='G3',run_path=str(args.run.resolve()),reason=str(error))
    result['verified_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    atomic_json(args.output,result)
    print(json.dumps(result,indent=2,allow_nan=False))
    return 0 if result['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
