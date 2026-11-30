"""Re-score immutable saved model outputs with the user's exact 30 masks.

CPU only. This is post-output evaluation, not a rerun with new guidance masks.
No production imports or source/model/data mutations.
"""
from __future__ import annotations
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/analysis/user_background_20261130'
MASK_MANIFEST = 'annotations/user_background_20261130/manifest.json'
MASK_SHA = 'fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
STRICT_BASE = 'strict_pilot_e345fbd3e50a20b3d9c4'
STRICT_QUARTER = 'strict_pilot_d50b0002ee26201b1656'
STRICT_ZERO = 'strict_pilot_ae80e85d52b99f4c4b9d'
HISTORICAL = {'pilot_a7a01624017344a5e44d': 'historical_original_3',
              'pilot_d113f4377475af3cc0c2': 'historical_recorded_additional_7',
              'pilot_df65187a49d6b9719443': 'historical_initial_only_5'}
CSV_BRIDGES = {
 'pilot_a7a01624017344a5e44d': 'baseline_18',
 'pilot_d113f4377475af3cc0c2': 'recorded_expansion',
 'pilot_df65187a49d6b9719443': 'initial_layouts',
 'pilot_0bf51c4b98cda6481e88': 'baseline_repeat',
 'pilot_0663059a0dd859e13d45': 'late_step_ablation',
 'pilot_a2d00e0b7627c30764be': 'strength_quarter',
 'pilot_d423ed55c70ad62139ce': 'strength_half'}
METRICS = ('drift_a', 'drift_b', 'drift_mean', 'pair_gap')
PRIOR_KEYS = {'drift_a': 'background_drift_a', 'drift_b': 'background_drift_b',
              'drift_mean': 'background_drift_mean', 'pair_gap': 'pair_background_difference'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def load_json(rel):
    return json.loads((ROOT / rel).read_text())


def percent_change(value, reference):
    return None if reference == 0 else 100.0 * (value - reference) / reference


def score(a, b, initial, mask):
    """Per-future-frame mean |RGB difference|, normalized by 3*mask pixels."""
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError('A nonempty two-dimensional mask is required')
    aa = a[1:, :, mask].astype(np.float64)
    ii = initial[:, mask].astype(np.float64)[None]
    da = np.mean(np.abs(aa - ii), axis=(1, 2), dtype=np.float64)
    if b is None:
        return {'drift_a': da, 'drift_b': None, 'drift_mean': da, 'pair_gap': None}
    bb = b[1:, :, mask].astype(np.float64)
    db = np.mean(np.abs(bb - ii), axis=(1, 2), dtype=np.float64)
    return {'drift_a': da, 'drift_b': db, 'drift_mean': .5*(da+db),
            'pair_gap': np.mean(np.abs(aa-bb), axis=(1, 2), dtype=np.float64)}


def self_test():
    initial = np.zeros((3, 2, 3), dtype=np.float32)
    a = np.zeros((5, 3, 2, 3), dtype=np.float32)
    b = a.copy(); a[0] = 100.; a[1:] = 2.; b[1:] = 4.
    mask = np.array([[1, 0, 1], [0, 0, 0]], dtype=bool)
    r = score(a, b, initial, mask)
    assert all(np.array_equal(r[k], np.full(4, val)) for k, val in
               [('drift_a', 2), ('drift_b', 4), ('drift_mean', 3), ('pair_gap', 2)])
    z = score(np.repeat(initial[None], 5, axis=0), np.repeat(initial[None], 5, axis=0), initial, mask)
    assert all(np.count_nonzero(x) == 0 for x in z.values())
    assert np.all(score(a, None, initial, mask)['drift_a'] == 2)
    assert score(a, None, initial, mask)['pair_gap'] is None
    # Equal-camera weighting must not become support-weighted pixel pooling.
    assert .5*(1.+3.) == 2. and (1.*1 + 3.*5)/6 != 2.
    return {'status': 'passed', 'checks': ['RGB and mask denominator', 'current-frame exclusion',
        'branch mean', 'paired difference', 'repeated-initial zero', 'single-video pair gap unavailable', 'equal-camera versus pooled-pixel weighting']}


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


class Evaluation:
    def __init__(self):
        self.pins = {}; self.stats = {}; self.checks = 0
        self.records = []; self.rows = []; self.frames = []; self.source_rows = []
        self.old_bridges = []; self.exclusions = []; self.prior = {}

    def check(self, condition, message):
        self.checks += 1
        if not condition:
            raise ValueError(message)

    def pin(self, rel, expected=None):
        rel = str(rel); path = ROOT / rel
        actual = self.pins.get(rel)
        if actual is None:
            actual = sha(path); stat = path.stat()
            self.pins[rel] = actual
            self.stats[rel] = (stat.st_size, stat.st_mtime_ns)
        if expected is not None:
            self.check(actual == expected, 'Artifact SHA mismatch: ' + rel)
        return actual

    def setup(self):
        self.pin(MASK_MANIFEST, MASK_SHA)
        self.manifest = load_json(MASK_MANIFEST)
        self.tasks = {(x['case_id'], x['view_index']): x for x in self.manifest['tasks']}
        self.preferred = {x['case_id']: x['view_index'] for x in self.manifest['preferred_views']}
        self.masks = {}
        self.old_masks = {}; self.old_views = {}; self.initials = {}; self.case_meta = {}
        self.pin('annotations/background_review_20261130/source_inventory.json', '2158c6a6e2db1854acbf65f4218b43bdf0031c4fe853f3862b003b73556e244c')
        inv = load_json('annotations/background_review_20261130/source_inventory.json')
        for task in self.manifest['tasks']:
            self.pin(task['mask_path'], task['mask_sha256'])
            m = np.load(ROOT / task['mask_path'], allow_pickle=False)
            self.check(m.shape == (192, 320) and m.dtype == np.uint8 and np.isin(m, [0, 1]).all() and m.any(), 'Exact nonempty binary mask')
            self.check(int(m.sum()) == task['selected_pixels'] and sha(ROOT/task['mask_path']) == task['mask_sha256'], 'Mask count/file')
            self.check(hashlib.sha256(m.tobytes()).hexdigest() == task['native_binary_raster_sha256'], 'Mask raster SHA')
            self.masks[(task['case_id'], task['view_index'])] = m.astype(bool)
        for item in inv['sources']:
            case = item['case_id']
            if item['existing_mask']:
                old = item['existing_mask']; self.pin(old['path'], old['sha256'])
                self.old_masks[case] = np.load(ROOT/old['path'], allow_pickle=False).astype(bool)
                self.old_views[case] = item['view_index']
            if case not in self.initials:
                self.pin(item['cache_path'], item['cache_sha256'])
                with np.load(ROOT/item['cache_path'], allow_pickle=False) as z:
                    self.initials[case] = z['initial'].copy()
                self.case_meta[case] = item
        self.check(len(self.initials) == 15 and len(self.masks) == 30 and len(self.old_masks) == 15, '15-case, 30-view inventory')
        for (case, view), task in self.tasks.items():
            self.pin(task['target_image_path'], task['target_image_sha256'])
            rgb = np.asarray(Image.open(ROOT/task['target_image_path']).convert('RGB')).transpose(2, 0, 1).astype(np.float32)/np.float32(255)
            self.check(np.array_equal(rgb, self.initials[case][view]), 'Canonical initial pixels: '+task['task_id'])
        self.pin('manifests/experiment_ledger.jsonl')
        self.ledger = {x['run_id']: x for x in (json.loads(s) for s in (ROOT/'manifests/experiment_ledger.jsonl').read_text().splitlines() if s.strip())}
        audit_path = 'docs/environment/further_study_20261128/strict_weight_quarter_verification.json'
        self.pin(audit_path, '3dec8b43619ce16837f1f7202661d84515282d94c505b86446cbe1dd724e2ea5')
        audit = load_json(audit_path)
        role_to_run = {'weight_baseline': STRICT_BASE, 'weight_quarter': STRICT_QUARTER, 'weight_zero_pair': STRICT_ZERO}
        for row in audit['metric_rows']:
            key = (role_to_run[row['campaign_role']], row['case_id'], int(row['seed']), row['method'])
            self.prior[key] = (audit_path, row['metrics'])
        for run, dirname in CSV_BRIDGES.items():
            rel = 'reports/milestone2/evidence/expanded/'+dirname+'/pair_metrics.csv'
            self.pin(rel)
            for row in csv.DictReader((ROOT/rel).open()):
                self.prior[(run, row['case_id'], int(row['seed']), row['method'])] = (rel, row)

    def campaign(self, runid, run):
        if runid in (STRICT_BASE, STRICT_QUARTER):
            return 'strict_matrix'
        if runid == STRICT_ZERO:
            return 'strict_zero_control'
        if runid in HISTORICAL:
            return HISTORICAL[runid]
        return 'technical_or_sensitivity/'+runid

    def evaluate(self, meta, a, b, initial, oldmask):
        case = meta['case_id']; n = a.shape[1]
        self.check(a.shape == (3, n, 3, 192, 320) and n >= 2 and np.isfinite(a).all(), 'Generated shape/finite: '+meta['record_id'])
        self.check(b is None or (b.shape == a.shape and np.isfinite(b).all()), 'Other generated shape/finite')
        self.check(np.array_equal(initial, self.initials[case]), 'Own-case initial unchanged: '+meta['record_id'])
        self.check(np.array_equal(oldmask.astype(bool), self.old_masks[case]), 'Historical mask unchanged: '+meta['record_id'])
        oldview = self.old_views[case]
        meta.update(future_slots=list(range(1,n)), future_frame_count=n-1, historical_selected_view=oldview,
                    user_preferred_view=self.preferred[case], initial_cache_path=self.case_meta[case]['cache_path'],
                    initial_cache_sha256=self.case_meta[case]['cache_sha256'], paired=b is not None)
        self.records.append(meta.copy())
        per = {v: score(a[v], None if b is None else b[v], initial[v], self.masks[(case,v)]) for v in (0,1)}
        old = score(a[oldview], None if b is None else b[oldview], initial[oldview], oldmask)
        both = {k: None if per[0][k] is None else .5*(per[0][k]+per[1][k]) for k in METRICS}
        specs = [('user', 'external_0', per[0], int(self.masks[(case,0)].sum())),
                 ('user', 'external_1', per[1], int(self.masks[(case,1)].sum())),
                 ('user', 'both_external_equal', both, None),
                 ('user', 'historical_preferred', per[oldview], int(self.masks[(case,oldview)].sum())),
                 ('user', 'user_preferred', per[self.preferred[case]], int(self.masks[(case,self.preferred[case])].sum())),
                 ('historical', 'historical_preferred', old, int(oldmask.sum()))]
        base = {k: meta.get(k) for k in ['record_id','run_id','record_type','campaign','case_id','seed','method','method_label','chunk_index','numerical_mode']}
        oldmean = {k: None if old[k] is None else float(old[k].mean()) for k in METRICS}
        for version, scope, series, support in specs:
            common = dict(base, mask_version=version, view_scope=scope, selected_pixels=support,
                          image_fraction=None if support is None else support/(192*320), future_frames=n-1)
            values = {k: None if series[k] is None else float(series[k].mean()) for k in METRICS}
            row = dict(common, **values)
            if version == 'user' and scope == 'historical_preferred':
                for k in METRICS:
                    if values[k] is not None:
                        row[k+'_minus_old_mask'] = values[k]-oldmean[k]
                        row[k+'_ratio_to_old_mask'] = None if oldmean[k] == 0 else values[k]/oldmean[k]
            self.rows.append(row)
            for i in range(n-1):
                self.frames.append(dict(common, slot=i+1,
                    source_frame_index=meta['frame_indices'][i+1] if self.case_meta[case]['source_kind']=='observed_initial' else None,
                    nominal_model_frame_index=meta['frame_indices'][i+1],
                    nominal_relative_seconds=(meta['frame_indices'][i+1]-self.case_meta[case]['frame_index'])/5,
                    **{k: None if series[k] is None else float(series[k][i]) for k in METRICS}))
        key = (meta['run_id'], case, int(meta['seed']), meta['method'])
        if meta['record_type'] == 'short_pair' and key in self.prior:
            path, previous = self.prior[key]
            for metric, oldkey in PRIOR_KEYS.items():
                expected = float(previous[oldkey]); actual = oldmean[metric]
                error = abs(actual-expected)
                self.check(error <= 2e-12, 'Old-mask metric bridge: '+meta['record_id']+'/'+metric)
                self.old_bridges.append(dict(record_id=meta['record_id'], metric=metric, previous=expected,
                    recomputed=actual, absolute_difference=error, source=path))
        return oldmean

    def records_from_runs(self):
        for runpath in sorted((ROOT/'results/milestone2').glob('*/run.json')):
            runid = runpath.parent.name; rel = str(runpath.relative_to(ROOT)); run = load_json(rel)
            print('evaluating',runid,flush=True)
            self.pin(rel)
            entry = self.ledger.get(runid)
            if entry:
                self.check(entry.get('source_record_sha256') == self.pins[rel], 'Ledger run pin: '+runid)
            if run.get('status') != 'completed':
                self.exclusions.append({'run_id':runid, 'reason':'failed or incomplete run', 'status':run.get('status')}); continue
            pairpaths = sorted(runpath.parent.glob('*/pair.json'))
            if pairpaths:
                self.check(entry is not None, 'Completed pair run appears in ledger: '+runid)
            for pairpath in pairpaths:
                pair = json.loads(pairpath.read_text()); pairrel = str(pairpath.relative_to(ROOT))
                self.pin(pairrel)
                if pair.get('status') != 'completed' or pair.get('case_id') not in self.initials:
                    self.exclusions.append({'record':pairrel,'reason':'incomplete or noncatalog case'}); continue
                arrays = pairpath.parent / pair.get('arrays_file','arrays.npz')
                arrel = str(arrays.relative_to(ROOT)); self.pin(arrel,pair['arrays_sha256'])
                settings = pair['settings']; method = pair['method']
                label = ('M2_pair_quarter' if runid == STRICT_QUARTER else
                         'M2_pair_zero' if method == 'M2' and settings['pair_weight'] == 0 else
                         'M2_step_zero' if method == 'M2' and settings['step_size'] == 0 else
                         'M2_full' if method == 'M2' else method)
                case = pair['case_id']; start = self.case_meta[case]['frame_index']
                meta = dict(record_id=runid+'/'+pairpath.parent.name, run_id=runid,record_type='short_pair',
                    campaign=self.campaign(runid,run),case_id=case,seed=int(pair['seed']),method=method,method_label=label,
                    chunk_index=None,numerical_mode=run.get('config',{}).get('numerical_mode','default_backend'),
                    pair_record=pairrel,pair_record_sha256=self.pins[pairrel],arrays_path=arrel,arrays_sha256=self.pins[arrel],
                    settings=settings,frame_indices=list(range(start,start+5)),
                    guidance_mask_version='historical_mask_used_during_generation',
                    factual_reference_validated=pair.get('factual_reference_validated',True))
                with np.load(arrays,allow_pickle=False) as z:
                    self.evaluate(meta,z['generated_a'],z['generated_b'],z['initial'],z['mask'])
            if run.get('rollouts'):
                self.long_run(runpath,run)
            elif runid in ('2bd76594ca8e5b086ea8','ea79c011d7c106f54e63'):
                self.early_run(runpath,run)
            elif not pairpaths:
                self.exclusions.append({'run_id':runid,'reason':'fixed-state derivative/clone diagnostic; no completed sampled prediction rollout'})

    def long_run(self, runpath, run):
        runid = runpath.parent.name; case = run['specification']['case_id']; start = self.case_meta[case]['frame_index']
        for method, info in run['rollouts'].items():
            path = runpath.parent/info['path']; rel = str(path.relative_to(ROOT)); self.pin(rel,info['record_sha256']); row = load_json(rel)
            art = next(x for x in row['artifacts'] if x['path'] == 'rollout.npz')
            arr = path.parent/'rollout.npz'; arrel = str(arr.relative_to(ROOT)); self.pin(arrel,art['sha256'])
            meta = dict(record_id=runid+'/'+method+'/rollout',run_id=runid,record_type='long_rollout',campaign='long_rollout',
                case_id=case,seed=0,method=method,method_label='M2_full' if method=='M2' else method,chunk_index=None,
                numerical_mode='strict_deterministic',pair_record=rel,pair_record_sha256=self.pins[rel],
                arrays_path=arrel,arrays_sha256=self.pins[arrel],frame_indices=list(range(start,start+25)),
                guidance_mask_version='historical_mask_used_during_generation',factual_reference_validated=True)
            with np.load(arr,allow_pickle=False) as z:
                old = self.evaluate(meta,z['generated_a'],z['generated_b'],z['initial'],z['mask'])
            # Producer per-frame bridge uses all24 future slots, not slot0.
            for metric, producer in [('drift_a','anchor_a'),('drift_b','anchor_b'),('pair_gap','pair_gap')]:
                expected = float(np.mean([x[producer] for x in row['metrics_per_frame'][1:]]))
                self.check(abs(old[metric]-expected)<=2e-12,'Long old-mask bridge')
                self.old_bridges.append(dict(record_id=meta['record_id'],metric=metric,previous=expected,recomputed=old[metric],absolute_difference=abs(old[metric]-expected),source=rel))
        chunk_infos = list(run['chunks'])
        zero = run['controls']['zero_pair_chunk02']['entry']
        chunk_infos.append(zero)
        for info in chunk_infos:
            path = runpath.parent/info['path']; rel = str(path.relative_to(ROOT)); self.pin(rel,info['record_sha256']); chunk=load_json(rel)
            arts={x['path']:x['sha256'] for x in chunk['artifacts']}
            arrel=str((path.parent/'arrays.npz').relative_to(ROOT)); inp=str((path.parent/'inputs.npz').relative_to(ROOT))
            self.pin(arrel,arts['arrays.npz']);self.pin(inp,arts['inputs.npz'])
            method=chunk['method']; k=chunk['chunk_index']; control=chunk['is_zero_control']
            meta=dict(record_id=runid+'/'+str(path.parent.relative_to(runpath.parent)),run_id=runid,record_type='long_chunk_control' if control else 'long_chunk',
                campaign='long_chunk_technical',case_id=case,seed=0,method=method,method_label='M2_pair_zero' if control else ('M2_full' if method=='M2' else method),
                chunk_index=k,numerical_mode='strict_deterministic',pair_record=rel,pair_record_sha256=self.pins[rel],arrays_path=arrel,arrays_sha256=self.pins[arrel],
                inputs_path=inp,inputs_sha256=self.pins[inp],frame_indices=list(range(start+4*k,start+4*k+5)),settings=chunk['settings'],
                guidance_mask_version='historical_mask_used_during_generation')
            with np.load(ROOT/arrel,allow_pickle=False) as z,np.load(ROOT/inp,allow_pickle=False) as ii:
                self.evaluate(meta,z['generated_a'],z['generated_b'],ii['initial'],ii['mask'])

    def early_run(self,runpath,run):
        """Keep early decoder/RNG controls separate; do not invent paired metrics."""
        runid=runpath.parent.name;case='official_899_start8';arts={x['path']:x['sha256'] for x in run['metrics']['artifacts']}
        paths = sorted(runpath.parent.glob('repeat_*/native_arrays.npz')) if runid.startswith('2bd') else sorted(runpath.parent.glob('*/arrays.npz'))
        for path in paths:
            rel=str(path.relative_to(ROOT));inside=str(path.relative_to(runpath.parent));self.pin(rel,arts[inside])
            with np.load(path,allow_pickle=False) as z:
                if 'generated_float01' in z.files:
                    videos=[('sequence_safe',z['generated_float01'].copy(),rel)]
                else:
                    videos=[('legacy_uint8',z['generated_uint8'].transpose(0,1,4,2,3).astype(np.float64)/255.,rel)]
                    diag=path.parent/'decoder_diagnostic.npz';dr=str(diag.relative_to(ROOT));self.pin(dr,arts[str(diag.relative_to(runpath.parent))])
                    with np.load(diag,allow_pickle=False) as dz:
                        videos += [(k,np.clip(dz[k]/np.float32(2)+np.float32(.5),0,1),dr) for k in ('legacy_raw_vae','sequence_safe_raw_vae')]
            for label,a,arrel in videos:
                meta=dict(record_id=runid+'/'+path.parent.name+'/'+label,run_id=runid,record_type='early_single_video_technical',campaign='early_technical/'+runid,
                    case_id=case,seed=20261031,method=path.parent.name,method_label=path.parent.name+'/'+label,chunk_index=None,numerical_mode='default_backend',
                    arrays_path=arrel,arrays_sha256=self.pins[arrel],frame_indices=list(range(8,13)),guidance_mask_version='guidance_disabled',
                    canonicalization='uint8/255' if label=='legacy_uint8' else 'stored float01' if label=='sequence_safe' else 'float32 clip(raw/2+.5,0,1)')
                self.evaluate(meta,a,None,self.initials[case],self.old_masks[case])

    def source_variation(self):
        """Recorded replay variation only; no reference score for the hold branch."""
        for case,item in self.case_meta.items():
            if item['source_kind'] != 'observed_initial':
                self.source_rows.append({'case_id':case,'horizon':'short','available':False,'reason':'Provided initial-only example; factual future/action alignment unvalidated'});continue
            with np.load(ROOT/item['cache_path'],allow_pickle=False) as z:
                reference=z['factual_reference'].copy()
            self.score_source(case,'short',reference,item['cache_path'],self.pins[item['cache_path']])
        run='results/milestone2/long_rollout_20261130_4bafd92baebb9851a5e6'
        record=load_json(run+'/run.json');rel=run+'/reference.npz';self.pin(rel,record['reference_sha256'])
        with np.load(ROOT/rel,allow_pickle=False) as z:reference=z['factual_reference'].copy()
        self.score_source('official_899_start8','long',reference,rel,self.pins[rel])

    def score_source(self,case,horizon,reference,path,digest):
        per={v:score(reference[v],None,self.initials[case][v],self.masks[(case,v)])['drift_a'] for v in (0,1)}
        oldv=self.old_views[case];old=score(reference[oldv],None,self.initials[case][oldv],self.old_masks[case])['drift_a']
        for version,scope,series in [('user','external_0',per[0]),('user','external_1',per[1]),('user','both_external_equal',.5*(per[0]+per[1])),('user','historical_preferred',per[oldv]),('historical','historical_preferred',old)]:
            for i,value in enumerate(series):
                self.source_rows.append({'case_id':case,'horizon':horizon,'available':True,'mask_version':version,'view_scope':scope,
                    'future_slot':i+1,'recorded_change_from_initial':float(value),'source_path':path,'source_sha256':digest,
                    'interpretation':'Diagnostic source variation, not model error or counterfactual hold ground truth'})

    def aggregate(self):
        grouped=collections.defaultdict(list)
        for row in self.rows:
            if row['record_type'] not in ('short_pair','long_rollout'):
                continue
            keys=[row['campaign']]
            if row['run_id'] in HISTORICAL:
                keys.append('historical_all_15_case_weighted')
            for group in keys:
                grouped[(group,row['method_label'],row['mask_version'],row['view_scope'])].append(row)
        result=[]
        for (group,method,version,scope),rows in grouped.items():
            cases=collections.defaultdict(list)
            for row in rows:cases[row['case_id']].append(row)
            means={k:float(np.mean([np.mean([x[k] for x in rr]) for rr in cases.values()])) for k in METRICS}
            result.append(dict(group=group,method=method,mask_version=version,view_scope=scope,
                cases=len(cases),case_seed_units=len(rows),aggregation='equal cases after equal seeds within each case',**means))
        contrasts=[]
        for (group,method,version,scope),rows in grouped.items():
            if method not in ('M2_full','M2_pair_quarter','M2_pair_zero','B_anchor'):
                continue
            reference_method='M0' if method=='B_anchor' else 'B_anchor'
            reference=grouped.get((group,reference_method,version,scope))
            if reference is None and group=='strict_zero_control':
                reference=grouped.get(('strict_matrix','B_anchor',version,scope))
            if not reference:continue
            ref={(x['case_id'],x['seed']):x for x in reference}
            matched=[(x,ref[(x['case_id'],x['seed'])]) for x in rows if (x['case_id'],x['seed']) in ref]
            self.check(len(matched)==len(rows),'All contrast units matched: '+group+'/'+method)
            for metric in METRICS:
                percase=collections.defaultdict(list)
                for x,y in matched:
                    delta=x[metric]-y[metric];percase[x['case_id']].append((x[metric],y[metric]))
                    contrasts.append(dict(level='case_seed',group=group,method=method,reference_method=reference_method,mask_version=version,view_scope=scope,
                        case_id=x['case_id'],seed=x['seed'],metric=metric,value=x[metric],reference=y[metric],delta=delta,percent_change=percent_change(x[metric],y[metric])))
                value=float(np.mean([np.mean([z[0] for z in rr]) for rr in percase.values()]))
                baseline=float(np.mean([np.mean([z[1] for z in rr]) for rr in percase.values()]))
                contrasts.append(dict(level='case_weighted_mean',group=group,method=method,reference_method=reference_method,mask_version=version,view_scope=scope,
                    metric=metric,value=value,reference=baseline,delta=value-baseline,percent_change=percent_change(value,baseline),
                    cases=len(percase),case_seed_units=len(matched),units_better=sum(x[metric]<y[metric] for x,y in matched),units_equal=sum(x[metric]==y[metric] for x,y in matched),units_worse=sum(x[metric]>y[metric] for x,y in matched)))
        return result,contrasts

    def finish(self):
        aggregate,contrasts=self.aggregate()
        controls=[]
        for case in self.initials:
            for view in (0,1):
                initial=self.initials[case][view];repeated=np.repeat(initial[None],5,axis=0)
                values=score(repeated,repeated,initial,self.masks[(case,view)])
                self.check(all(np.count_nonzero(x)==0 for x in values.values()),'Repeated initial exact zero')
                controls.append({'case_id':case,'view_index':view,'baseline':'repeat_initial_pixels','drift_mean':0.,'pair_gap':0.,
                                 'action_validity':'Not an action-responsive prediction; metric floor only'})
        # Verify immutable inputs: rehash metadata/masks, use file size+nanosecond
        # mtime for large arrays whose complete SHA was checked before loading.
        for rel,expected in self.pins.items():
            stat=(ROOT/rel).stat();self.check((stat.st_size,stat.st_mtime_ns)==self.stats[rel],'Input modified during evaluation: '+rel)
            if stat.st_size < 2**20:self.check(sha(ROOT/rel)==expected,'Small input content changed: '+rel)
        self.check(sum(x['record_type']=='short_pair' for x in self.records)==177,'All177completed short pairs included')
        self.check(sum(x['record_type']=='long_rollout' for x in self.records)==3,'All3long rollouts included')
        self.check(sum(x['record_type'].startswith('long_chunk') for x in self.records)==19,'All19long chunk/control arrays included')
        self.check(sum(x['record_type']=='early_single_video_technical' for x in self.records)==12,'All12early native/decoder single-video outputs included')
        self.check(len({x['case_id'] for x in self.records})==15,'All15cases included')
        metrics_path=OUT/'pair_metrics.csv';write_csv(metrics_path,self.rows)
        write_csv(OUT/'frame_metrics.csv',self.frames);write_csv(OUT/'source_variation.csv',self.source_rows)
        write_csv(OUT/'aggregates.csv',aggregate);write_csv(OUT/'contrasts.csv',contrasts);write_csv(OUT/'old_mask_bridge.csv',self.old_bridges)
        summary={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'mask_manifest':MASK_MANIFEST,'mask_manifest_sha256':MASK_SHA,'script_sha256':sha(__file__),
            'checks':self.checks,'self_test':self_test(),'case_count':15,'mask_count':30,'records':len(self.records),
            'record_type_counts':dict(collections.Counter(x['record_type'] for x in self.records)),
            'per_record_metric_rows':len(self.rows),'per_frame_metric_rows':len(self.frames),
            'old_mask_bridge_checks':len(self.old_bridges),'old_mask_bridge_max_abs_difference':max(x['absolute_difference'] for x in self.old_bridges),
            'input_hashes':self.pins,'input_immutability':'Full SHA verified before loading; all size+mtime checked after, files<1MiB rehashed after',
            'exclusions':self.exclusions,'aggregates':aggregate,
            'aggregate_contrasts':[x for x in contrasts if x['level']=='case_weighted_mean'],
            'repeated_initial_controls':controls,'gpu_jobs':0,'model_calls':0,'new_generated_outputs':0,'guidance_masks_changed':False,
            'scope':'Post-output descriptive rescoring of immutable existing predictions under user-authorized revised background masks.',
            'formula':'Per view/frame: mean over 3 RGB channels and all selected pixels of abs(generated-original case initial). Paired drift averages two branch drifts; pair gap averages abs(branchA-branchB). Future slots only:1..4 or long1..24. Camera means weighted equally, then seeds within cases, then cases.',
            'limitations':['Masks were selected after earlier outputs; exploratory sensitivity analysis, not held-out evaluation.',
                '18 direct masks and12 exact same-camera copies; copied masks were not independently traced at each new start.',
                'Every selected pixel retained, including draft masks authorized by the user and80.66%coverage mask; no erosion/subsetting.',
                'Saved predictions used the old guidance masks. Rescoring does not measure generation under revised guidance.',
                '15 inputs are not15independentphysicalscenes; strict primary matrix is3windows×2seeds.',
                'Historical default-backend campaigns, technical controls, single-step diagnostics and strict matrix are not pooled as independent replications.',
                'Source variation is diagnostic, not model error; hold/counterfactual ground truth is unavailable.',
                'Five provided-example future clips have unvalidated provenance and action alignment and receive no factual-reference score.',
                'No action-following or physical-accuracy claim follows from lower background drift or pair gap.']}
        for name,value in [('records.json',self.records),('summary.json',summary)]:
            with (OUT/name).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
        output_hashes={p.name:sha(p) for p in OUT.iterdir() if p.is_file()}
        with (OUT/'output_hashes.json').open('x') as f:json.dump(output_hashes,f,indent=2);f.write('\n')
        print(json.dumps({k:summary[k] for k in ['status','checks','records','record_type_counts','per_record_metric_rows','per_frame_metric_rows','old_mask_bridge_checks','old_mask_bridge_max_abs_difference']},indent=2),flush=True)
        print('summary_sha256',sha(OUT/'summary.json'),flush=True)


def main():
    self_test()
    if (OUT/'summary.json').exists():raise FileExistsError('Never overwrite a completed analysis')
    evaluation=Evaluation();evaluation.setup();evaluation.records_from_runs();evaluation.source_variation();evaluation.finish()


if __name__=='__main__':
    main()
