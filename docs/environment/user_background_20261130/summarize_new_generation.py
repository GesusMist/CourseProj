"""Summarize the audited revised-mask generation, keeping old outputs immutable.

Use --case-summary-only for the requested 45-row historical overview.
Full generation summaries require a terminal run and a passing independent audit.
"""
from __future__ import annotations
import argparse
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OLD=ROOT/'results/analysis/user_background_20261130'
OUT=ROOT/'results/analysis/user_background_new_generation_20261130'
OLD_SHA='fa7274a244e3f991b9265d236b70ec8becda4f563ad23ac9510095db63436ab0'
MASK_SHA='fe939c83a9d1cdafacd0f2ac6da9e820365694657c352f23594148ebd1f06d7b'
SCOPES=('external_0','external_1','both_external_equal')
METHODS=('M0','B_anchor','M2_full','M2_quarter')
CASES=('official_899_start8','official_1799_start23','official_18599_start14')
METRICS=('Dobs_a','Dobs_b','Dobs','pair_gap','R0_a','R0_b','R0','Dself_a','Dself_b','Dself')
OLD_METHOD={'M0':'M0','B_anchor':'B_anchor','M2_full':'M2_full','M2_pair_quarter':'M2_quarter'}


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def csv_rows(path):
    with Path(path).open(newline='') as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def change(value,reference):return None if reference==0 else 100.*(value-reference)/reference


def per_view(a,b,initial,mask):
    """Return all5frame values; future summaries exclude slot0 explicitly."""
    selected=np.asarray(mask,dtype=bool)
    if not selected.any():raise ValueError('Nonempty user mask required')
    x=a[:,:,selected].astype(np.float64);y=b[:,:,selected].astype(np.float64);i=initial[:,selected].astype(np.float64)
    da=np.mean(np.abs(x-i[None]),axis=(1,2));db=np.mean(np.abs(y-i[None]),axis=(1,2))
    sa=np.mean(np.abs(x-x[:1]),axis=(1,2));sb=np.mean(np.abs(y-y[:1]),axis=(1,2))
    return {'Dobs_a':da,'Dobs_b':db,'Dobs':.5*(da+db),'pair_gap':np.mean(np.abs(x-y),axis=(1,2)),
        'R0_a':np.full(len(a),da[0]),'R0_b':np.full(len(a),db[0]),'R0':np.full(len(a),.5*(da[0]+db[0])),
        'Dself_a':sa,'Dself_b':sb,'Dself':.5*(sa+sb)}


def formula_fixture():
    i=np.zeros((3,1,2),dtype=np.float64);a=np.zeros((3,3,1,2));b=a.copy()
    a[:,:,0,0]=[[.4,.2,0],[.2,.4,0],[.4,0,.2]];b[:,:,0,0]=a[:,:,0,0]/2
    a[:,:,0,1]=99;b[:,:,0,1]=-99
    v=per_view(a,b,i,np.array([[1,0]],dtype=np.uint8))
    expected={'Dobs_a':.2,'Dobs_b':.1,'Dobs':.15,'pair_gap':.1,'R0':.15,'Dself':.1}
    for key,value in expected.items():
        actual=v[key][1:].mean();assert abs(actual-value)<1e-15,(key,actual,value)
    static=per_view(np.repeat(a[:1],3,axis=0),np.repeat(b[:1],3,axis=0),i,np.array([[1,0]],dtype=np.uint8))
    assert np.array_equal(static['Dobs'],static['R0']) and np.count_nonzero(static['Dself'])==0
    assert not np.allclose(v['Dobs'],v['R0']+v['Dself'])
    return {'status':'passed','hand_derived_future_means':expected,'static_frame0_Dobs_equals_R0':True,
            'static_frame0_Dself_zero':True,'non_additivity':True,'unselected_values_ignored':True}


def frozen_inputs():
    if sha(OLD/'summary.json')!=OLD_SHA:raise ValueError('Frozen historical summary changed')
    hashes=read(OLD/'output_hashes.json')
    for name in ('records.json','pair_metrics.csv'):
        if sha(OLD/name)!=hashes[name]:raise ValueError('Frozen historical file changed: '+name)
    manifest=read(ROOT/'annotations/user_background_20261130/manifest.json')
    if sha(ROOT/'annotations/user_background_20261130/manifest.json')!=MASK_SHA:raise ValueError('Mask manifest changed')
    return hashes,manifest


def historical_case_summary():
    hashes,manifest=frozen_inputs();tasks={(r['case_id'],r['view_index']):r for r in manifest['tasks']}
    primary={'historical_original_3','historical_recorded_additional_7','historical_initial_only_5'}
    selected=[r for r in csv_rows(OLD/'pair_metrics.csv') if r['campaign'] in primary and r['mask_version']=='user' and r['view_scope'] in SCOPES]
    grouped=collections.defaultdict(list)
    for r in selected:grouped[(r['case_id'],r['method'])].append(r)
    rows=[]
    for (case,method),records in sorted(grouped.items()):
        seeds=sorted({int(r['seed']) for r in records});row={'case_id':case,'method':method,'seed_count':len(seeds),'seeds':json.dumps(seeds),
            'generation':'historical default-backend generation with historical guidance masks',
            'evaluation':'exact user masks; equal camera means','source_group':records[0]['campaign']}
        for scope,prefix in [('external_0','view0'),('external_1','view1'),('both_external_equal','both_views')]:
            rr=[r for r in records if r['view_scope']==scope]
            if len(rr)!=len(seeds):raise ValueError('Historical case/seed scope missing/duplicated')
            for key,label in [('drift_mean','drift'),('pair_gap','pair_gap')]:row[prefix+'_'+label]=float(np.mean([float(r[key]) for r in rr]))
        for metric in ('drift','pair_gap'):
            if abs(row['both_views_'+metric]-.5*(row['view0_'+metric]+row['view1_'+metric]))>1e-15:raise ValueError('Equal-view case summary mismatch')
        for view in (0,1):
            task=tasks[(case,view)];row[f'view{view}_mask_origin']=task['mask_origin'];row[f'view{view}_mask_pixels']=task['selected_pixels']
        rows.append(row)
    if len(rows)!=45 or len({r['case_id'] for r in rows})!=15 or sum(r['seed_count'] for r in rows)!=75:raise ValueError('Expected15cases×3methods from75primarypairs')
    target=HERE/'historical_case_summary.csv'
    if target.exists():
        previous=read(HERE/'historical_case_summary_provenance.json')
        if sha(target)!=previous['csv_sha256']:raise ValueError('Existing case summary changed')
        return target
    write_csv(target,rows)
    provenance={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'cases':15,'rows':45,'primary_model_pairs':75,
        'source_summary_sha256':OLD_SHA,'source_pair_metrics_sha256':hashes['pair_metrics.csv'],'mask_manifest_sha256':MASK_SHA,
        'csv_sha256':sha(target),'script_sha256':sha(__file__),
        'aggregation':'Equal seeds within each case/method. Each camera score is pixel-normalized; both_views is their equal mean.',
        'scope':'Historical generation only; all numerical values rescored with exact user masks. Strict repeats, ablations and technical controls excluded.'}
    with (HERE/'historical_case_summary_provenance.json').open('x') as f:json.dump(provenance,f,indent=2);f.write('\n')
    return target


class Summary:
    def __init__(self,folder,audit_path):
        self.folder=folder.resolve();self.audit_path=audit_path.resolve();self.pins={};self.checks=0;self.frames=[];self.units=[];self.records=[];self.bridge=[]
    def check(self,ok,msg):
        self.checks+=1
        if not ok:raise ValueError(msg)
    def pin(self,path,expected=None):
        path=Path(path);key=str(path.resolve());actual=self.pins.get(key)
        if actual is None:actual=sha(path);self.pins[key]=actual
        if expected is not None:self.check(actual==expected,'SHA mismatch '+str(path))
        return actual
    def setup(self):
        frozen_inputs();self.pin(OLD/'summary.json',OLD_SHA);hashes=read(OLD/'output_hashes.json')
        self.pin(OLD/'records.json',hashes['records.json']);self.pin(OLD/'pair_metrics.csv',hashes['pair_metrics.csv'])
        self.old_records=read(OLD/'records.json');self.prior={(r['record_id'],r['view_scope']):r for r in csv_rows(OLD/'pair_metrics.csv') if r['mask_version']=='user'}
        self.pin(self.audit_path);audit=read(self.audit_path);self.audit=audit
        self.check(audit['status']=='passed' and not audit.get('problems'),'Passing independent native audit required')
        self.check(Path(audit['run_path']).resolve()==self.folder,'Audit belongs to selected run')
        self.pin(self.folder/'run.json',audit['run_sha256']);self.run=read(self.folder/'run.json')
        self.check(self.run['status']=='completed' and bool(self.run.get('finished_utc')),'Terminal completed run required')
        self.check(self.run['frozen_state_unchanged'] is True and self.run['sources_unchanged'] is True,'Final frozen state/source gates')
        self.check((audit['pairs'],audit['main_pairs'],audit['technical_controls'])==(20,18,2),'Audited20pair scope')
        self.check(self.run['checks']['m0_bridge']['passed'] and self.run['checks']['active_zero_pair']['passed'],'Native technical controls passed')
        manifest_path=ROOT/'annotations/user_background_20261130/manifest.json';self.pin(manifest_path,MASK_SHA);manifest=read(manifest_path)
        self.masks={}
        for task in manifest['tasks']:
            path=ROOT/task['mask_path'];self.pin(path,task['mask_sha256']);m=np.load(path,allow_pickle=False)
            self.check(m.dtype==np.uint8 and m.shape==(192,320) and np.isin(m,[0,1]).all() and int(m.sum())==task['selected_pixels'],'Exact user mask')
            self.masks[(task['case_id'],task['view_index'])]=m.astype(bool)
        self.audited_hashes={str(Path(k).resolve()):v for k,v in audit['input_hashes'].items()}
        self.check(tuple(self.run['config']['case_ids'])==CASES and self.run['config']['seeds']==[0,1],'Prespecified six units')

    def add(self,meta,path,expected):
        digest=self.pin(path,expected);meta.update(arrays_path=str(path.resolve()),arrays_sha256=digest)
        with np.load(path,allow_pickle=False) as z:
            a=z['generated_a'];b=z['generated_b'];initial=z['initial']
            if meta['generation']=='new':
                for view in (0,1):self.check(np.array_equal(z[f'mask{view}'].astype(bool),self.masks[(meta['case_id'],view)]),'New native exact mask')
        self.check(a.shape==b.shape==(3,5,3,192,320) and np.isfinite(a).all() and np.isfinite(b).all(),'Native5slot videos')
        oldmeta=next(r for r in self.old_records if r['campaign']=='strict_matrix' and r['case_id']==meta['case_id'] and r['seed']==meta['seed'] and r['method_label']=='M0')
        self.pin(ROOT/oldmeta['initial_cache_path'],oldmeta['initial_cache_sha256'])
        with np.load(ROOT/oldmeta['initial_cache_path'],allow_pickle=False) as z:self.check(np.array_equal(initial,z['initial']),'Same own-case initial')
        scores={f'external_{v}':per_view(a[v],b[v],initial[v],self.masks[(meta['case_id'],v)]) for v in (0,1)}
        scores['both_external_equal']={key:.5*(scores['external_0'][key]+scores['external_1'][key]) for key in METRICS}
        self.records.append(meta.copy())
        for scope,values in scores.items():
            common={k:meta[k] for k in ('record_id','case_id','seed','method','generation','guidance_views')};common['view_scope']=scope
            means={key:float(values[key][1:].mean()) for key in METRICS}
            self.units.append(dict(common,**means,static_generated_frame0_Dobs=means['R0'],static_generated_frame0_Dself=0.))
            for slot in range(5):
                self.frames.append(dict(common,slot=slot,included_in_future_summary=slot>0,
                    **{key:float(values[key][slot]) for key in METRICS}))
            if meta['generation']!='new':
                prior=self.prior[(meta['record_id'],scope)]
                for key,oldkey in [('Dobs_a','drift_a'),('Dobs_b','drift_b'),('Dobs','drift_mean'),('pair_gap','pair_gap')]:
                    delta=abs(means[key]-float(prior[oldkey]));self.bridge.append(delta);self.check(delta<=2e-12,'Old generation same-mask bridge')
            else:
                pair=meta['producer_metrics'];oldscope=pair['equal_view_mean']['future_mean'] if scope=='both_external_equal' else pair['per_view'][int(scope[-1])]['future_mean']
                for key,producer in [('Dobs_a','anchor_a'),('Dobs_b','anchor_b'),('Dobs','drift'),('pair_gap','pair_gap')]:
                    delta=abs(means[key]-oldscope[producer]);self.bridge.append(delta);self.check(delta<=2e-12,'New native producer metric bridge')

    def load_records(self):
        for pair_id in self.run['pairs']:
            folder=self.folder/pair_id;pair=read(folder/'pair.json')
            self.pin(folder/'pair.json',self.audited_hashes[str((folder/'pair.json').resolve())])
            self.check(pair['status']=='completed','Completed pair record')
            if pair['technical_control']:
                self.check(pair['method'] in ('M0_control','M2_zero_control'),'Only prespecified technical controls excluded');continue
            self.check(pair['method'] in METHODS[1:],'Scientific method identity')
            meta={'record_id':self.folder.name+'/'+pair_id,'case_id':pair['case_id'],'seed':pair['seed'],'method':pair['method'],
                  'generation':'new','guidance_views':'[0,1]','producer_metrics':pair['metrics'],'pair_path':str((folder/'pair.json').resolve())}
            self.check(self.audited_hashes[str((folder/'arrays.npz').resolve())]==pair['arrays_sha256'],'Audit-pair array binding')
            self.add(meta,folder/'arrays.npz',pair['arrays_sha256'])
        for old in self.old_records:
            if old['campaign']!='strict_matrix':continue
            method=OLD_METHOD[old['method_label']]
            meta={'record_id':old['record_id'],'case_id':old['case_id'],'seed':old['seed'],'method':method,
                  'generation':'reused_M0' if method=='M0' else 'old','guidance_views':'none' if method=='M0' else json.dumps([old['historical_selected_view']]),
                  'pair_path':old['pair_record']}
            self.add(meta,ROOT/old['arrays_path'],old['arrays_sha256'])
        counts=collections.Counter(r['generation'] for r in self.records)
        self.check(counts=={'new':18,'old':18,'reused_M0':6},'18new+18oldguided+6reusedM0 native records')
        expected={(c,s,m) for c in CASES for s in (0,1) for m in METHODS[1:]}
        for generation in ('new','old'):
            self.check({(r['case_id'],r['seed'],r['method']) for r in self.records if r['generation']==generation}==expected,'Exact scientific unit matrix '+generation)

    def aggregate(self):
        grouped=collections.defaultdict(list)
        for row in self.units:
            grouped[(row['generation'],row['method'],row['view_scope'])].append(row)
        agg=[]
        for (generation,method,scope),rows in grouped.items():
            cases=collections.defaultdict(list)
            for row in rows:cases[row['case_id']].append(row)
            agg.append(dict(generation=generation,method=method,view_scope=scope,cases=len(cases),case_seed_units=len(rows),
                **{k:float(np.mean([np.mean([r[k] for r in rr]) for rr in cases.values()])) for k in METRICS}))
        contrasts=[];joint=[]
        plans=[('new_method_vs_new_anchor','new','M2_full','new','B_anchor'),('new_method_vs_new_anchor','new','M2_quarter','new','B_anchor'),
               ('new_anchor_vs_reused_M0','new','B_anchor','reused_M0','M0')]
        plans += [('new_vs_old_same_user_masks','new',m,'old',m) for m in METHODS[1:]]
        for label,gen,method,refgen,refmethod in plans:
            for scope in SCOPES:
                current=grouped[(gen,method,scope)];baseline={(r['case_id'],r['seed']):r for r in grouped[(refgen,refmethod,scope)]}
                paired=[(r,baseline[(r['case_id'],r['seed'])]) for r in current]
                self.check(len(paired)==6,'Six matched comparison units')
                for r,b in paired:
                    common={'comparison':label,'generation':gen,'method':method,'reference_generation':refgen,'reference_method':refmethod,'view_scope':scope}
                    joint.append(dict(common,level='case_seed',case_id=r['case_id'],seed=r['seed'],
                        both_primary_metrics_better=r['Dobs']<b['Dobs'] and r['pair_gap']<b['pair_gap'],
                        drift_better=r['Dobs']<b['Dobs'],pair_gap_better=r['pair_gap']<b['pair_gap']))
                    for metric in METRICS:
                        contrasts.append(dict(common,level='case_seed',case_id=r['case_id'],seed=r['seed'],metric=metric,value=r[metric],reference=b[metric],delta=r[metric]-b[metric],percent_change=change(r[metric],b[metric])))
                joint.append(dict(common,level='six_unit_count',case_seed_units=6,cases=3,
                    both_primary_metrics_better=sum(r['Dobs']<b['Dobs'] and r['pair_gap']<b['pair_gap'] for r,b in paired),
                    drift_better=sum(r['Dobs']<b['Dobs'] for r,b in paired),pair_gap_better=sum(r['pair_gap']<b['pair_gap'] for r,b in paired),
                    both_primary_metrics_worse=sum(r['Dobs']>b['Dobs'] and r['pair_gap']>b['pair_gap'] for r,b in paired)))
                for metric in METRICS:
                    value=float(np.mean([r[metric] for r,b in paired]));reference=float(np.mean([b[metric] for r,b in paired]))
                    contrasts.append(dict(common,level='six_unit_mean',metric=metric,value=value,reference=reference,delta=value-reference,percent_change=change(value,reference),
                        cases=3,case_seed_units=6,units_better=sum(r[metric]<b[metric] for r,b in paired),units_equal=sum(r[metric]==b[metric] for r,b in paired),units_worse=sum(r[metric]>b[metric] for r,b in paired)))
        return agg,contrasts,joint

    def finish(self):
        agg,contrasts,joint=self.aggregate()
        for path,digest in self.pins.items():self.check(sha(path)==digest,'Input content unchanged '+path)
        self.check(not OUT.exists() or not any(OUT.iterdir()),'Never overwrite completed new-generation analysis')
        OUT.mkdir(exist_ok=True)
        summary={'status':'passed','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'checks':self.checks,
            'run_path':str(self.folder),'run_sha256':self.pins[str((self.folder/'run.json').resolve())],
            'independent_native_audit_path':str(self.audit_path),'independent_native_audit_sha256':self.pins[str(self.audit_path)],
            'source_rescoring_summary_sha256':OLD_SHA,'mask_manifest_sha256':MASK_SHA,'script_sha256':sha(__file__),
            'new_main_pairs':18,'excluded_technical_pairs':2,'reused_old_M0_pairs':6,'old_guided_comparator_pairs':18,
            'unique_case_seed_units':6,'development_case_windows':3,'native_records':42,'per_unit_rows':len(self.units),'per_frame_rows':len(self.frames),
            'aggregates':agg,'aggregate_contrasts':[r for r in contrasts if r['level']=='six_unit_mean'],
            'both_metrics_counts':[r for r in joint if r['level']=='six_unit_count'],'producer_and_frozen_score_bridge_max_abs':max(self.bridge),
            'formula_fixture':formula_fixture(),'input_hashes':self.pins,'inputs_unchanged':True,
            'M0_reuse_disclosure':'All six strict historical M0 pairs are reused, not newly generated. New M0 technical control reproduces exactly only the prespecified899start8/seed0 bridge unit; this is not six fresh M0 replications.',
            'guidance_scope_change':'Old guided outputs used one historical selected camera and small historical mask. New guided outputs use both external cameras and exact larger user masks. This changes region support and number of guided views together.',
            'primary_metrics':['Dobs','pair_gap'],'metric_definitions':{'Dobs':'Future RGB L1 to own observed initial; same user masks for old and new outputs.',
                'pair_gap':'Future RGB L1 between branches.','R0':'Generated frame0 RGB L1 to own observed initial.',
                'Dself':'Future RGB L1 to own generated frame0.'},
            'aggregation':'Each camera normalized by its own selected RGBpixel count; equal mean of two camera means. Six units=three windows×two seeds; equal seeds then equal cases.',
            'limitations':['All results are development and descriptive; no independent physical-scene or confidence claim.',
                'The same human masks score old and new output; the generation scope changes both mask support and one-to-two guided cameras.',
                'Technical M0/activezero controls excluded from scientific averages; oldM0 baseline reused with one native bridge.',
                'R0,Dobs,Dself are distinct absolute differences, not additive components; do not subtractR0 as a corrected metric.',
                'Repeating generatedframe0 hasDobs=R0,Dself=0 and does not validate action-following.',
                'No held-action ground truth or action-accuracy claim.'],'gpu_calls_by_summary':0,'new_model_calls_by_summary':0}
        write_csv(OUT/'per_unit.csv',self.units);write_csv(OUT/'per_frame.csv',self.frames);write_csv(OUT/'aggregates.csv',agg)
        write_csv(OUT/'contrasts.csv',contrasts);write_csv(OUT/'both_metrics_counts.csv',joint)
        for name,value in [('records.json',self.records),('summary.json',summary)]:
            with (OUT/name).open('x') as f:json.dump(value,f,indent=2);f.write('\n')
        # Compute the mapping BEFORE opening the checksum index; no self entry.
        output_hashes={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()}
        with (OUT/'output_hashes.json').open('x') as f:json.dump(output_hashes,f,indent=2);f.write('\n')
        print(json.dumps({k:summary[k] for k in ('status','checks','new_main_pairs','reused_old_M0_pairs','native_records','producer_and_frozen_score_bridge_max_abs')},indent=2))
        print('summary_sha256',sha(OUT/'summary.json'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case-summary-only',action='store_true');parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--run',type=Path);parser.add_argument('--audit',type=Path,default=HERE/'independent_new_generation_verification.json')
    args=parser.parse_args()
    if args.self_test:print(json.dumps(formula_fixture(),indent=2));return
    if args.case_summary_only:
        target=historical_case_summary();print(str(target));print('sha256',sha(target));return
    if args.run is None:parser.error('--run is required after a passing native audit')
    summary=Summary(args.run,args.audit);summary.setup();summary.load_records();summary.finish()


if __name__=='__main__':main()
