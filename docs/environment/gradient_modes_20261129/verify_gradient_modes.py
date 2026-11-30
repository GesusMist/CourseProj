#!/usr/bin/env python3
"""Independent CPU artifact audit for saved-gradient fixed-state response study.

No project imports, model construction, inference, decoder, or GPU calls. Native
bytes, bounded BF16 updates, unclamped-pixel losses and derived joint responses
are reconstructed independently. Numerical tolerances apply only to scalar
reductions; every claimed native equality remains an exact-byte comparison.
"""
from pathlib import Path
import argparse,datetime,hashlib,json,math,tarfile
import numpy as np
import torch
torch.set_num_threads(1)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def native(value):return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
def array(value):return value.detach().cpu().double().numpy()
def norm(value):return float(np.linalg.norm(np.asarray(value).ravel()))
def rms(value):return float(np.sqrt(np.mean(np.asarray(value)**2)))
def fingerprint(value):return hashlib.sha256(str(value.shape).encode()+str(value.dtype).encode()+native(value)).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()

class Audit:
    def __init__(self):self.checks=[];self.problems=[];self.loaded={};self.fingerprints={};self.tensor_count=0
    def check(self,condition,label):
        self.checks.append(label)
        if not bool(condition):self.problems.append(label)
    def close(self,actual,expected,label,rtol=1e-10,atol=1e-15):
        if expected is None:self.check(actual is None,label)
        else:self.check(actual is not None and math.isfinite(float(actual)) and math.isfinite(float(expected)) and math.isclose(float(actual),float(expected),rel_tol=rtol,abs_tol=atol),label)
    def exact(self,actual,expected,label):
        self.check(actual.shape==expected.shape and actual.dtype==expected.dtype and native(actual)==native(expected),label)
    def load(self,directory,meta,label):
        directory=Path(directory).resolve();path=directory/meta['path']
        self.check(path.parent==directory and path.suffix=='.pt','safe direct artifact '+label)
        if path.parent!=directory or path.suffix!='.pt':raise ValueError('Unsafe tensor artifact')
        self.check(sha(path)==meta['sha256'],'artifact SHA '+label)
        values=torch.load(path,map_location='cpu',weights_only=True)
        self.check(isinstance(values,dict) and set(values)==set(meta['tensors']),'tensor inventory '+label)
        for name,t in values.items():
            expected=meta['tensors'][name]
            self.check(isinstance(t,torch.Tensor),'tensor type '+label+'/'+name)
            self.check(list(t.shape)==expected['shape'] and str(t.dtype)==expected['dtype'] and t.numel()==expected['elements'],'tensor contract '+label+'/'+name)
            self.check(np.isfinite(array(t)).all(),'finite '+label+'/'+name)
            self.check(fingerprint(t)==expected['sha256'],'native tensor SHA '+label+'/'+name)
            if 'rms' in expected:self.close(rms(array(t)),expected['rms'],'tensor RMS '+label+'/'+name)
        self.loaded[str(path)]=values;self.fingerprints[str(path)]=meta['sha256'];self.tensor_count+=len(values)
        return values
    def comparison(self,first,second,reported,label):
        self.check(first.shape==second.shape,'comparison shape '+label)
        x,y=array(first),array(second);d=y-x;n=norm(x)
        values={'exact_equal':first.dtype==second.dtype and native(first)==native(second),'max_abs':float(np.max(np.abs(d))),'rms_difference':rms(d),'relative_l2':norm(d)/n if n else None,'fraction_different':float(np.mean(x!=y))}
        for key,value in values.items():self.close(reported[key],value,label+'/'+key)
        return values


def collect_artifacts(obj,result):
    if isinstance(obj,dict):
        if {'path','sha256','tensors'}<=set(obj):
            if obj['path'] in result and result[obj['path']]!=obj:raise ValueError('Conflicting artifact metadata '+obj['path'])
            result[obj['path']]=obj
        for value in obj.values():collect_artifacts(value,result)
    elif isinstance(obj,list):
        for value in obj:collect_artifacts(value,result)


def pixel_energies(videos,initial,mask):
    """Raw float01 decode range is deliberately not clamped; slot zero excluded."""
    x,y=[array(v) if isinstance(v,torch.Tensor) else np.asarray(v,dtype=np.float64) for v in videos]
    initial=np.asarray(initial,dtype=np.float64);mask=np.asarray(mask,dtype=bool)
    if x.shape!=y.shape or x.shape!=(5,3,192,320) or initial.shape!=(3,192,320) or mask.shape!=(192,320) or not mask.any():raise ValueError('Unexpected native image/mask shape')
    denom=4*3*int(mask.sum())
    a=float(np.sum(np.abs(x[1:5]-initial)*mask)/denom)
    b=float(np.sum(np.abs(y[1:5]-initial)*mask)/denom)
    anchor=.5*(a+b);pair=float(np.sum(np.abs(x[1:5]-y[1:5])*mask)/denom)
    return {'anchor_a':a,'anchor_b':b,'anchor':anchor,'pair':pair,'total':anchor+pair}


def bounded_update_check(audit,sample,gradient,updated,delta,record,step_size,trust_ratio,label):
    """Independent native update reconstruction using checked recorded FP32 RMS.

    The GPU RMS scalar is compared with a CPU FP64 reduction, then used to replay
    the elementwise arithmetic exactly. Its reduction order can differ on CPU.
    """
    audit.check(sample.dtype==torch.bfloat16 and gradient.dtype==torch.float32 and updated.dtype==sample.dtype and delta.dtype==torch.float32,'native correction dtype '+label)
    audit.check(sample.shape==gradient.shape==updated.shape==delta.shape,'correction shapes '+label)
    audit.exact(delta,updated.float()-sample.float(),'realized delta bytes '+label)
    gnorm,zrms=rms(array(gradient)),rms(array(sample))
    audit.close(record['gradient_rms'],gnorm,'gradient RMS '+label,rtol=1e-5)
    audit.close(record['latent_rms'],zrms,'latent RMS '+label,rtol=1e-5)
    bound=trust_ratio*max(record['latent_rms'],.1)
    audit.close(record['trust_bound'],bound,'trust bound '+label)
    active=record['gradient_rms']>1e-12 and step_size>0 and trust_ratio>0
    requested=min(step_size,trust_ratio)*max(record['latent_rms'],.1) if active else 0.
    audit.close(record['requested_delta_rms'],requested,'requested step RMS '+label)
    audit.check(record['gradient_nonzero']==(record['gradient_rms']>1e-12),'gradient nonzero flag '+label)
    backoffs=record['backoffs'];audit.check(type(backoffs) is int and 0<=backoffs<=16,'backoff count '+label)
    expected=sample;threshold=bound*(1+1e-6)
    if active:
        proposal=-gradient.float()*(requested/record['gradient_rms'])
        for j in range(min(backoffs+1,16)):
            candidate=(sample.float()+proposal).to(sample.dtype);actualrms=rms(array(candidate.float()-sample.float()))
            if j<backoffs:audit.check(actualrms>=threshold*(1-2e-6),'earlier backoff rejected '+label+'/'+str(j))
            else:expected=candidate;audit.check(actualrms<=threshold*(1+2e-6),'accepted trust bound '+label)
            proposal*=.5
    audit.exact(updated,expected,'bounded update exact bytes '+label)
    realized=rms(array(delta));changed=float(np.mean(array(updated)!=array(sample)))
    audit.close(record['realized_delta_rms'],realized,'realized RMS '+label,rtol=1e-5)
    audit.close(record['fraction_latents_changed'],changed,'changed latent fraction '+label,rtol=1e-5)
    audit.check(realized<=bound*(1+3e-6),'realized native trust region '+label)
    status='applied' if realized>0 else 'skipped';audit.check(record['status']==status,'correction status '+label)
    if not active:audit.check(record.get('reason')=='zero_gradient_or_strength','zero gradient/strength reason '+label)
    elif backoffs==16:audit.check(record.get('reason')=='quantized_trust_region_failed','failed trust backoff reason '+label)
    elif not realized:audit.check(record.get('reason')=='quantized_to_zero','quantized-zero reason '+label)
    return {'gradient_rms_float64':gnorm,'latent_rms_float64':zrms,'realized_delta_rms_float64':realized,'fraction_latents_changed':changed,'native_updated_bytes_reconstructed':native(updated)==native(expected)}


def loss_record_check(audit,reported,before,after,label):
    out={}
    for key in ('anchor_a','anchor_b','anchor','pair','total'):
        row=reported[key]
        audit.close(row['before'],before[key],'before loss '+label+'/'+key,rtol=1e-6,atol=1e-8)
        audit.close(row['after'],after[key],'after loss '+label+'/'+key,rtol=1e-6,atol=1e-8)
        audit.close(row['actual_change'],row['after']-row['before'],'recorded change '+label+'/'+key)
        out[key]={'before_float64':before[key],'after_float64':after[key],'change_float64':after[key]-before[key],'recorded_change_float32':row['actual_change'],'relative_change_float64':(after[key]/before[key]-1) if before[key] else None}
    return out


def self_test():
    a=Audit();initial=np.zeros((3,192,320),dtype=np.float32);mask=np.zeros((192,320),dtype=bool);mask[0,0]=True
    x=np.zeros((5,3,192,320));y=x.copy();x[0]=999.;x[1:,:,0,0]=2.
    e=pixel_energies([x,y],initial,mask)
    for k,v in {'anchor_a':2.,'anchor_b':0.,'anchor':1.,'pair':2.,'total':3.}.items():a.close(e[k],v,'unclamped slot0-excluded fixture '+k)
    sample=torch.ones(4,dtype=torch.bfloat16);g=torch.ones(4,dtype=torch.float32);updated=sample.clone();delta=torch.zeros(4)
    record={'gradient_rms':1.,'latent_rms':1.,'requested_delta_rms':.00025,'realized_delta_rms':0.,'trust_bound':.001,'backoffs':0,'status':'skipped','fraction_latents_changed':0.,'gradient_nonzero':True,'reason':'quantized_to_zero'}
    bounded_update_check(a,sample,g,updated,delta,record,.00025,.001,'BF16 quantized zero')
    assert not a.problems,a.problems
    return {'status':'passed','kind':'synthetic_auditor_self_test_only','checks':len(a.checks),'model_evidence':False}


def projections(delta,full,mode,objective):
    d=array(delta)
    values={'anchor':float(np.sum(array(full['anchor'])*d)),
            'pair':float(np.sum(array(full['pair'])*d)),
            'total_from_combined_gradient':float(np.sum(array(full['combined'])*d)),
            'used_gradient_objective':float(np.sum(array(mode[objective])*d))}
    values['total_from_separate_gradients']=values['anchor']+values['pair']
    return values


def audit_run(directory):
    run=Path(directory).resolve();record=json.loads((run/'run.json').read_text())
    if record.get('status')!='completed':raise ValueError('Full arithmetic audit requires completed run: '+str(record.get('status')))
    if not record.get('finished_utc') or record.get('frozen_state_unchanged') is not True or record.get('sources_unchanged') is not True:raise ValueError('Final posthash/source checkpoint is not complete')
    a=Audit();manifest=json.loads((run/'source_manifest.json').read_text());spec=json.loads((run/'input_manifest.json').read_text());config=record['config']
    a.check(manifest==record['source_manifest'],'source manifest consistency');a.check(spec==record['specification'],'input manifest consistency')
    a.check(json.loads((run/'summary.json').read_text())==record,'final summary record exact')
    with tarfile.open(run/'source_snapshot.tar.gz','r:gz') as tf:
        members=tf.getmembers();names=[m.name for m in members]
        a.check(all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members),'source archive safe regular files')
        a.check(len(names)==len(set(names)) and set(names)==set(manifest),'source archive exact inventory')
        archived={name:tf.extractfile(name).read() for name in names}
    for name,digest in manifest.items():a.check(hashlib.sha256(archived[name]).hexdigest()==digest,'archived source '+name)
    h=hashlib.sha256()
    for prefix in ('src/','scripts/'):
        for name in sorted(x for x in archived if x.startswith(prefix) and x.endswith('.py')):h.update(name.encode());h.update(archived[name])
    a.check(h.hexdigest()==record['launch_source_digest'],'full launched source digest')
    configs=[x for x in manifest if x.startswith('configs/') and x.endswith('.yaml')]
    a.check(len(configs)==1 and manifest[configs[0]]==record['launch_config_sha256'],'launch configuration digest')
    a.check(manifest[config['protocol_path']]==config['protocol_sha256']==spec['protocol_sha256'],'archived prespecified protocol digest')
    identifier=hashlib.sha256(json.dumps({'config':config,'sources':manifest,'inputs':spec['inputs_sha256']},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:20]
    a.check(run.name==record['run_id']=='gradient_modes_20261129_'+identifier,'derived run identity')
    settings={'active_phase':2,'split':'dev','budget_policy':'gradient_modes_20261129','case_id':'official_899_start8','seed':0,'step':30,'network_precision':'native_bfloat16','gradient_modes':['exact_current_step','stop_gradient_denoiser'],'objectives':['anchor','combined'],'step_sizes':[.001,.00025],'trust_ratio':.001,'numerical_mode':'strict_deterministic','cublas_workspace_config':':4096:8','new_backward_calls':0}
    for key,value in settings.items():a.check(config[key]==value,'prespecified configuration '+key)
    a.check(record['holdout_consumed'] is False and record['inference_updates_applied']==record['solver_advances']==record['observation_encodings']==record['noise_draws']==0,'no holdout, solver, encoding or noise sampling')
    a.check(spec['solver_advances']==spec['inference_updates_applied']==0,'planned clone-only scope')
    a.check(record['sources_unchanged'] is True and record['frozen_state_unchanged'] is True,'reported unchanged source and weights')
    a.check(record['frozen_state_before_sha256']==record['frozen_state_after_sha256'],'before/after frozen-weight digest')
    reference_dir=Path(spec['reference_precision']).resolve();reference=json.loads((reference_dir/'run.json').read_text())
    a.check(sha(reference_dir/'run.json')==spec['reference_precision_run_sha256']==config['reference_precision_run_sha256']=='6d897f32b2a5df9c17ea6289bd608f054c417fae69975de84df60a21345dd2c5','pinned precision run identity')
    a.check(reference['status']=='completed' and reference['sources_unchanged'] and reference['frozen_state_unchanged'],'completed reference flags')
    a.check(record['frozen_state_before_sha256']==reference['frozen_state_after_sha256'],'same reference frozen weights')
    for name,digest in reference['source_manifest'].items():
        if name.startswith('src/') and name.endswith('.py'):a.check(manifest[name]==digest,'unchanged prior numerical source '+name)
    a.check(record['numerical_backend']==reference['numerical_backend'],'same precision-reference numerical backend')
    backend=record['numerical_backend'];a.check(backend['deterministic_algorithms'] and backend['cudnn_deterministic'] and not backend['cudnn_benchmark'] and backend['cublas_workspace_config']==':4096:8','strict numerical flags')
    a.check(record['prediction_type']=='v_prediction' and record['sigma']==reference['sigma']==spec['fixed_state_source']['sigma'],'same Euler prediction type and sigma')
    sigma=record['sigma'];coef_a=1/(1+sigma*sigma);coef_b=-sigma/math.sqrt(1+sigma*sigma)
    for value,expected in zip(record['euler_clean_coefficients'],(coef_a,coef_b)):a.close(value,expected,'Euler coefficient')
    a.check(len(record['fixed_scheduler_restore'])==2,'two restored schedulers')
    for state in record['fixed_scheduler_restore']:a.check(state['begin_index']==state['step_index']==30 and state['solver_advances']==0 and state['sigma']==sigma,'fixed scheduler restoration without advance')
    a.check(sha(run/'observed_inputs.npz')==record['observed_inputs_sha256'],'observed-input file digest')
    original_input=Path(spec['inputs'])/'inputs.npz';a.check(sha(original_input)==spec['inputs_sha256']==reference['specification']['inputs_sha256'],'original cached input digest')
    with np.load(run/'observed_inputs.npz',allow_pickle=False) as f,np.load(original_input,allow_pickle=False) as origin:
        observed={k:f[k].copy() for k in f.files}
        a.check(set(observed)=={'initial','condition_latents','history_latents','raw_noise','mask','replay_requested_poses','hold_requested_poses','replay_effective_poses','hold_effective_poses'},'initial-only guidance input inventory')
        for key,value in observed.items():a.check(value.shape==origin[key].shape and value.dtype==origin[key].dtype and np.array_equal(value,origin[key]),'exact cached observation '+key)
    strict_dir=Path(spec['reference_strict']);a.check(sha(strict_dir/'run.json')==spec['reference_strict_run_sha256']==config['reference_strict_run_sha256'],'pinned strict reference run')
    a.check(sha(Path(spec['reference'])/'run.json')==spec['reference_run_sha256'],'pinned historical baseline run')
    source=spec['fixed_state_source'];a.check(sha(source['path'])==source['sha256']=='3828f3d2e751e4a954d520b0332feaa85bb6c244b39f5b3500b95073da00c54a','original fixed state file digest')
    a.check(sha(Path(source['run'])/'run.json')==source['run_sha256'],'original fixed-state run digest')
    original_fixed=a.load(Path(source['path']).parent,{'path':Path(source['path']).name,'sha256':source['sha256'],'tensors':source['tensor_manifest']},'original/fixed_state')
    reference_artifacts={};collect_artifacts(reference,reference_artifacts);pinned=spec['reference_precision_artifact_sha256'];reference_values={}
    expected_reference={reference['state_snapshot']['path']}
    for branch in ('0','1'):
        expected_reference|={reference['branches'][branch]['denoiser'][obj]['artifact']['path'] for obj in ('anchor','pair','combined')}
        expected_reference|={reference['branches'][branch]['responses'][obj]['artifact']['path'] for obj in ('anchor','combined')}
    a.check(set(pinned)==expected_reference and len(pinned)==11,'all11 prespecified reference artifacts pinned')
    for name,digest in pinned.items():
        a.check(reference_artifacts[name]['sha256']==digest,'pinned reference tensor file '+name)
        reference_values[name]=a.load(reference_dir,reference_artifacts[name],'precision/'+name)
    metas=[record['state_snapshot']]+[b['saved_gradient_artifact'] for b in record['branches'].values()]+[p['artifact'] for p in record['probes']]
    a.check(len(metas)==19 and len({m['path'] for m in metas})==19 and {m['path'] for m in metas}=={p.name for p in run.glob('*.pt')},'all19 new tensor artifact files registered exactly')
    loaded={meta['path']:a.load(run,meta,meta['path']) for meta in metas}
    fixed=loaded[record['state_snapshot']['path']];ref_fixed=reference_values[reference['state_snapshot']['path']]
    a.check(set(fixed)==set(original_fixed)==set(ref_fixed),'fixed-state tensor inventory')
    for key,value in fixed.items():
        a.exact(value,original_fixed[key],'fresh original fixed-state bytes '+key);a.exact(value,ref_fixed[key],'fresh precision fixed-state bytes '+key)
        a.comparison(ref_fixed[key],value,record['forward_vs_precision_reference'][key],'precision identity metadata '+key)
        a.comparison(original_fixed[key],value,record['forward_vs_original_fixed_state'][key],'original identity metadata '+key)
    view=spec['selected_view'];a.check(view==1,'original external view1')
    initial=observed['initial'][view];mask=observed['mask'];videos=[fixed[f'branch{b}_decoded_view{view}'] for b in (0,1)];before=pixel_energies(videos,initial,mask)
    for key,value in before.items():a.close(record['before_losses'][key],value,'baseline pixel loss '+key,rtol=1e-6,atol=1e-8)
    def states_checked(states,label):
        a.check(set(states)=={'0','1'},'two state checks '+label)
        for state in states.values():a.check(state['current_latent_unchanged'] is True and state['scheduler_step_index']==30 and state['sigma']==sigma,'original state unchanged '+label)
    gradients={};geometry={}
    a.check(set(record['branches'])=={'0','1'},'two branches')
    for bs,branch in record['branches'].items():
        b=int(bs);stored=loaded[branch['saved_gradient_artifact']['path']];expected_names=set();gradients[b]={'exact_current_step':{},'stop_gradient_denoiser':{}};geometry[bs]={}
        a.check(set(branch['reference_gradient_artifacts'])=={'anchor','pair','combined'},'three saved gradient objectives '+bs)
        for obj in ('anchor','pair','combined'):
            entry=reference['branches'][bs]['denoiser'][obj]['artifact'];a.check(branch['reference_gradient_artifacts'][obj]==entry,'reference gradient metadata exact '+bs+obj)
            terms=reference_values[entry['path']]
            for name,tensor in terms.items():expected_names.add(obj+'_'+name);a.exact(stored[obj+'_'+name],tensor,'reused gradient bytes '+bs+obj+name)
            g=stored[obj+'_clean_gradient'];direct=stored[obj+'_direct_gradient'];model=stored[obj+'_model_gradient'];full=stored[obj+'_latent_gradient']
            a.check(g.dtype==torch.float32 and direct.dtype==model.dtype==torch.bfloat16 and full.dtype==torch.float32,'gradient dtype contract '+bs+obj)
            a.exact((coef_a*g).to(torch.bfloat16),direct,'BF16 direct contribution '+bs+obj)
            a.exact((direct+model).float(),full,'native BF16 full-gradient sum '+bs+obj)
            a.exact(stored[obj+'_model_output'],fixed[f'branch{b}_model_output'],'saved derivative model output identity '+bs+obj)
            gradients[b]['exact_current_step'][obj]=full;gradients[b]['stop_gradient_denoiser'][obj]=direct.float()
            if obj in ('anchor','combined'):
                x,y=array(full).ravel(),array(direct).ravel();both=(x!=0)&(y!=0);nx,ny=norm(x),norm(y)
                values={'anchor_l2':nx,'pair_l2':ny,'cosine':float(np.dot(x,y))/(nx*ny) if nx and ny else None,'opposite_sign_fraction_all':float(np.mean(x*y<0)),'opposite_sign_fraction_joint_nonzero':float(np.mean(x[both]*y[both]<0)) if both.any() else None,'joint_nonzero_fraction':float(np.mean(both))}
                for key,value in values.items():a.close(branch['mode_geometry'][obj][key],value,'mode geometry '+bs+obj+'/'+key)
                geometry[bs][obj]={'full_gradient_l2':values['anchor_l2'],'direct_gradient_l2':values['pair_l2'],**{k:v for k,v in values.items() if k not in ('anchor_l2','pair_l2')}}
        a.check(set(stored)==expected_names,'saved gradient tensor inventory '+bs)
        a.check(branch['stop_mode_reconstructs_saved_direct_exact'] is True and branch['full_mode_reconstructs_native_sum_exact'] is True,'mode identity flags '+bs);states_checked(branch['state_checks'],'gradient branch'+bs)
    order=[(b,obj,mode,step) for b in (0,1) for obj in ('anchor','combined') for mode in ('exact_current_step','stop_gradient_denoiser') for step in (.001,.00025)]
    actual_order=[(p['branch'],p['objective'],p['gradient_mode'],p['step_size']) for p in record['probes']]
    a.check(actual_order==order,'all16 prespecified probes in exact order')
    a.check(len({p['probe_id'] for p in record['probes']})==16,'unique probe identifiers')
    stages=record['completed_stages'];gate=stages.index('fresh_forward_identity_gate_passed');derivative_gate=stages.index('saved_derivative_identity_gate_passed');a.check(gate<derivative_gate,'forward identity precedes saved-gradient use')
    output={'run_id':run.name,'run_sha256':sha(run/'run.json'),'created_utc':utc(),'scope':'one development case/seed/step; saved-gradient native clone responses; no final rollout','baseline_losses_float64':before,'mode_geometry_float64':geometry,'probes':[],'paired_responses':[],'execution_context':{'host':record['host'],'job_id':record['slurm_job_id'],'reference_host':reference['host'],'backend':backend},'notes':['Approximate direct path is a different direction, not a higher-precision ground-truth gradient.','FP64 bookkeeping does not undo native BF16 quantization.','Mixed first-order family used_gradient_objective always projects the actually used mode direction.','Joint pair losses recomputed directly from both updated videos; never summed from single-branch losses.']}
    cpu_directory=Path(__file__).resolve().parent
    cpu_path=cpu_directory/'saved_gradient_geometry.json';cpu_reference=json.loads(cpu_path.read_text())
    audit_plan=json.loads((cpu_directory/'independent_audit_plan.json').read_text())
    a.check(sha(cpu_path)==audit_plan['cpu_prediction_reference']['geometry_json_sha256'],'prespecified CPU geometry report digest')
    a.check(cpu_reference['status']=='passed' and cpu_reference['native_run_sha256']==spec['reference_precision_run_sha256'] and cpu_reference['inputs_unchanged'],'CPU reference scope and source')
    a.check(cpu_reference['stored_tensors']['sha256']==audit_plan['cpu_prediction_reference']['tensor_file_sha256'],'prespecified CPU prediction tensor digest')
    cpu_values=a.load(cpu_directory,cpu_reference['stored_tensors'],'CPU-only step predictions')
    output['cpu_prediction_reference']={'geometry_sha256':sha(cpu_path),'tensor_sha256':cpu_reference['stored_tensors']['sha256'],'comparisons':[],'interpretation':'CPU/GPU reduction-order comparisons are reported; bounded updates are independently replayed using checked actual GPU RMS scalars.'}
    probe_data={};probe_by_id={};bridges=0
    for p in record['probes']:
        ident=p['probe_id'];b=p['branch'];obj=p['objective'];mode=p['gradient_mode'];step=p['step_size'];r=p['response'];values=loaded[p['artifact']['path']]
        expected_id=f'b{b}_{obj}_{mode}_s'+format(step,'.5f').replace('.','p');a.check(ident==expected_id,'deterministic probe id '+ident)
        a.check(p['trust_ratio']==.001 and p['active_objective']==('anchor' if obj=='anchor' else 'total'),'probe objective/strength contract '+ident)
        a.check(set(values)=={'original_latent','other_branch_decoded_view1','updated_latent','realized_delta_fp32','model_output','clean','decoded_view1'},'probe tensor inventory '+ident)
        sample=fixed[f'branch{b}_current_latent'];full=gradients[b]['exact_current_step'];mode_grad=gradients[b][mode];gradient=mode_grad[obj]
        a.exact(values['original_latent'],sample,'original clone source bytes '+ident)
        a.exact(values['other_branch_decoded_view1'],videos[1-b],'other branch remains original '+ident)
        a.exact(coef_a*values['updated_latent'].float()+coef_b*values['model_output'].float(),values['clean'],'Euler updated clean estimate '+ident)
        correction=bounded_update_check(a,sample,gradient,values['updated_latent'],values['realized_delta_fp32'],r['correction'],step,.001,ident)
        cpu_mode='full_computed' if mode=='exact_current_step' else 'direct_nativecast'
        cpu_prefix=f'b{b}_{obj}_{cpu_mode}_step'+str(step).replace('.','p')
        cpu_comparison={}
        for key,suffix in [('updated_latent','updated_bf16'),('realized_delta_fp32','delta_fp32')]:
            old=cpu_values[cpu_prefix+'_'+suffix];new=values[key];difference=array(new)-array(old)
            cpu_comparison[key]={'exact_native_equal':old.dtype==new.dtype and old.shape==new.shape and native(old)==native(new),'max_abs':float(np.max(np.abs(difference))),'rms_difference':rms(difference),'fraction_different':float(np.mean(array(old)!=array(new)))}
        output['cpu_prediction_reference']['comparisons'].append({'probe_id':ident,**cpu_comparison})
        if r['correction']['realized_delta_rms']==0:
            a.exact(values['model_output'],fixed[f'branch{b}_model_output'],'zero correction forward identity '+ident);a.exact(values['decoded_view1'],videos[b],'zero correction decode identity '+ident)
        fixed_others=list(videos);fixed_others[b]=values['decoded_view1'];after=pixel_energies(fixed_others,initial,mask)
        loss=loss_record_check(a,r['losses'],before,after,ident)
        untouched='anchor_b' if b==0 else 'anchor_a';a.close(after[untouched],before[untouched],'unchanged other-branch anchor energy '+ident)
        full_predictions=projections(values['realized_delta_fp32'],full,mode_grad,obj)
        mode_predictions=projections(values['realized_delta_fp32'],mode_grad,mode_grad,obj)
        for field,found in [('first_order_predicted_changes',full_predictions),('mode_first_order_predicted_changes',mode_predictions)]:
            supplied=r[field] if field=='first_order_predicted_changes' else p[field]
            a.check(set(supplied)==set(found),'projection inventory '+ident+'/'+field)
            for key,value in found.items():a.close(supplied[key],value,'first-order dot '+ident+'/'+field+'/'+key)
        a.check(r['objective']==obj and r['original_latent_unchanged'] is True and r['sampler_update_applied'] is False and r['other_branch_policy']=='original decoded snapshot held fixed','clone-only response flags '+ident)
        states_checked(r['state_checks'],ident);a.check(stages.index(ident+'_saved')>derivative_gate,'probe after identity gates '+ident)
        if mode=='exact_current_step' and step==.001:
            bridges+=1;old=reference['branches'][str(b)]['responses'][obj];old_values=reference_values[old['artifact']['path']]
            a.check(r=={k:v for k,v in old.items() if k!='artifact'},'prior full-strength response record exact '+ident)
            a.check(set(values)==set(old_values),'prior response keys exact '+ident)
            bridge=p['reference_precision_bridge'];a.check(bridge['scientific_record_exact'] is True and bridge['native_tensors_exact'] is True and bridge['numeric_tolerance']==0,'strict precision bridge flags '+ident)
            a.check(bridge['record_fields_compared']==sorted(k for k in old if k!='artifact'),'bridge compared record fields '+ident)
            for key,value in values.items():a.exact(value,old_values[key],'prior full-strength response tensor exact '+ident+'/'+key);a.comparison(old_values[key],value,bridge['tensor_comparisons'][key],'precision bridge metadata '+ident+'/'+key)
            a.check(stages.index(ident+'_precision_bridge_passed')>stages.index(ident+'_saved'),'precision bridge chronology '+ident)
        else:a.check('reference_precision_bridge' not in p,'no unsupported precision bridge '+ident)
        probe_data[ident]=values;probe_by_id[ident]=p
        output['probes'].append({'probe_id':ident,'branch':b,'objective':obj,'gradient_mode':mode,'step_size':step,'losses':loss,'correction':correction,'full_reference_projection':full_predictions,'mode_projection':mode_predictions,'active_objective_change_float64':after[p['active_objective']]-before[p['active_objective']],'precision_bridge':mode=='exact_current_step' and step==.001})
    a.check(bridges==4,'all4 previous full-strength precision probes bridged')
    output['realized_step_mode_comparisons']=[]
    for b in (0,1):
        for obj in ('anchor','combined'):
            for step in (.001,.00025):
                ids=[f'b{b}_{obj}_{mode}_s'+format(step,'.5f').replace('.','p') for mode in ('exact_current_step','stop_gradient_denoiser')]
                full_delta,direct_delta=[array(probe_data[i]['realized_delta_fp32']) for i in ids];nf,nd=norm(full_delta),norm(direct_delta)
                output['realized_step_mode_comparisons'].append({'branch':b,'objective':obj,'step_size':step,'direct_over_full_realized_rms':nd/nf if nf else None,'realized_delta_cosine':float(np.sum(full_delta*direct_delta))/(nf*nd) if nf and nd else None,'full_backoffs':probe_by_id[ids[0]]['response']['correction']['backoffs'],'direct_backoffs':probe_by_id[ids[1]]['response']['correction']['backoffs'],'note':'Different realized displacement magnitudes prevent interpreting this as a pure direction-only or dose-matched causal comparison.'})
    joint_order=[(obj,mode,step) for obj in ('anchor','combined') for mode in ('exact_current_step','stop_gradient_denoiser') for step in (.001,.00025)]
    a.check([(r['objective'],r['gradient_mode'],r['step_size']) for r in record['paired_responses']]==joint_order,'all8 derived joint rows in exact order')
    for row in record['paired_responses']:
        obj,mode,step=row['objective'],row['gradient_mode'],row['step_size'];label=obj+'/'+mode+'/'+str(step)
        ids=[f'b{b}_{obj}_{mode}_s'+format(step,'.5f').replace('.','p') for b in (0,1)]
        a.check(row['source_probe_ids']==ids and row['trust_ratio']==.001,'matching branch identities for joint row '+label)
        a.check(row['derived_only'] is True and row['model_calls_added']==0,'derived-only joint response '+label)
        a.check(row['active_objective']==('anchor' if obj=='anchor' else 'total'),'joint active objective '+label)
        after=pixel_energies([probe_data[i]['decoded_view1'] for i in ids],initial,mask);loss=loss_record_check(a,row['losses'],before,after,'joint/'+label)
        for name,source_family in [('mode_first_order_predicted_changes','mode_first_order_predicted_changes'),('exact_first_order_predicted_changes','first_order_predicted_changes')]:
            reference_keys=set(probe_by_id[ids[0]]['response'][source_family] if source_family=='first_order_predicted_changes' else probe_by_id[ids[0]][source_family])
            if name=='exact_first_order_predicted_changes':reference_keys.remove('used_gradient_objective')
            a.check(set(row[name])==reference_keys,'complete joint projection-key inventory '+label+'/'+name)
            expected={key:sum((probe_by_id[i]['response'][source_family] if source_family=='first_order_predicted_changes' else probe_by_id[i][source_family])[key] for i in ids) for key in reference_keys}
            for key,value in expected.items():a.close(row[name].get(key),value,'joint first-order aggregation '+label+'/'+name+'/'+key)
        states_checked(row['state_checks'],'joint/'+label)
        output['paired_responses'].append({'objective':obj,'gradient_mode':mode,'step_size':step,'source_probe_ids':ids,'losses':loss,'active_objective_change_float64':after[row['active_objective']]-before[row['active_objective']],'derived_only':True})
    # Secondary offline bridge: the old sampler's anchor-only total excluded
    # pair loss, whereas every new probe reports a common anchor+pair total.
    bridge_path=Path(__file__).resolve().parent.parent/'further_study_20261128/first_correction_bridge.json'
    bridge=json.loads(bridge_path.read_text())
    a.check(sha(bridge_path)==audit_plan['prior_first_correction_bridge_sha256'],'pinned previous first-correction bridge digest')
    a.check(bridge['status']=='passed' and bridge['precision_run_sha256']==spec['reference_precision_run_sha256'],'previous first-correction bridge source')
    output['prior_first_correction_bridge']={'path':str(bridge_path),'sha256':sha(bridge_path),'methods':{}}
    for objective,method in [('anchor','B_anchor'),('combined','M2')]:
        old=bridge['methods'][method]
        row=next(x for x in record['paired_responses'] if x['objective']==objective and x['gradient_mode']=='exact_current_step' and x['step_size']==.001)
        independently=next(x for x in output['paired_responses'] if x['objective']==objective and x['gradient_mode']=='exact_current_step' and x['step_size']==.001)
        comparisons={}
        for oldkey in ('anchor_a','anchor_b','anchor','pair','total'):
            key='anchor' if method=='B_anchor' and oldkey=='total' else oldkey
            a.check(row['losses'][key]['before']==old['recorded_before'][oldkey],'previous sampler before loss exact '+method+'/'+oldkey)
            a.check(row['losses'][key]['after']==old['recorded_after'][oldkey],'previous sampler after loss exact '+method+'/'+oldkey)
            a.close(independently['losses'][key]['before_float64'],old['reconstructed_before_fp64'][oldkey],'previous bridge before FP64 '+method+'/'+oldkey)
            a.close(independently['losses'][key]['after_float64'],old['reconstructed_after_fp64'][oldkey],'previous bridge after FP64 '+method+'/'+oldkey)
            percentage=(independently['losses'][key]['after_float64']/independently['losses'][key]['before_float64']-1)*100
            recorded_percentage=(row['losses'][key]['after']/row['losses'][key]['before']-1)*100
            a.close(percentage,old['relative_changes_percent'][oldkey],'previous FP64 bridge relative change '+method+'/'+oldkey,rtol=1e-10,atol=1e-12)
            comparisons[oldkey]={'new_component':key,'relative_change_percent_float64':percentage,'relative_change_percent_recorded_float32':recorded_percentage,'prior_percentage_basis':'FP64 reconstructed pixel losses','recorded_before_after_exact':row['losses'][key]['before']==old['recorded_before'][oldkey] and row['losses'][key]['after']==old['recorded_after'][oldkey]}
        output['prior_first_correction_bridge']['methods'][method]=comparisons
    expected_counts={'new_decoder_vjps':0,'new_denoiser_vjps':0,'model_forwards':18,'selected_view_decodes':18,'clone_responses':16,'paired_derived_rows':8}
    a.check(record['measurement_counts']==expected_counts and record['state_denoiser_evaluations']==[9,9],'exact evaluation counts')
    a.check(stages[-1]=='all_prespecified_responses_complete','final completion stage');states_checked(record['final_state_checks'],'final')
    timing=record['startup_timing'];a.check(timing['model_constructed']['elapsed_seconds']>=timing['model_load_started']['elapsed_seconds'],'loading chronology')
    a.close(record['model_loading_seconds'],timing['model_constructed']['elapsed_seconds']-timing['model_load_started']['elapsed_seconds'],'model loading seconds')
    for path,digest in a.fingerprints.items():a.check(sha(path)==digest,'artifact unchanged throughout audit '+path)
    a.check(sha(run/'run.json')==output['run_sha256'],'run record unchanged throughout audit')
    output.update({'status':'passed' if not a.problems else 'failed','checks':len(a.checks),'problems':a.problems,'measurement_counts':record['measurement_counts'],'new_tensor_artifact_files':len(metas),'new_tensor_count':sum(len(x) for x in loaded.values()),'reference_artifact_files':len(pinned),'full_strength_precision_bridges':bridges,'script_sha256':sha(__file__),'source_snapshot_sha256':sha(run/'source_snapshot.tar.gz'),'launch_source_digest':record['launch_source_digest'],'launch_config_sha256':record['launch_config_sha256'],'model_loading_seconds':record['model_loading_seconds'],'total_elapsed_seconds':record['elapsed_seconds'],'new_gpu_or_model_calls_by_auditor':0})
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path);parser.add_argument('--output',type=Path);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:print(json.dumps(self_test(),indent=2));return
    if not args.run or not args.output:parser.error('--run and --output are required for artifact auditing')
    result=audit_run(args.run);args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('probes','paired_responses','mode_geometry_float64','cpu_prediction_reference','realized_step_mode_comparisons','prior_first_correction_bridge')},indent=2))
    if result['status']!='passed':raise SystemExit(1)
if __name__=='__main__':main()
