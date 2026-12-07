"""CPU contracts for two-case user-mask continuations; no model/GPU execution."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('user_mask_long_runner',ROOT/'scripts/run_user_mask_long_video.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)

class UserMaskLongVideoContracts(unittest.TestCase):
    def config(self):return yaml.safe_load((ROOT/'configs/milestone2/user_mask_long_video_20261130.yaml').read_text())

    def test_fixed_two_case_horizon_methods_and_budget(self):
        config=self.config();runner.validate_configuration(config)
        self.assertEqual(runner.CASES,['official_18599_start14','official_199_start6'])
        self.assertEqual(runner.METHOD_SETTINGS,{'M0':('M0',0.),'B_anchor':('B_anchor',0.),'M2_full':('M2',1.),'M2_quarter':('M2',.25)})
        self.assertEqual(config['chunks']*4*2,48)
        self.assertNotIn('pair_weight',config['guidance'])

    def test_changed_scope_numerics_or_unbounded_resources_rejected(self):
        changes=[{'case_ids':runner.CASES[::-1]},{'seed':False},{'chunks':7},{'methods':['M0']},
            {'guidance_views':[0]},{'guidance_views':[False,1]},{'numerical_mode':'historical_defaults'},
            {'gpu_walltime_hours':2.},{'phase2_gpu_hours_cap':16.},{'soft_budget_seconds':3500},
            {'cleanup_reserve_seconds':0},{'noise_seed_base':1},{'zero_pair_control_chunk':1},
            {'protocol_sha256':'x'*64},{'mask_manifest_sha256':'0'*64}]
        for change in changes:
            with self.subTest(change=change),self.assertRaises(ValueError):runner.validate_configuration({**self.config(),**change})
        config=self.config();config['guidance']['pair_weight']=1.
        with self.assertRaises(ValueError):runner.validate_configuration(config)

    def test_first_chunk_and_third_chunk_gates(self):
        c=runner.CASES[0];runner.require_continuation_gates(c,0,{},{});
        for missing in runner.METHODS:
            partial={m:{'gate_passed':True} for m in runner.METHODS if m!=missing}
            with self.assertRaises(RuntimeError):runner.require_continuation_gates(c,1,partial,{})
        all_bridges={m:{'gate_passed':True} for m in runner.METHODS}
        runner.require_continuation_gates(c,2,all_bridges,{})
        with self.assertRaises(RuntimeError):runner.require_continuation_gates(c,3,all_bridges,{})
        passed={'zero_pair_chunk02':{'checks':{'passed':True}}}
        runner.require_continuation_gates(c,5,all_bridges,passed)
        runner.require_continuation_gates(runner.CASES[1],1,{'M0':{'gate_passed':True,'exact_match':False}}, {})
        with self.assertRaises(RuntimeError):runner.require_continuation_gates(runner.CASES[1],1,{}, {})

    def npz(self,folder,filename,values):np.savez(folder/filename,**values)

    def test_native_comparison_enforces_shape_dtype_and_values(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.npz(p,'a.npz',{'x':np.array([1,2],np.float32)})
            for a in (np.array([1,2],np.float64),np.array([[1,2]],np.float32),np.array([1,3],np.float32)):
                self.npz(p,'b.npz',{'x':a})
                self.assertFalse(runner.compare_npz(p/'a.npz',p/'b.npz',require=False)['x'])
                with self.assertRaises(RuntimeError):runner.compare_npz(p/'a.npz',p/'b.npz')
            self.npz(p,'b.npz',{'x':np.array([1,2],np.float32),'extra':np.array(0)})
            with self.assertRaises(ValueError):runner.compare_npz(p/'a.npz',p/'b.npz')
            self.assertTrue(runner.compare_npz(p/'a.npz',p/'b.npz',['x'])['x'])

    def test_199_old_backend_comparison_is_explicitly_diagnostic(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'results/analysis') as d:
            root=Path(d);a=root/'new';b=root/'old';a.mkdir();b.mkdir()
            values={k:np.ones((1,),np.float32) for k in runner.NATIVE_KEYS}
            self.npz(a,'arrays.npz',values);self.npz(b,'arrays.npz',{k:v*2 for k,v in values.items()})
            (a/'diagnostics.json').write_text(json.dumps({'method':'M0','sigma':1,'denoising_seconds':1}))
            (b/'guidance_diagnostics.json').write_text(json.dumps({'method':'M0','sigma':2,'denoising_seconds':2}))
            reference={'directory':str(b),'bridge_policy':'diagnostic_only'}
            result=runner.compare_first_chunk(a,reference,'M0')
            self.assertTrue(result['gate_passed']);self.assertFalse(result['exact_match'])
            with self.assertRaises(RuntimeError):runner.compare_first_chunk(a,{**reference,'bridge_policy':'exact'},'M0')

    def diagnostics(self):
        return {'method':'M2','denoising_seconds':1.,'denoiser_evaluations':[56,56],'solver_advances':[50,50],
            'scheduler_step_trace':[[{'before':i,'after':i+1} for i in range(50)]]*2,'guidance_decoder_evaluations':36,
            'guidance_records':[{'step':k,'branches':[{'status':'applied','realized_delta_rms':.001},{'status':'applied','realized_delta_rms':.001}]} for k in (30,40,45)]}

    def test_both_cases_total_actual_forward_and_vjp_counts(self):
        guided=runner.check_sampling_counters(self.diagnostics(),'M2')
        d=self.diagnostics();d.update(denoiser_evaluations=[50,50],guidance_decoder_evaluations=0,guidance_records=[])
        m0=runner.check_sampling_counters(d,'M0')
        self.assertEqual({k:12*m0[k]+38*guided[k] for k in guided},runner.EXPECTED_COUNTS)

    def zero_fixture(self,p):
        a=p/'anchor';b=p/'zero';a.mkdir();b.mkdir()
        for folder in (a,b):
            for filename in ('inputs.npz','arrays.npz','gradient_evidence.npz'):self.npz(folder,filename,{'value':np.ones(3,np.float32)})
        blocks={'a':{'condition_latents':np.zeros(2),'history_latents':np.zeros(2)},
                'b':{'condition_latents':np.ones(2),'history_latents':np.ones(2)}}
        return a,b,blocks

    def test_active_zero_preserves_exact_records_and_legitimate_skips(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,blocks=self.zero_fixture(Path(d));diag=self.diagnostics()
            for record in diag['guidance_records'][1:]:
                for branch in record['branches']:branch.update(status='skipped',realized_delta_rms=0.,reason='quantized_to_zero')
            other=copy.deepcopy(diag);other['method']='B_anchor';other['denoising_seconds']=5
            result=runner.zero_control_checks(b,a,blocks,diag,other)
            self.assertTrue(result['passed']);self.assertEqual(result['active_corrections_by_branch'],[1,1]);self.assertEqual(result['scheduled_corrections'],6)
            changed=copy.deepcopy(other);changed['guidance_records'][0]['branches'][0]['realized_delta_rms']=.002
            with self.assertRaises(RuntimeError):runner.zero_control_checks(b,a,blocks,diag,changed)

    def test_zero_control_rejects_degenerate_or_shared_history_scope(self):
        with tempfile.TemporaryDirectory() as d:
            a,b,blocks=self.zero_fixture(Path(d))
            for fault in ('all_skipped','one_branch_skipped','same_history','same_condition'):
                diag=self.diagnostics();bs=copy.deepcopy(blocks)
                if fault.endswith('skipped'):
                    for record in diag['guidance_records']:
                        for i,branch in enumerate(record['branches']):
                            if fault=='all_skipped' or i==1:branch.update(status='skipped',realized_delta_rms=0.)
                elif fault=='same_history':bs['b']['history_latents']=bs['a']['history_latents'].copy()
                else:bs['b']['condition_latents']=bs['a']['condition_latents'].copy()
                with self.subTest(fault=fault),self.assertRaises(RuntimeError):runner.zero_control_checks(b,a,bs,diag,copy.deepcopy(diag))

    def test_source_paths_stay_within_project(self):
        self.assertEqual(runner.project_path('results/analysis'),ROOT/'results/analysis')
        self.assertEqual(runner.project_path((ROOT/'results/analysis').resolve()),ROOT/'results/analysis')
        for path in ('../outside','/tmp/unrelated'):
            with self.assertRaises(ValueError):runner.project_path(path)

if __name__=='__main__':unittest.main()
