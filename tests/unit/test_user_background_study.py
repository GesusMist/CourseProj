"""CPU contracts for exact revised masks and gated bounded two-view sampling."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('user_background_runner',ROOT/'scripts/run_user_background_study.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class UserBackgroundStudyContracts(unittest.TestCase):
    def config(self):
        return yaml.safe_load((ROOT/'configs/milestone2/user_background_20261130.yaml').read_text())

    def test_prespecified_configuration_and_two_camera_scope(self):
        config=self.config();runner.validate_configuration(config)
        self.assertEqual(config['guidance_views'],[0,1])
        self.assertNotIn('pair_weight',config['guidance'])
        self.assertEqual(runner.METHOD_SETTINGS['M2_full'],('M2',1.))
        self.assertEqual(runner.METHOD_SETTINGS['M2_quarter'],('M2',.25))
        self.assertEqual(runner.METHOD_SETTINGS['M2_zero_control'],('M2',0.))

    def test_changed_scope_numerics_and_budget_rejected(self):
        for change in ({'case_ids':runner.CASES[::-1]},{'seeds':[False,1]}, {'guidance_views':[0]},
                       {'guidance_views':[False,1]},{'methods':['M2_full']},{'mask_manifest_sha256':'0'*64},
                       {'numerical_mode':'historical_defaults'},{'gpu_walltime_hours':1.},
                       {'soft_budget_seconds':1600},{'cleanup_reserve_seconds':0},
                       {'phase2_gpu_hours_cap':15.},{'protocol_sha256':'0'*64}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                runner.validate_configuration({**self.config(),**change})
        c=self.config();c['guidance']['pair_weight']=1.
        with self.assertRaises(ValueError):runner.validate_configuration(c)

    def test_schedule_and_control_gates_precede_expansion(self):
        units=[{'case_id':c,'seed':s} for c in runner.CASES for s in (0,1)]
        schedule=runner.execution_schedule(units)
        self.assertEqual(len(schedule),20)
        self.assertEqual([r['method'] for r in schedule[:5]],['M0_control','B_anchor','M2_zero_control','M2_full','M2_quarter'])
        self.assertEqual(sum(not r['technical_control'] for r in schedule),18)
        runner.require_execution_gate(schedule[0],{})
        for entry in schedule[1:]:
            with self.assertRaises(RuntimeError):runner.require_execution_gate(entry,{})
        m0={'m0_bridge':{'passed':True}}
        runner.require_execution_gate(schedule[1],m0);runner.require_execution_gate(schedule[2],m0)
        for entry in schedule[3:]:
            with self.assertRaises(RuntimeError):runner.require_execution_gate(entry,m0)
        for entry in schedule:runner.require_execution_gate(entry,{**m0,'active_zero_pair':{'passed':True}})
        with self.assertRaises(ValueError):runner.execution_schedule(units[::-1])

    def mask_fixture(self,root):
        mask=np.zeros((192,320),np.uint8);mask.ravel()[:49557]=1
        np.save(root/'mask.npy',mask,allow_pickle=False)
        return mask,{'task_id':'fixture','mask_path':'mask.npy','mask_sha256':runner.sha(root/'mask.npy'),
                     'selected_pixels':49557,'native_binary_raster_sha256':hashlib.sha256(mask.tobytes()).hexdigest()}

    def test_exact_user_pixels_above_old_coverage_cap_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);mask,row=self.mask_fixture(root)
            result=runner.read_native_mask(row,root)
            self.assertEqual(result.dtype,np.uint8);self.assertEqual(result.sum(),49557)
            self.assertGreater(result.mean(),.8);self.assertTrue(np.array_equal(result,mask))

    def test_changed_mask_file_raster_count_and_shape_rejected(self):
        for fault in ('file','raster','count','shape','nonbinary','dtype','empty'):
            with self.subTest(fault=fault),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);mask,row=self.mask_fixture(root)
                if fault=='file':row['mask_sha256']='0'*64
                elif fault=='raster':row['native_binary_raster_sha256']='0'*64
                elif fault=='count':row['selected_pixels']-=1
                else:
                    if fault=='shape':mask=mask[:191]
                    elif fault=='nonbinary':mask[0,0]=2
                    elif fault=='dtype':mask=mask.astype(np.float32)
                    elif fault=='empty':mask[:]=0;row['selected_pixels']=0
                    np.save(root/'mask.npy',mask,allow_pickle=False);row['mask_sha256']=runner.sha(root/'mask.npy')
                with self.assertRaises(ValueError):runner.read_native_mask(row,root)

    def diagnostics(self,guided=True):
        branches=[{'status':'applied','realized_delta_rms':.001} for _ in range(2)]
        return {'method':'M2' if guided else 'M0','denoising_seconds':2.,
                'denoiser_evaluations':[56,56] if guided else [50,50],'solver_advances':[50,50],
                'scheduler_step_trace':[[{'before':i,'after':i+1} for i in range(50)]]*2,
                'guidance_records':[{'step':i,'branches':copy.deepcopy(branches)} for i in (30,40,45)] if guided else [],
                'guidance_decoder_evaluations':36 if guided else 0}

    def test_both_camera_guidance_and_native50_step_counters(self):
        a=runner.check_sampling_counters(self.diagnostics(),'M2')
        b=runner.check_sampling_counters(self.diagnostics(False),'M0')
        self.assertEqual({k:b[k]+19*a[k] for k in a},runner.EXPECTED_COUNTS)
        for field,value in [('guidance_decoder_evaluations',18),('solver_advances',[49,50]),('denoiser_evaluations',[55,56])]:
            record=self.diagnostics();record[field]=value
            with self.assertRaises(RuntimeError):runner.check_sampling_counters(record,'M2')
        record=self.diagnostics();record['scheduler_step_trace'][0][12]['after']=14
        with self.assertRaises(RuntimeError):runner.check_sampling_counters(record,'M2')

    def test_equal_camera_metrics_do_not_pool_different_mask_areas(self):
        shape=(3,5,3,192,320);a=np.zeros(shape,np.float32);b=np.zeros(shape,np.float32)
        a[0,1:]=.25;b[0,1:]=.25;a[1,1:]=.75;b[1,1:]=.75
        # Slot zero is deliberately different and must not enter future averages.
        a[:,0]=1.;b[:,0]=1.
        initial=np.zeros((3,3,192,320),np.float32);masks={0:np.zeros((192,320),np.uint8),1:np.ones((192,320),np.uint8)}
        masks[0][0,0]=1
        out=runner.per_view_metrics(a,b,initial,masks,np.zeros(shape,np.float32))
        self.assertEqual(out['equal_view_mean']['future_mean']['drift'],.5)
        self.assertEqual(out['equal_view_mean']['future_mean']['pair_gap'],0)
        self.assertEqual(out['per_view'][0]['future_mean']['drift'],.25)
        self.assertEqual(out['per_view'][1]['future_mean']['drift'],.75)
        self.assertEqual(out['equal_view_mean']['final_future']['drift'],.5)

    def test_exact_comparison_requires_keys_dtype_shape_and_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a.npz';b=root/'b.npz'
            np.savez(a,x=np.array([1],np.float32),mask=np.array([0],np.uint8))
            np.savez(b,x=np.array([1],np.float32),mask=np.array([1],np.uint8))
            self.assertEqual(runner.exact_arrays(a,b,['x']),{'x':True})
            with self.assertRaises(RuntimeError):runner.exact_arrays(a,b)
            with self.assertRaises(RuntimeError):runner.exact_arrays(a,b,['missing'])
            for array in [np.array([1],np.float64),np.array([[1]],np.float32),np.array([2],np.float32)]:
                np.savez(b,x=array)
                with self.assertRaises(RuntimeError):runner.exact_arrays(a,b,['x'])
            with self.assertRaises(RuntimeError):runner.exact_arrays(a,b)

    def test_active_zero_control_requires_native_gradients_and_exercised_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            for path in (a,b):
                np.savez(path/'arrays.npz',generated=np.array([.5],np.float32),mask0=np.array([1],np.uint8))
                np.savez(path/'gradient_evidence.npz',branch0_latent_gradient=np.array([1.],np.float32))
                record=self.diagnostics();record['method']='B_anchor' if path==a else 'M2';record['denoising_seconds']=1 if path==a else 2
                (path/'guidance_diagnostics.json').write_text(json.dumps(record))
            result=runner.compare_control(b,a,zero=True)
            self.assertTrue(result['passed']);self.assertEqual(result['active_corrections'],6)
            np.savez(b/'gradient_evidence.npz',branch0_latent_gradient=np.array([2.],np.float32))
            with self.assertRaises(RuntimeError):runner.compare_control(b,a,zero=True)
            np.savez(b/'gradient_evidence.npz',branch0_latent_gradient=np.array([1.],np.float32))
            for path in (a,b):
                record=json.loads((path/'guidance_diagnostics.json').read_text());record['guidance_records'][0]['branches'][0]={'status':'skipped','realized_delta_rms':0.,'reason':'quantized_to_zero'}
                (path/'guidance_diagnostics.json').write_text(json.dumps(record))
            # Exact shared skip is preserved, but fails this specifically active control gate.
            with self.assertRaises(RuntimeError):runner.compare_control(b,a,zero=True)


if __name__=='__main__':unittest.main()
