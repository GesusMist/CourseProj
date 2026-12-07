"""Scientific contracts for the same-camera user-mask bridge."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('final_mask_bridge_runner',ROOT/'scripts/run_final_mask_bridge.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)


class FinalMaskBridgeContracts(unittest.TestCase):
    def config(self):
        return yaml.safe_load((ROOT/'configs/final/wrapup_mask_bridge_20261206.yaml').read_text())

    def units(self):
        return [{'case_id':case,'seed':seed,'selected_view':runner.SELECTED_VIEWS[case]}
                for case in runner.CASES for seed in (0,1)]

    def diagnostics(self,guided=True):
        return {'denoiser_evaluations':[56,56] if guided else [50,50],
            'solver_advances':[50,50],
            'scheduler_step_trace':[[{'before':i,'after':i+1} for i in range(50)] for _ in range(2)],
            'guidance_records':[{'step':step,'branches':[{},{}]} for step in (30,40,45)] if guided else [],
            'guidance_decoder_evaluations':18 if guided else 0}

    def test_fixed_configuration_keeps_original_per_case_cameras_and_two_evaluation_views(self):
        config=self.config();runner.validate_configuration(config)
        self.assertEqual(config['guidance_views_by_case'],{
            'official_899_start8':[1],'official_1799_start23':[0],'official_18599_start14':[0]})
        self.assertEqual(config['evaluation_views'],[0,1])
        self.assertEqual(config['methods'],['B_anchor','M2_full'])
        self.assertEqual(runner.sha(ROOT/runner.PROTOCOL),config['protocol_sha256'])

    def test_changed_scope_camera_numerics_and_budget_rejected(self):
        for change in ({'active_phase':3},{'split':'test'},{'methods':['B_anchor','M2_full','M2_quarter']},
                       {'guidance_views_by_case':{key:[0,1] for key in runner.CASES}},
                       {'evaluation_views':[0]},{'numerical_mode':'historical_defaults'},
                       {'phase2_gpu_hours_cap':16.},{'gpu_walltime_hours':1.},
                       {'protocol_sha256':'0'*64},{'unbounded_option':True},{'seeds':[False,1]}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                runner.validate_configuration({**self.config(),**change})
        for key,value in [('official_899_start8',[True]),('official_1799_start23',[False])]:
            config=self.config();config['guidance_views_by_case'][key]=value
            with self.assertRaises(ValueError):runner.validate_configuration(config)
        config=self.config();config['guidance']['gradient_mode']='stop_gradient_denoiser'
        with self.assertRaises(ValueError):runner.validate_configuration(config)

    def test_mask_selection_keeps_exact_original_objects_and_preserves_other_view(self):
        masks={0:np.array([[0,1]],np.uint8),1:np.array([[1,0]],np.uint8)}
        before={view:mask.copy() for view,mask in masks.items()}
        for unit in self.units():
            selected=runner.guidance_masks_for_case(unit,masks)
            self.assertEqual(list(selected),[unit['selected_view']])
            self.assertIs(selected[unit['selected_view']],masks[unit['selected_view']])
        self.assertEqual(set(masks),{0,1})
        for view in masks:np.testing.assert_array_equal(masks[view],before[view])

    def test_wrong_historical_view_or_missing_evaluation_mask_rejected(self):
        for unit in self.units():
            with self.assertRaises(ValueError):runner.guidance_views_for_case({**unit,'selected_view':1-unit['selected_view']})
            with self.assertRaises(ValueError):runner.guidance_views_for_case({**unit,'selected_view':bool(unit['selected_view'])})
            with self.assertRaises(ValueError):runner.guidance_masks_for_case(unit,{unit['selected_view']:object()})
        with self.assertRaises(ValueError):runner.guidance_views_for_case({'case_id':'new_case','selected_view':0})

    def test_fourteen_pairs_have_two_early_controls_and_no_new_quarter_sweep(self):
        schedule=runner.execution_schedule(self.units())
        self.assertEqual(len(schedule),14)
        self.assertEqual(sum(not row['technical_control'] for row in schedule),12)
        self.assertEqual([row['method'] for row in schedule[:4]],['M0_control','B_anchor','M2_zero_control','M2_full'])
        self.assertNotIn('M2_quarter',[row['method'] for row in schedule])
        for row in schedule[1:]:
            with self.assertRaises(RuntimeError):runner.require_execution_gate(row,{})
        checks={'m0_bridge':{'passed':True}}
        for row in schedule[3:]:
            with self.assertRaises(RuntimeError):runner.require_execution_gate(row,checks)
        for row in schedule:runner.require_execution_gate(row,{**checks,'active_zero_pair':{'passed':True}})
        with self.assertRaises(ValueError):runner.execution_schedule(self.units()[::-1])

    def test_single_camera_counters_derive_allocation_total_from_actual_schedule(self):
        total={key:0 for key in runner.EXPECTED_COUNTS}
        for row in runner.execution_schedule(self.units()):
            method=runner.METHOD_SETTINGS[row['method']][0]
            counts=runner.check_sampling_counters(self.diagnostics(method!='M0'),method)
            for key,value in counts.items():total[key]+=value
        self.assertEqual(total,runner.EXPECTED_COUNTS)
        self.assertEqual(total['guidance_per_view_decodes'],234)
        for bad_count in (0,17,36):
            diagnostics=self.diagnostics();diagnostics['guidance_decoder_evaluations']=bad_count
            with self.assertRaises(RuntimeError):runner.check_sampling_counters(diagnostics,'M2')
        diagnostics=self.diagnostics();diagnostics['scheduler_step_trace'][0][30]['after']=32
        with self.assertRaises(RuntimeError):runner.check_sampling_counters(diagnostics,'M2')

    def test_counter_validation_does_not_change_saved_diagnostics(self):
        diagnostics=self.diagnostics();before=copy.deepcopy(diagnostics)
        runner.check_sampling_counters(diagnostics,'B_anchor')
        self.assertEqual(diagnostics,before)

    def test_execute_pair_routes_single_view_but_records_both_evaluation_views(self):
        import torch
        class StopAfterRouting(RuntimeError):pass
        initial=np.zeros((3,3,192,320),np.float32)
        masks={0:np.zeros((192,320),np.uint8),1:np.ones((192,320),np.uint8)}
        inputs={'controls':{'replay':object(),'hold':object()},'condition':object(),'history':object(),
                'noise':object(),'initial':initial,'matched':{}}
        for case_id,view in runner.SELECTED_VIEWS.items():
            with self.subTest(case_id=case_id),tempfile.TemporaryDirectory() as directory:
                folder=Path(directory)/'pair'
                with mock.patch('torch.cuda.empty_cache'),mock.patch('torch.cuda.reset_peak_memory_stats'),mock.patch('torch.cuda.synchronize'),mock.patch('causal_guidance.sampling.guided.sample_guided_pair',side_effect=StopAfterRouting) as sample:
                    with self.assertRaises(StopAfterRouting):
                        runner.execute_pair(SimpleNamespace(device=torch.device('cpu')),inputs,
                            {'case_id':case_id,'scene_id':'fixture','selected_view':view},0,'M2_full',
                            self.config()['guidance'],masks,{'0':{},'1':{}},folder,{'synthetic_test_only':True})
                routed=sample.call_args.args[7]
                self.assertEqual(list(routed),[view])
                np.testing.assert_array_equal(routed[view].numpy(),masks[view])
                record=json.loads((folder/'pair.json').read_text())
                self.assertEqual(record['guidance_views'],[view]);self.assertEqual(record['evaluation_views'],[0,1])
                self.assertEqual(set(record['user_masks']),{'0','1'})
                self.assertEqual(record['status'],'failed')


if __name__=='__main__':unittest.main()
