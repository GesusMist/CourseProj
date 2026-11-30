"""Scientific controls for the isolated forward-only guidance-mode study."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import yaml
from causal_guidance.diagnostics.gradient_modes import (clone_response, loss_changes,
    projected_changes, require_reference_response)
from causal_guidance.diagnostics.precision import one_step_response
from causal_guidance.sampling.guided import staged_latent_gradient
from causal_guidance.sampling.scheduler_adapter import euler_clean_coefficients


class GradientModeAlgebra(unittest.TestCase):
    def test_default_strength_preserves_prior_response_schema_and_native_results(self):
        sample = torch.tensor([.1, 1., 2.], dtype=torch.bfloat16)
        anchor = torch.tensor([1., 2., -3.]); pair = torch.tensor([2., -.3, .2]); combined = anchor + pair + .01
        before = {'anchor': .3, 'pair': .2, 'total': .5}
        def evaluate(updated):
            x = float(updated.float().square().mean())
            return {'anchor': x, 'pair': x/2, 'total': 1.5*x}, {'decoded': updated.float()}
        args = (sample, combined, evaluate, before, anchor, pair, combined)
        old, old_tensors = one_step_response(*args)
        new, new_tensors = clone_response(*args, .001, .001)
        self.assertEqual(new, old)
        self.assertEqual(set(new_tensors), set(old_tensors))
        for key in old_tensors: self.assertTrue(torch.equal(new_tensors[key], old_tensors[key]))

    def test_detached_mode_preserves_bf16_direct_cast_without_model_or_backward(self):
        sample = torch.tensor([.1, .2], dtype=torch.bfloat16); clean = sample.float()
        incoming = torch.tensor([.12345, .23456]); sigma = 4.521136283874512
        def forbidden(_): self.fail('Detached mode called denoiser')
        result = staged_latent_gradient(sample, clean, incoming, forbidden, sigma, gradient_mode='stop_gradient_denoiser')
        a, _ = euler_clean_coefficients(sigma)
        self.assertTrue(torch.equal(result, (a*incoming).bfloat16().float()))
        self.assertFalse(torch.equal(result, a*incoming))
        self.assertFalse(result.requires_grad)

    def test_quantized_zero_is_retained_and_forward_is_still_evaluated(self):
        sample = torch.ones(3, dtype=torch.bfloat16); original = sample.clone(); gradient = torch.ones(3)
        calls = []
        def evaluate(updated):
            calls.append(updated.clone()); return {'anchor': 1., 'pair': 2., 'total': 3.}, {'decoded': updated.float()}
        result, tensors = clone_response(sample, gradient, evaluate, {'anchor':1.,'pair':2.,'total':3.},
            gradient, gradient, gradient*2, .00025, .001)
        self.assertEqual(len(calls), 1); self.assertTrue(torch.equal(sample, original))
        self.assertEqual(result['correction']['status'], 'skipped')
        self.assertEqual(result['correction']['reason'], 'quantized_to_zero')
        self.assertEqual(result['correction']['trust_bound'], .001)
        self.assertEqual(result['correction']['requested_delta_rms'], .00025)
        self.assertTrue(torch.equal(tensors['realized_delta_fp32'], torch.zeros(3)))
        self.assertEqual(result['losses']['total']['actual_change'], 0.)

    def test_projection_distinguishes_combined_separate_and_used_direction(self):
        delta=torch.tensor([.1,.2]); anchor=torch.tensor([1.,2.]); pair=torch.tensor([3.,4.]); combined=torch.tensor([5.,7.]); used=torch.tensor([.2,.3])
        p=projected_changes(delta,anchor,pair,combined,used)
        self.assertNotEqual(p['total_from_combined_gradient'],p['total_from_separate_gradients'])
        self.assertEqual(p['used_gradient_objective'],float((delta.double()*used.double()).sum()))
        self.assertNotEqual(p['used_gradient_objective'],p['total_from_combined_gradient'])

    def test_reference_bridge_rejects_any_scientific_or_native_mismatch(self):
        response={'correction':{'status':'skipped','reason':'quantized_to_zero'},'losses':{'anchor':{'before':1.,'after':1.,'actual_change':0.}}}
        ref={**copy.deepcopy(response),'artifact':{'path':'reference.pt'}}
        self.assertTrue(require_reference_response(response,ref,{'x':{'exact_equal':True}})['scientific_record_exact'])
        changed=copy.deepcopy(response);changed['losses']['anchor']['after']+=1e-15
        with self.assertRaises(RuntimeError):require_reference_response(changed,ref,{'x':{'exact_equal':True}})
        with self.assertRaises(RuntimeError):require_reference_response(response,ref,{'x':{'exact_equal':False}})
        with self.assertRaises(RuntimeError):require_reference_response(response,ref,{})

    def test_loss_changes_rejects_missing_or_nonfinite_values(self):
        with self.assertRaises(ValueError):loss_changes({'anchor':1.},{'total':1.})
        with self.assertRaises(FloatingPointError):loss_changes({'anchor':1.},{'anchor':float('nan')})
        self.assertEqual(loss_changes({'anchor':1.},{'anchor':2.})['anchor']['actual_change'],1.)


class GradientModePlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[2]
        spec=importlib.util.spec_from_file_location('gradient_mode_runner_test',root/'scripts/diagnose_gradient_modes.py')
        cls.runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.runner)
        cls.config=yaml.safe_load((root/'configs/milestone2/gradient_modes_20261129.yaml').read_text())

    def test_policy_pins_two_strengths_native_modes_reference_and_budget(self):
        self.runner.validate_config(self.config)
        for change in ({'split':'test'},{'step':45},{'seed':1},{'case_id':'other'},
            {'gradient_modes':['stop_gradient_denoiser']},{'step_sizes':[.001,.0005]},
            {'trust_ratio':.00025},{'new_backward_calls':1},{'network_precision':'float32'},
            {'phase2_gpu_hours_cap':15.},{'host_memory':'48G'},{'soft_budget_seconds':1501},
            {'gpu_walltime_hours':.51},{'gpu_walltime_hours':.4},{'budget_policy':'other'},
            {'reference_precision_run_sha256':'wrong'},{'reference_strict_run_sha256':'wrong'}):
            with self.subTest(change=change),self.assertRaises(ValueError):self.runner.validate_config({**self.config,**change})

    def test_plan_verifies_completed_reference_artifacts_and_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);run=root/'results/milestone2'/self.runner.PRECISION_RUN;run.mkdir(parents=True)
            artifact=run/'saved.pt';artifact.write_bytes(b'synthetic manifest fixture')
            entry={'path':artifact.name,'sha256':self.runner.sha(artifact),'tensors':{}}
            branch={'status':'completed','current_latent_unchanged':True,'scheduler_step_index':30,
                'denoiser':{x:{'artifact':entry} for x in ('anchor','pair','combined')},
                'responses':{x:{'artifact':entry} for x in ('anchor','combined')}}
            reference={'run_id':run.name,'status':'completed','frozen_state_unchanged':True,'sources_unchanged':True,
                'measurement_counts':{'decoder_vjps':10,'denoiser_vjps':10,'clone_responses':4},
                'config':self.config,'state_snapshot':entry,'branches':{'0':branch,'1':branch}}
            path=run/'run.json';path.write_text(json.dumps(reference));digest=self.runner.sha(path)
            protocol=root/self.runner.PROTOCOL;protocol.parent.mkdir(parents=True);protocol.write_text('fixed protocol')
            config={**self.config,'reference_precision_run_sha256':digest,'protocol_sha256':self.runner.sha(protocol)}
            with patch.object(self.runner,'ROOT',root),patch.object(self.runner,'PRECISION_SHA256',digest),patch.object(self.runner,'precision_plan',return_value={'fixed_state_source':{'test':True}}):
                self.assertEqual(self.runner.plan(config)['model_forwards_planned'],18)
                protocol.write_text('changed')
                with self.assertRaises(ValueError):self.runner.plan(config)
                protocol.write_text('fixed protocol');artifact.write_bytes(b'changed')
                with self.assertRaises(ValueError):self.runner.plan(config)
                artifact.write_bytes(b'synthetic manifest fixture');reference['status']='running';path.write_text(json.dumps(reference));changed=self.runner.sha(path)
                with patch.object(self.runner,'PRECISION_SHA256',changed):
                    with self.assertRaises(ValueError):self.runner.plan({**config,'reference_precision_run_sha256':changed})

    def test_probe_ids_are_unique_and_preserve_prespecified_order(self):
        ids=[self.runner.probe_identifier(b,o,m,s) for b in (0,1) for o in self.runner.OBJECTIVES for m in self.runner.MODES for s in self.runner.STEP_SIZES]
        self.assertEqual(len(ids),16);self.assertEqual(len(set(ids)),16)
        self.assertEqual(ids[0],'b0_anchor_exact_current_step_s0p00100')
        self.assertEqual(ids[-1],'b1_combined_stop_gradient_denoiser_s0p00025')


if __name__=='__main__':unittest.main()
