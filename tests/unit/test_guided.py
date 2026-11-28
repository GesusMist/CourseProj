"""Synthetic CPU contracts for actual guidance algebra; no model results here."""
import unittest
import torch
from types import SimpleNamespace
from causal_guidance.sampling.guided import (
    bounded_correction, staged_latent_gradient, _selected_video, _loss_terms,
)
from causal_guidance.sampling.scheduler_adapter import predict_clean_latent


class GuidanceAlgebra(unittest.TestCase):
    def test_staged_vjp_matches_full_chain_rule_and_finite_difference(self):
        z=torch.tensor([.2,-.4,.7],requires_grad=True)
        def denoiser(x):return torch.sin(x)+.2*x.square()
        def loss(x):return predict_clean_latent(x,denoiser(x),.8).square().mean()
        expected,=torch.autograd.grad(loss(z),z)
        clean=predict_clean_latent(z.detach(),denoiser(z.detach()),.8).detach().requires_grad_(True)
        gclean,=torch.autograd.grad(clean.square().mean(),clean)
        actual=staged_latent_gradient(z.detach(),clean,gclean,denoiser,.8)
        torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)
        direction=torch.tensor([.1,.4,-.2]);epsilon=.001
        numerical=(loss(z.detach()+epsilon*direction)-loss(z.detach()-epsilon*direction))/(2*epsilon)
        torch.testing.assert_close(numerical,(actual*direction).sum(),atol=1e-5,rtol=1e-4)

    def test_explicit_approximation_omits_model_jacobian(self):
        z=torch.tensor([.2,.4]);clean=z.clone();g=torch.ones_like(z)
        actual=staged_latent_gradient(z,clean,g,lambda x:3*x,1.,gradient_mode="stop_gradient_denoiser")
        torch.testing.assert_close(actual,torch.full_like(z,.5))
        self.assertFalse(torch.equal(actual,staged_latent_gradient(z,clean,g,lambda x:3*x,1.)))

    def test_bounded_negative_gradient_reduces_smooth_objective(self):
        z=torch.tensor([1.,-2.,3.]);g=2*z
        updated,diag=bounded_correction(z,g,.1,.02)
        self.assertLess(float(updated.square().sum()),float(z.square().sum()))
        self.assertLessEqual(diag["realized_delta_rms"],diag["trust_bound"]*(1+1e-6))
        self.assertGreater(diag["fraction_latents_changed"],0)
        self.assertEqual(diag["status"],"applied")

    def test_zero_strength_and_nonfinite_gradient_do_not_mutate(self):
        z=torch.tensor([1.,2.]);before=z.clone()
        for g,step in [(torch.ones_like(z),0.),(torch.zeros_like(z),1.),(torch.full_like(z,float('nan')),1.)]:
            updated,diag=bounded_correction(z,g,step)
            self.assertTrue(torch.equal(updated,before));self.assertEqual(diag['status'],'skipped')
        self.assertTrue(torch.equal(z,before))

    def test_bfloat_quantized_update_remains_within_actual_trust_bound(self):
        z=torch.linspace(-2.,2.,1000).to(torch.bfloat16)
        updated,diag=bounded_correction(z,torch.ones_like(z),.003,.001)
        self.assertEqual(updated.dtype,z.dtype)
        self.assertLessEqual(diag['realized_delta_rms'],diag['trust_bound']*(1+1e-6))
        self.assertGreater(diag['fraction_latents_changed'],0)

    def test_decoder_is_differentiable_and_never_mixes_camera_sequences(self):
        calls=[]
        class VAE:
            dtype=torch.float32
            config=SimpleNamespace(scaling_factor=2.)
            def decode(self,x,num_frames):
                calls.append((x.shape,num_frames))
                return SimpleNamespace(sample=x[:,:3])
        z=torch.zeros(1,5,4,72,40,requires_grad=True)
        with torch.no_grad():z[:,:,:,24:48,:]=2.
        videos=_selected_video(VAE(),z,[0,1])
        self.assertEqual(calls,[(torch.Size([5,4,24,40]),5)]*2)
        self.assertTrue(torch.equal(videos[0],torch.full_like(videos[0],.5)))
        self.assertTrue(torch.equal(videos[1],torch.ones_like(videos[1])))
        g,=torch.autograd.grad(videos[1].sum(),z)
        self.assertEqual(float(g[:,:,:,:24,:].sum()),0.)
        self.assertGreater(float(g[:,:,:,24:48,:].sum()),0.)
        self.assertEqual(float(g[:,:,:,48:,:].sum()),0.)

    def test_future_only_and_pair_disabled_matches_independent_gradient(self):
        a=torch.ones(5,3,2,2,requires_grad=True)*.2
        b=torch.ones(5,3,2,2,requires_grad=True)*.8
        initial=torch.zeros(3,3,2,2);mask={0:torch.ones(2,2)}
        pair=_loss_terms({0:a},{0:b},initial,mask,1.,0.)
        self.assertAlmostEqual(float(pair['total']),.5,places=6)
        ga,gb=torch.autograd.grad(pair['total'],(a,b))
        self.assertEqual(float(ga[0].abs().sum()),0.)
        self.assertEqual(float(gb[0].abs().sum()),0.)
        self.assertAlmostEqual(float(ga[1:].sum()),.5,places=6)
        self.assertAlmostEqual(float(gb[1:].sum()),.5,places=6)

    def test_symmetric_pair_partial_derivatives_and_no_cross_branch_state_updates(self):
        a=torch.full((5,3,2,2),.2,requires_grad=True)
        b=torch.full((5,3,2,2),.8,requires_grad=True)
        initial=torch.zeros(3,3,2,2);masks={0:torch.ones(2,2)}
        joint=_loss_terms({0:a},{0:b},initial,masks,1.,1.)['total']
        expected=torch.autograd.grad(joint,(a,b))
        pa=_loss_terms({0:a},{0:b.detach()},initial,masks,1.,1.)['total']
        pb=_loss_terms({0:a.detach()},{0:b},initial,masks,1.,1.)['total']
        ga,=torch.autograd.grad(pa,a);gb,=torch.autograd.grad(pb,b)
        torch.testing.assert_close(ga,expected[0]);torch.testing.assert_close(gb,expected[1])
        swapped=_loss_terms({0:b},{0:a},initial,masks,1.,1.)['total']
        self.assertAlmostEqual(float(swapped),float(joint),places=6)


class SyntheticNativeLoop(unittest.TestCase):
    """Toy components exercise the real 50-step control flow, not model efficacy."""
    @staticmethod
    def fixture():
        import numpy as np
        from diffusers import EulerDiscreteScheduler
        class Unet(torch.nn.Module):
            dtype=torch.float32
            def forward(self,x,t,encoder_hidden_states,added_time_ids,**kwargs):
                bias=encoder_hidden_states.mean(dim=(1,2)).reshape(-1,1,1,1,1)
                return (torch.tanh(.15*x[:,:,:4])+.02*bias,)
        class VAE(torch.nn.Module):
            dtype=torch.float32
            config=SimpleNamespace(scaling_factor=.18215)
            def decode(self,x,num_frames):
                return SimpleNamespace(sample=torch.nn.functional.interpolate(x[:,:3],scale_factor=8,mode='nearest'))
        class Encoder(torch.nn.Module):
            def forward(self,actions,*args):return actions.mean(-1,keepdim=True)
        model=torch.nn.Module();model.unet=Unet();model.vae=VAE();model.action_encoder=Encoder()
        model.tokenizer=None;model.text_encoder=None
        def ids(fps,motion,noise,dtype,batch,n,cfg):
            return torch.tensor([[fps,motion,noise]],dtype=dtype).repeat(2 if cfg else 1,1)
        model.pipeline=SimpleNamespace(unet=model.unet,vae=model.vae,
            scheduler=EulerDiscreteScheduler(prediction_type='v_prediction'),
            _get_add_time_ids=ids,components={'unet':model.unet,'vae':model.vae})
        model.eval().requires_grad_(False)
        agent=SimpleNamespace(model=model,dtype=torch.float32,
            args=SimpleNamespace(num_inference_steps=50,guidance_scale=2.,fps=7,motion_bucket_id=127),
            state_p01=np.zeros(7),state_p99=np.ones(7),normalize_bound=lambda x,*args:x)
        gen=torch.Generator().manual_seed(3)
        condition=torch.randn(1,4,72,40,generator=gen)*.01
        history=condition.unsqueeze(1).repeat(1,6,1,1,1)
        noise=torch.randn(1,5,4,72,40,generator=gen)
        initial=torch.full((3,3,192,320),.4)
        masks={0:torch.ones(192,320)}
        poses_a=np.ones((11,7))*.1;poses_b=np.ones((11,7))*.3
        return (agent,poses_a,poses_b,condition,history,noise,initial,masks)

    def test_zero_weights_exactly_equal_native_control_flow(self):
        from causal_guidance.sampling.guided import sample_guided_pair
        args=self.fixture()
        native=sample_guided_pair(*args,method='M0')
        zero=sample_guided_pair(*args,method='M2',anchor_weight=0.,pair_weight=0.)
        for key in ['latents_a','latents_b']:self.assertTrue(torch.equal(native[key],zero[key]))
        self.assertEqual(zero['diagnostics']['solver_advances'],[50,50])
        self.assertEqual(zero['diagnostics']['denoiser_evaluations'],[50,50])
        self.assertEqual(zero['diagnostics']['guidance_records'],[])

    def test_pair_disabled_and_branch_swap_contract(self):
        from causal_guidance.sampling.guided import sample_guided_pair
        args=self.fixture();settings={'guidance_steps':(40,),'step_size':.001,'trust_ratio':.001}
        anchor=sample_guided_pair(*args,method='B_anchor',**settings)
        nopair=sample_guided_pair(*args,method='M2',pair_weight=0.,**settings)
        for key in ['latents_a','latents_b']:self.assertTrue(torch.equal(anchor[key],nopair[key]))
        paired=sample_guided_pair(*args,method='M2',**settings)
        switched=list(args);switched[1],switched[2]=switched[2],switched[1]
        swapped=sample_guided_pair(*switched,method='M2',**settings)
        self.assertTrue(torch.equal(paired['latents_a'],swapped['latents_b']))
        self.assertTrue(torch.equal(paired['latents_b'],swapped['latents_a']))
        self.assertEqual(paired['diagnostics']['denoiser_evaluations'],[52,52])
        self.assertEqual(paired['diagnostics']['solver_advances'],[50,50])
        for branch in paired['diagnostics']['guidance_records'][0]['branches']:
            self.assertGreater(branch['gradient_rms'],0.)
            self.assertLessEqual(branch['realized_delta_rms'],branch['trust_bound']*(1+1e-6))
        self.assertIn('loss_after',paired['diagnostics']['guidance_records'][0])
        self.assertTrue(all(p.grad is None for p in args[0].model.parameters()))


if __name__=='__main__':unittest.main()
