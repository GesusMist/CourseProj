"""CPU-only contracts for native endpoint continuation and separate branches."""
import unittest
from dataclasses import replace
import numpy as np
import torch
from causal_guidance.sampling.long_rollout import (
    initialize_branch, timeline, make_pose_sequences, prepare_chunk,
    append_endpoint, pack_endpoint, stitch_chunks,
)
from causal_guidance.sampling.guided import sample_guided_pair
import test_guided


class ContinuationBookkeeping(unittest.TestCase):
    @staticmethod
    def latent(value=0.):
        return np.full((1,4,72,40), value, dtype=np.float32)

    @staticmethod
    def poses(count=121):
        return np.arange(count*7,dtype=np.float64).reshape(count,7)/100.

    def test_six_chunks_map_unique_recorded_frames_without_retiming(self):
        result=timeline(8,6,121)
        self.assertEqual(result['frame_count'],25)
        self.assertEqual(result['nominal_span_seconds'],4.8)
        self.assertEqual(result['playback_duration_seconds'],5.)
        self.assertFalse(result['physical_timing_verified'])
        self.assertEqual([x['processed_frame_index'] for x in result['frame_map']],list(range(8,33)))
        self.assertEqual([x['slot'] for x in result['frame_map']],[0,1,2,3,4]+[1,2,3,4]*5)
        self.assertEqual(result['frame_map'][4]['chunk_index'],0)
        self.assertEqual(result['frame_map'][5]['chunk_index'],1)
        self.assertEqual(result['chunks'][1]['processed_frame_indices'],[12,13,14,15,16])

    def test_horizon_rejects_padding_and_invalid_counts(self):
        for args in [(23,6,41),(-1,6,121),(8,0,121),(True,6,121),(8,6,32),(8,6,0),(8,6.0,121)]:
            with self.subTest(args=args),self.assertRaises(ValueError):timeline(*args)
        self.assertEqual(timeline(23,4,41)['final_processed_frame_index'],39)
        self.assertEqual(timeline(8,12,121)['frame_count'],49)

    def test_recorded_pose_coordinates_and_dtype_are_preserved(self):
        poses=self.poses();poses[9,3]=3.13;poses[10,3]=-3.13;poses[9,6]=1.;poses[10,6]=0.
        paths=make_pose_sequences(poses,8,6)
        self.assertEqual(paths['replay'].dtype,poses.dtype)
        np.testing.assert_array_equal(paths['replay'],poses[8:33])
        np.testing.assert_array_equal(paths['hold'],np.repeat(poses[8:9],25,axis=0))
        self.assertEqual(paths['replay'][1,3],3.13)
        self.assertEqual(paths['replay'][2,3],-3.13)
        self.assertFalse(np.all(paths['hold']==0.))
        with self.assertRaises(ValueError):make_pose_sequences(poses[:32],8,6)

    def test_initial_buffer_and_prepared_inputs_do_not_alias_caller(self):
        latent=self.latent();poses=self.poses();paths=make_pose_sequences(poses,8,6)
        state=initialize_branch(latent,poses[8],8)
        latent.fill(99.);poses[8].fill(99.)
        block=prepare_chunk(state,paths['replay'],0)
        self.assertEqual(len(state.latent_endpoints),24)
        self.assertEqual(block['history_buffer_indices'],[0,0,16,18,20,22])
        self.assertEqual(block['history_frame_indices'],[8]*6)
        self.assertEqual(block['condition_latents'].shape,(1,4,72,40))
        self.assertEqual(block['history_latents'].shape,(1,6,4,72,40))
        self.assertEqual(block['requested_poses'].shape,(11,7))
        np.testing.assert_array_equal(block['requested_poses'][:6],np.repeat(paths['replay'][:1],6,axis=0))
        self.assertTrue(np.all(block['condition_latents']==0.))
        block['condition_latents'].fill(88.);block['history_latents'].fill(88.);block['requested_poses'].fill(88.)
        self.assertTrue(np.all(state.latent_endpoints[0]==0.))
        np.testing.assert_array_equal(state.pose_endpoints[0],paths['replay'][0])
        with self.assertRaises(ValueError):state.latent_endpoints[0].fill(77.)

    def test_exact_endpoint_policy_and_third_chunk_branch_history(self):
        paths=make_pose_sequences(self.poses(),8,6)
        states={b:initialize_branch(self.latent(),paths[p][0],8) for b,p in [('a','replay'),('b','hold')]}
        marker_buffers={b:[0.]*24 for b in states}
        frame_buffer=[8]*24
        for k in range(6):
            blocks={b:prepare_chunk(states[b],paths[p],k) for b,p in [('a','replay'),('b','hold')]}
            self.assertEqual(blocks['a']['history_frame_indices'],[frame_buffer[i] for i in [0,0,-8,-6,-4,-2]])
            for b in states:
                np.testing.assert_array_equal(blocks[b]['history_latents'][0,:,0,0,0],
                    [marker_buffers[b][i] for i in [0,0,-8,-6,-4,-2]])
                self.assertEqual(len(states[b].latent_endpoints),24+k)
            if k==1:
                self.assertFalse(np.array_equal(blocks['a']['condition_latents'],blocks['b']['condition_latents']))
                np.testing.assert_array_equal(blocks['a']['history_latents'],blocks['b']['history_latents'])
            if k==2:
                self.assertEqual(blocks['a']['history_frame_indices'],[8,8,8,8,8,12])
                self.assertFalse(np.array_equal(blocks['a']['history_latents'],blocks['b']['history_latents']))
            for b,sign in [('a',1.),('b',-1.)]:
                old=states[b];marker=sign*(k+1)
                states[b]=append_endpoint(old,self.latent(marker),blocks[b]['requested_poses'][-1],k)
                self.assertEqual(old.chunks_completed,k)
                self.assertEqual(states[b].chunks_completed,k+1)
                marker_buffers[b].append(marker)
            frame_buffer.append(8+4*(k+1))
        self.assertEqual(states['a'].frame_indices,tuple(frame_buffer))
        self.assertEqual(len(states['a'].pose_endpoints),30)

    def test_invalid_or_reused_continuations_are_rejected(self):
        paths=make_pose_sequences(self.poses(),8,6);state=initialize_branch(self.latent(),paths['replay'][0],8)
        for value in [self.latent().astype(np.float64),self.latent()[0],self.latent(float('nan'))]:
            with self.assertRaises(ValueError):initialize_branch(value,paths['replay'][0],8)
        for poses in [paths['replay'][:4],paths['replay'].astype(np.float32),np.full((25,7),np.nan),np.zeros((25,6))]:
            with self.assertRaises(ValueError):prepare_chunk(state,poses,0)
        wrong=paths['replay'].copy();wrong[0,0]+=1.
        with self.assertRaises(ValueError):prepare_chunk(state,wrong,0)
        with self.assertRaises(ValueError):prepare_chunk(state,paths['replay'],1)
        with self.assertRaises(ValueError):append_endpoint(state,self.latent(),paths['replay'][4],1)
        with self.assertRaises(ValueError):append_endpoint(state,self.latent(),paths['replay'][4].astype(np.float32),0)
        with self.assertRaises(ValueError):prepare_chunk(replace(state,frame_indices=(0,)*24),paths['replay'],0)
        advanced=append_endpoint(state,self.latent(1.),paths['replay'][4],0)
        with self.assertRaises(ValueError):prepare_chunk(advanced,paths['replay'],0)

    def test_endpoint_packing_preserves_official_view_band_order(self):
        latents=np.empty((3,5,4,24,40),dtype=np.float32)
        for v in range(3):
            for t in range(5):latents[v,t]=100*v+t
        packed=pack_endpoint(latents)
        self.assertEqual(packed.shape,(1,4,72,40))
        for v in range(3):np.testing.assert_array_equal(packed[0,:,24*v:24*(v+1)],latents[v,4])
        packed.fill(-1.);self.assertEqual(latents[0,4,0,0,0],4.)
        for bad in [latents.astype(np.float64),latents[:,:4],np.full_like(latents,np.inf)]:
            with self.assertRaises(ValueError):pack_endpoint(bad)

    def test_first_arrival_stitching_keeps_original_chunk_and_records_seams(self):
        chunks=[]
        for k in range(6):
            chunk=np.broadcast_to(np.arange(4*k,4*k+5,dtype=np.float32)[None,:,None],(3,5,2)).copy()
            if k:chunk[:,0]+=1000.
            chunks.append(chunk)
        copies=[x.copy() for x in chunks]
        stitched,seams=stitch_chunks(chunks)
        self.assertEqual(stitched.dtype,np.float32)
        np.testing.assert_array_equal(stitched,np.broadcast_to(np.arange(25,dtype=np.float32)[None,:,None],(3,25,2)))
        np.testing.assert_array_equal(stitched[:,:5],chunks[0])
        self.assertEqual(len(seams),5)
        for k,seam in enumerate(seams,1):
            self.assertFalse(seam['exact_equal']);self.assertEqual(seam['max_abs'],1000.)
            self.assertEqual(seam['mean_abs'],1000.)
            self.assertEqual(seam['kept_overlap_source'],{'chunk_index':k-1,'slot':4})
            self.assertEqual(seam['dropped_overlap_source'],{'chunk_index':k,'slot':0})
        for before,after in zip(copies,chunks):np.testing.assert_array_equal(before,after)

    def test_stitching_rejects_hidden_shape_dtype_or_nonfinite_changes(self):
        first=np.zeros((3,5,2),dtype=np.float32)
        for chunks in [[],[first[0]],[first,first.astype(np.float64)],[first,np.zeros((3,5,3),dtype=np.float32)],
                       [first,np.full_like(first,np.nan)],[np.zeros((3,5,2),dtype=complex)]]:
            with self.assertRaises(ValueError):stitch_chunks(chunks)
        output,seams=stitch_chunks([first]);self.assertEqual(seams,[])
        np.testing.assert_array_equal(output,first)


class SeparateBranchNativeLoop(unittest.TestCase):
    @staticmethod
    def fixture():
        args=test_guided.SyntheticNativeLoop.fixture()
        class ContextUnet(torch.nn.Module):
            dtype=torch.float32
            def forward(self,x,t,encoder_hidden_states,added_time_ids,**kwargs):
                action=encoder_hidden_states.mean(dim=(1,2)).reshape(-1,1,1,1,1)
                context=x.mean(dim=(1,2,3,4),keepdim=True)
                return (torch.tanh(.15*x[:,:,:4])+.02*action+.01*context,)
        agent=args[0];agent.model.unet=ContextUnet().eval().requires_grad_(False)
        agent.model.pipeline.unet=agent.model.unet;agent.model.pipeline.components['unet']=agent.model.unet
        return args

    def test_omitted_secondary_inputs_equal_explicit_shared_inputs(self):
        args=self.fixture()
        for method in ['M0','M2']:
            settings={'method':method,'guidance_steps':(40,)}
            implicit=sample_guided_pair(*args,**settings)
            explicit=sample_guided_pair(*args,condition_b=args[3],history_b=args[4],**settings)
            for key in ['latents_a','latents_b']:self.assertTrue(torch.equal(implicit[key],explicit[key]))
            left={k:v for k,v in implicit['diagnostics'].items() if k!='denoising_seconds'}
            right={k:v for k,v in explicit['diagnostics'].items() if k!='denoising_seconds'}
            self.assertEqual(left,right)

    def test_m0_second_branch_condition_and_history_are_independent(self):
        args=self.fixture();original=sample_guided_pair(*args,method='M0')
        for settings in [{'condition_b':args[3]+.2},{'history_b':args[4]+.2}]:
            changed=sample_guided_pair(*args,method='M0',**settings)
            self.assertTrue(torch.equal(original['latents_a'],changed['latents_a']))
            self.assertFalse(torch.equal(original['latents_b'],changed['latents_b']))

    def test_active_zero_pair_recovery_and_swap_with_distinct_contexts(self):
        args=self.fixture();condition_b=args[3]+.2;history_b=args[4]-.2
        settings={'guidance_steps':(40,),'step_size':.001,'trust_ratio':.001,
                  'condition_b':condition_b,'history_b':history_b}
        anchor=sample_guided_pair(*args,method='B_anchor',**settings)
        zero=sample_guided_pair(*args,method='M2',pair_weight=0.,**settings)
        for key in ['latents_a','latents_b']:self.assertTrue(torch.equal(anchor[key],zero[key]))
        for branch in anchor['diagnostics']['guidance_records'][0]['branches']:
            self.assertEqual(branch['status'],'applied');self.assertGreater(branch['realized_delta_rms'],0.)
        paired=sample_guided_pair(*args,method='M2',**settings)
        switched=list(args);switched[1],switched[2]=args[2],args[1];switched[3],switched[4]=condition_b,history_b
        swapped=sample_guided_pair(*switched,method='M2',guidance_steps=(40,),condition_b=args[3],history_b=args[4])
        self.assertTrue(torch.equal(paired['latents_a'],swapped['latents_b']))
        self.assertTrue(torch.equal(paired['latents_b'],swapped['latents_a']))
        self.assertEqual(paired['diagnostics']['solver_advances'],[50,50])

    def test_secondary_inputs_validate_shape_dtype_and_frozen_context(self):
        args=self.fixture()
        for settings in [{'condition_b':args[3][0]},{'history_b':args[4][:,:5]},
                         {'condition_b':args[3].double()},{'history_b':args[4].double()},
                         {'condition_b':args[3].clone().requires_grad_(True)},
                         {'history_b':args[4].clone().requires_grad_(True)},
                         {'condition_b':torch.full_like(args[3],float('nan'))},
                         {'history_b':torch.empty(args[4].shape,device='meta')}]:
            with self.subTest(settings=list(settings)),self.assertRaises(ValueError):sample_guided_pair(*args,method='M0',**settings)


if __name__=='__main__':unittest.main()
