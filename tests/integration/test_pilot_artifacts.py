"""Synthetic-only whole-campaign integrity and ledger integration tests."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
import validate_pilot_artifacts as va
import collect_evidence as collector
from causal_guidance.utils.provenance import digest_json


def save(path,value):
    Path(path).write_text(json.dumps(value))


def synthetic_campaign(root, stage='pilot'):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    settings={'gradient_mode':'exact_current_step','guidance_steps':[30,40,45],
        'step_size':.001,'trust_ratio':.001,'anchor_weight':1.,'pair_weight':1.}
    mask=np.zeros((192,320),np.uint8);mask[:,:160]=1
    buffer=io.BytesIO();np.save(buffer,mask,allow_pickle=False);mask_bytes=buffer.getvalue()
    case={'case_id':'toy_case','scene_id':'toy_scene','selected_view':0,'start_idx':8,
        'mask_path':'annotations/mask.npy','mask_sha256':hashlib.sha256(mask_bytes).hexdigest()}
    cohort_bytes=json.dumps({'cases':[case]}).encode()
    source_files={'src/toy.py':b'# synthetic_test_only\n','scripts/toy.py':b'# synthetic_test_only\n'}
    source=hashlib.sha256()
    for name in ['src/toy.py','scripts/toy.py']:
        source.update(name.encode());source.update(source_files[name])
    with tarfile.open(root/'source_snapshot.tar.gz','w:gz') as archive:
        contents={**source_files,'annotations/cohort.json':cohort_bytes,'annotations/mask.npy':mask_bytes}
        for name,raw in contents.items():
            item=tarfile.TarInfo(name);item.size=len(raw);archive.addfile(item,io.BytesIO(raw))
    cfg={'active_phase':2,'split':'dev','cohort':'annotations/cohort.json','case_ids':['toy_case'],
         'seeds':[0],'methods':['M0','B_anchor','M2'],'stage':stage,'guidance':settings}
    run={'status':'completed','run_id':root.name,'config':cfg,'source_digest':source.hexdigest(),
        'cohort_sha256':hashlib.sha256(cohort_bytes).hexdigest(),'holdout_consumed':False,
        'frozen_state_unchanged':True,'slurm_job_id':'42','pairs':[],'checks':{}}
    reference=np.full((3,5,192,320,3),100,np.uint8)
    factual=reference.transpose(0,1,4,2,3).astype(np.float32)/255
    condition=np.zeros((1,4,72,40),np.float32)
    poses=np.zeros((11,7),np.float64);poses[6:,0]=np.arange(5)*.1
    hold=poses.copy();hold[6:]=poses[6]
    inputs={'initial':factual[:,0],'factual_reference':factual,'reference_original_uint8':reference,
        'condition_latents':condition,'history_latents':np.repeat(condition[:,None],6,axis=1),
        'raw_noise':np.ones((1,5,4,72,40),np.float32)*.1,'mask':mask.astype(bool),
        'replay_requested_poses':poses,'hold_requested_poses':hold,'replay_effective_poses':poses,
        'hold_effective_poses':hold,'frame_indices':np.arange(8,13)}
    unit=root/'inputs/toy_case_seed0';unit.mkdir(parents=True)
    np.savez_compressed(unit/'inputs.npz',**inputs)
    matched={'condition_sha256':va.array_hash(inputs['condition_latents']),
        'history_sha256':va.array_hash(inputs['history_latents']),'noise_sha256':va.array_hash(inputs['raw_noise']),
        'actions_sha256':digest_json({'replay':poses.tolist(),'hold':hold.tolist()}),'mask_sha256':case['mask_sha256']}
    save(unit/'provenance.json',{'case':case,'matched_inputs':matched,'inputs_sha256':va.file_hash(unit/'inputs.npz')})
    methods=[('M0','M0',stage),('B_anchor','B_anchor',stage),('M2','M2',stage)]
    if stage=='smoke':methods.append(('zero','M2','equivalence'))
    for folder_name,method,pair_stage in methods:
        folder=root/folder_name;folder.mkdir()
        pair_settings=dict(settings,step_size=0.) if pair_stage=='equivalence' else settings
        active=method!='M0' and pair_settings['step_size']>0
        latent=np.zeros((3,5,4,24,40),np.float32)
        raw=np.zeros_like(factual);generated=np.clip(raw/2+.5,0,1)
        np.savez_compressed(folder/'arrays.npz',generated_a=generated,generated_b=generated,
            raw_vae_a=raw,raw_vae_b=raw,latents_a=latent,latents_b=latent,
            initial=inputs['initial'],mask=inputs['mask'],factual_reference=factual)
        trace=[{'before':i,'after':i+1} for i in range(50)]
        diagnostic={'method':method,'gradient_mode':'exact_current_step','guidance_steps':[30,40,45],
            'step_size':pair_settings['step_size'],'trust_ratio':.001,'future_slots':[1,2,3,4],
            'guidance_decode_policy':'sequence_safe_5_frames_per_view','solver_advances':[50,50],
            'scheduler_step_trace':[trace,trace],'effective_poses_a':poses.tolist(),'effective_poses_b':hold.tolist(),
            'anchor_weight':0. if method=='M0' else 1.,'pair_weight':1. if method=='M2' else 0.,
            'guidance_records':[]}
        if active:
            diagnostic['guidance_records']=[{'step':step,'loss_before':{'total':.4},'loss_after':{'total':.3},
                'branches':[{'realized_delta_rms':.0001,'trust_bound':.001,'status':'applied','gradient_nonzero':True}]*2}
                for step in [30,40,45]]
            gradients={f'branch{branch}_{key}':np.ones((1,5,4,72,40),np.float32)
                       for branch in (0,1) for key in ('latent_gradient','clean_gradient')}
            np.savez_compressed(folder/'gradient_evidence.npz',**gradients)
        save(folder/'guidance_diagnostics.json',diagnostic)
        for branch in ('a','b'):
            for view in range(3):(folder/f'{branch}_view{view}.mp4').write_bytes(b'synthetic_test_only_not_a_real_video')
        meta={'evidence_type':'synthetic_test_only','status':'completed','run_id':folder_name,
            'case_id':'toy_case','scene_id':'toy_scene','seed':0,'method':method,'split':'dev',
            'decoder_policy':'sequence_safe','future_slots':[1,2,3,4],'selected_view':0,'stage':pair_stage,
            'settings':pair_settings,'matched_inputs':matched,'source_digest':source.hexdigest(),
            'experiment_id':root.name,'slurm_job_id':'42','arrays_file':'arrays.npz',
            'arrays_sha256':va.file_hash(folder/'arrays.npz'),
            'artifacts':[{'path':p.name,'sha256':va.file_hash(p),'bytes':p.stat().st_size} for p in folder.iterdir()]}
        save(folder/'pair.json',meta)
        if pair_stage!='equivalence':run['pairs'].append(folder_name)
    if stage=='smoke':
        run['checks']={'native_vs_guided_M0':{'within_tolerance':True},
                      'zero_strength':{k:{'within_tolerance':True} for k in ['latents_a','latents_b','generated_a','generated_b']}}
    save(root/'run.json',run)
    return run


class PilotCampaignValidation(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)/'pilot_fixture'
        synthetic_campaign(self.root)
    def tearDown(self):self.temp.cleanup()
    def validate(self):return va.validate_pilot_artifacts(self.root,allow_synthetic=True)

    def snapshot_inputs(self):
        folder=self.root/'inputs/toy_case_seed0'
        meta=json.loads((folder/'provenance.json').read_text());case=meta['case']
        case.update(factual_reference_validated=False,source_role='official_new_setup_initial_snapshot',
            action_family='opposite_native_x',branch_labels={'a':'positive native x','b':'negative native x'},
            translation_magnitude_m=.03,nominal_source_fps=4.,physical_timing_verified=False,start_idx=0)
        arrays=va.finite_arrays(folder/'inputs.npz')
        arrays['initial_original_uint8']=arrays.pop('reference_original_uint8')[:,0]
        arrays.pop('factual_reference');arrays['frame_indices']=np.array([0])
        a=np.zeros((11,7),np.float64);b=a.copy();a[6:,0]=np.arange(5)*.03/4;b[6:,0]=-np.arange(5)*.03/4
        arrays.update(replay_requested_poses=a,hold_requested_poses=b,replay_effective_poses=a,hold_effective_poses=b)
        np.savez_compressed(folder/'inputs.npz',**arrays)
        meta.update(va.source_contract(case),inputs_sha256=va.file_hash(folder/'inputs.npz'))
        meta['matched_inputs']['actions_sha256']=digest_json({'replay':a.tolist(),'hold':b.tolist()})
        save(folder/'provenance.json',meta)
        return folder,case,arrays

    def test_snapshot_inputs_accept_one_observed_frame_and_exact_opposite_actions(self):
        folder,case,arrays=self.snapshot_inputs()
        case['_archived_initial_uint8']=arrays['initial_original_uint8']
        case['_archived_annotation_states']=[[0.]*7,'Unverified later states must not be consumed']
        checked,_=va.verify_inputs(self.root,case,0,arrays['mask'])
        self.assertNotIn('factual_reference',checked)
        self.assertEqual(checked['frame_indices'].tolist(),[0])

    def test_snapshot_inputs_reject_injected_unverified_future(self):
        folder,case,arrays=self.snapshot_inputs()
        arrays['factual_reference']=np.zeros((3,5,3,192,320),np.float32)
        np.savez_compressed(folder/'inputs.npz',**arrays)
        meta=json.loads((folder/'provenance.json').read_text());meta['inputs_sha256']=va.file_hash(folder/'inputs.npz');save(folder/'provenance.json',meta)
        with self.assertRaisesRegex(ValueError,'unverified future'):
            va.verify_inputs(self.root,case,0,arrays['mask'])

    def test_opposite_controls_reject_a_wrong_axis_or_nonfixed_orientation(self):
        _,case,arrays=self.snapshot_inputs();arrays['hold_requested_poses'][9,3]=.1
        with self.assertRaisesRegex(ValueError,'opposite-x ramps'):
            va.verify_action_controls(arrays,va.source_contract(case))

    def test_extended_source_archive_pins_annotation_candidate_and_initial_images(self):
        from PIL import Image
        run=json.loads((self.root/'run.json').read_text())
        with tarfile.open(self.root/'source_snapshot.tar.gz') as archive:
            contents={m.name:archive.extractfile(m).read() for m in archive.getmembers() if m.isfile()}
        cohort=json.loads(contents['annotations/cohort.json']);case=cohort['cases'][0]
        annotation=json.dumps({'episode_id':'toy','states':[[0.]*7]}).encode()
        annotation_hash=hashlib.sha256(annotation).hexdigest()
        candidate=json.dumps({'case_id':case['case_id'],'episode_id':'toy','observed_initial_index':0,
                             'annotation_sha256':annotation_hash}).encode()+b'\n'
        buffer=io.BytesIO();Image.fromarray(np.full((192,320,3),100,np.uint8)).save(buffer,format='PNG')
        picture=buffer.getvalue();image_paths=[f'annotations/initial_{i}.png' for i in range(3)]
        case.update(episode_id='toy',start_idx=0,factual_reference_validated=False,
            source_role='official_new_setup_initial_snapshot',action_family='opposite_native_x',
            branch_labels={'a':'positive native x','b':'negative native x'},translation_magnitude_m=.03,
            dataset_root='synthetic_data',annotation_path='toy.json',annotation_sha256=annotation_hash,
            candidate_manifest='annotations/candidates.jsonl',initial_image_paths=image_paths,
            initial_image_sha256s=[hashlib.sha256(picture).hexdigest()]*3)
        contents.update({'annotations/cohort.json':json.dumps(cohort).encode(),
                         'annotations/candidates.jsonl':candidate,'synthetic_data/toy.json':annotation,
                         **{path:picture for path in image_paths}})
        run['cohort_sha256']=hashlib.sha256(contents['annotations/cohort.json']).hexdigest()
        def archive_values(values):
            with tarfile.open(self.root/'source_snapshot.tar.gz','w:gz') as archive:
                for name,raw in values.items():
                    item=tarfile.TarInfo(name);item.size=len(raw);archive.addfile(item,io.BytesIO(raw))
        archive_values(contents)
        cases,_,_=va.source_snapshot(self.root,run)
        self.assertEqual(cases[0]['_archived_annotation_sha256'],annotation_hash)
        self.assertEqual(cases[0]['_archived_initial_uint8'].shape,(3,192,320,3))
        for path in ('synthetic_data/toy.json',image_paths[0]):
            with self.subTest(path=path):
                changed=dict(contents);changed[path]=b'changed source bytes';archive_values(changed)
                with self.assertRaisesRegex(ValueError,'differs'):
                    va.source_snapshot(self.root,run)

    def test_completed_matrix_and_gradient_counts(self):
        result=self.validate()
        self.assertEqual(result['pairs'],3)
        self.assertEqual(result['applied_branch_corrections'],12)
        self.assertTrue(result['all_artifact_hashes_verified'])
        self.assertFalse(result['display_videos_redecoded'])

    def test_missing_required_video_cannot_pass_completion(self):
        (self.root/'M2/a_view2.mp4').unlink()
        with self.assertRaisesRegex(ValueError,'Missing'):self.validate()

    def test_same_shape_but_changed_input_file_fails_hash(self):
        with (self.root/'inputs/toy_case_seed0/inputs.npz').open('ab') as f:f.write(b'tamper')
        with self.assertRaisesRegex(ValueError,'input archive changed'):self.validate()

    def test_incomplete_declared_matrix_fails(self):
        p=self.root/'run.json';run=json.loads(p.read_text());run['config']['seeds']=[0,1];save(p,run)
        with self.assertRaises((ValueError,OSError)):self.validate()

    def test_source_snapshot_pins_executed_code_not_current_checkout(self):
        p=self.root/'run.json';run=json.loads(p.read_text());run['source_digest']='0'*64;save(p,run)
        with self.assertRaisesRegex(ValueError,'Archived executed-source'):self.validate()

    def test_pair_cannot_claim_a_different_source_or_method_settings(self):
        p=self.root/'M2/pair.json';meta=json.loads(p.read_text());meta['source_digest']='f'*64;save(p,meta)
        with self.assertRaisesRegex(ValueError,'executed source'):self.validate()

    def test_failed_campaign_is_never_upgraded_to_complete(self):
        p=self.root/'run.json';run=json.loads(p.read_text());run.update(status='oom',reason='synthetic failure');save(p,run)
        ledger=collector.collect_runs(Path(self.temp.name),[],Path(self.temp.name)/'ledger.jsonl')
        self.assertEqual(ledger[0]['status'],'oom')
        self.assertEqual(ledger[0]['evidence_type'],'model_locality_pilot')
        self.assertEqual(ledger[0]['artifact_validation'],'not_completed')

    def test_ledger_calls_pilot_validator_and_reports_passed_evidence(self):
        validated=self.validate()
        with patch('validate_pilot_artifacts.validate_pilot_artifacts',return_value=validated) as check:
            ledger=collector.collect_runs(Path(self.temp.name),[],Path(self.temp.name)/'ledger.jsonl')
        check.assert_called_once_with(self.root)
        self.assertEqual(ledger[0]['status'],'completed')
        self.assertEqual(ledger[0]['artifact_validation'],'passed')
        self.assertEqual(ledger[0]['completed_pairs'],3)


class PilotSmokeValidation(unittest.TestCase):
    def test_equivalence_control_does_not_duplicate_scientific_m2(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'pilot_smoke';synthetic_campaign(root,stage='smoke')
            result=va.validate_pilot_artifacts(root,allow_synthetic=True)
            self.assertEqual(result['pairs'],3)
            self.assertEqual(result['equivalence_controls'],1)
            with patch('validate_pilot_artifacts.validate_pilot_artifacts',return_value=result):
                ledger=collector.collect_runs(Path(td),[],Path(td)/'ledger.jsonl')
            self.assertEqual(ledger[0]['evidence_type'],'model_guidance_smoke')
            self.assertEqual(ledger[0]['artifact_validation'],'passed')


if __name__=='__main__':unittest.main()
