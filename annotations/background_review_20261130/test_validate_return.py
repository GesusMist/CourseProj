"""Synthetic CPU tests; these fixtures are not human annotations."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).with_name('validate_return.py')
spec = importlib.util.spec_from_file_location('background_return_validator', MODULE)
v = importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
DATE = '2026-11-30T12:00:00+00:00'


def fixture():
    tasks=[]
    for case in sorted(v.CASE_IDS):
        for camera in (0,1):
            tasks.append({'task_id':f'{case}__view{camera}','case_id':case,'view_index':camera,
                'image_sha256':'a'*64,'image_rgb_sha256':'b'*64,'image_size_hw':[192,320],
                'source_frame_index':int(case.rsplit('start',1)[1]),
                'source_kind':'published_initial_condition_snapshot' if case.startswith('exploratory_') else 'observed_initial'})
    catalog={'pack_id':'SYNTHETIC_TEST_ONLY','tasks':tasks}
    catalog_raw=json.dumps(catalog).encode();digest=v.sha_bytes(catalog_raw)
    data={'kind':'cs689_background_region_review','schema_version':1,'pack_id':catalog['pack_id'],
          'catalog_sha256':digest,'annotation_purpose':'post_output_exploratory_mask_proposal',
          'exported_at':DATE,'reviewer':{'type':'human_declared','name_or_id':''},
          'preferred_views':[{'case_id':case,'view_index':0} for case in sorted(v.CASE_IDS)],'tasks':[]}
    for identity in tasks:
        data['tasks'].append({**copy.deepcopy(identity),'status':'unreviewed',
            'mask_rle':{'order':'row-major-yx','start_value':0,'counts':[61440]},'selected_pixels':0,
            'notes':'','reviewed_at':None,'updated_at':None,'reviewer_name':None,'confirmation':False,
            'old_mask_overlay_seen':False,'revision_context':'after_viewing_prior_model_outputs',
            'horizon_validated':False})
    return data,catalog,catalog_raw,digest


def reviewed(task, pixels=1):
    task.update(status='reviewed',reviewer_name='SYNTHETIC_FIXTURE_NOT_A_HUMAN',reviewed_at=DATE,
        updated_at=DATE,confirmation=True,selected_pixels=pixels,
        mask_rle={'order':'row-major-yx','start_value':1,'counts':[pixels,61440-pixels] if pixels<61440 else [61440]})


class ReturnContracts(unittest.TestCase):
    def setUp(self):self.data,self.catalog,self.raw,self.digest=fixture()
    def validate(self):return v.validate_return(self.data,self.catalog,self.digest)
    def test_blank_pack_remains_unreviewed(self):
        report,rasters=self.validate()
        self.assertEqual(report['status_counts']['unreviewed'],30)
        self.assertFalse(report['scientific_mask_eligibility_approved'])
        self.assertFalse(report['human_identity_authenticated'])
        self.assertTrue(all(x==bytes(61440) for x in rasters.values()))
    def test_partial_review_and_draft_remain_separate(self):
        reviewed(self.data['tasks'][0],1000)
        self.data['tasks'][1].update(status='draft',updated_at=DATE,mask_rle={'order':'row-major-yx','start_value':1,'counts':[23,61417]},selected_pixels=23)
        report,_=self.validate()
        self.assertEqual(report['status_counts'],{'draft':1,'reviewed':1,'unreviewed':28,'unsuitable':0})
    def test_tiny_and_large_masks_are_retained_with_compatibility_warning(self):
        for pixels in [1,61440]:
            reviewed(self.data['tasks'][0],pixels);report,rasters=self.validate()
            self.assertEqual(sum(rasters[self.data['tasks'][0]['task_id']]),pixels)
            self.assertEqual(len(report['warnings']),1)
    def test_last_pixel_and_alternating_runs_are_exact(self):
        last=v.decode_rle({'order':'row-major-yx','start_value':0,'counts':[61439,1]})
        self.assertEqual(last,bytes(61439)+b'\x01')
        alternating=v.decode_rle({'order':'row-major-yx','start_value':0,'counts':[1]*61440})
        self.assertEqual(alternating,b'\x00\x01'*30720)
    def test_invalid_rle_cannot_change_dimensions_or_binary_semantics(self):
        examples=[{'order':'column-major','start_value':0,'counts':[61440]},
            {'order':'row-major-yx','start_value':True,'counts':[61440]},
            {'order':'row-major-yx','start_value':2,'counts':[61440]}]
        for counts in [[],[0,61440],[-1,61441],[True,61439],[1.,61439],[61439],[61441],[1]*61441]:
            examples.append({'order':'row-major-yx','start_value':0,'counts':counts})
        for value in examples:
            with self.subTest(value=str(value)[:80]),self.assertRaises(v.InvalidReturn):v.decode_rle(value)
    def test_count_matches_raster(self):
        self.data['tasks'][0]['selected_pixels']=1
        with self.assertRaises(v.InvalidReturn):self.validate()
    def test_bool_is_not_an_integer_pixel_count(self):
        self.data['tasks'][0]['selected_pixels']=False
        with self.assertRaises(v.InvalidReturn):self.validate()
    def test_every_identity_field_is_pinned(self):
        original=copy.deepcopy(self.data)
        changes={'task_id':'other','case_id':'official_199_start8','view_index':1,'image_sha256':'c'*64,
                 'image_rgb_sha256':'d'*64,'image_size_hw':[320,192],'source_frame_index':1,'source_kind':'observed_initial'}
        for key,value in changes.items():
            self.data=copy.deepcopy(original);self.data['tasks'][0][key]=value
            with self.subTest(key=key),self.assertRaises(v.InvalidReturn):self.validate()
    def test_unknown_duplicate_or_missing_tasks_fail(self):
        original=copy.deepcopy(self.data)
        for tasks in [original['tasks'][:-1],original['tasks']+[original['tasks'][0]],original['tasks'][:-1]+[original['tasks'][0]]]:
            self.data=copy.deepcopy(original);self.data['tasks']=tasks
            with self.assertRaises(v.InvalidReturn):self.validate()
    def test_wrong_pack_catalog_or_purpose_fail(self):
        for key,value in [('pack_id','OTHER'),('catalog_sha256','f'*64),('annotation_purpose','approved_mask'),('schema_version',True)]:
            original=self.data[key];self.data[key]=value
            with self.subTest(key=key),self.assertRaises(v.InvalidReturn):self.validate()
            self.data[key]=original
    def test_preferred_views_are_complete_unique_and_external(self):
        original=copy.deepcopy(self.data['preferred_views'])
        for rows in [original[:-1],original[:-1]+[original[0]],[{**original[0],'view_index':2}]+original[1:],[{**original[0],'view_index':False}]+original[1:]]:
            self.data['preferred_views']=rows
            with self.assertRaises(v.InvalidReturn):self.validate()
    def test_reviewed_requires_nonempty_mask_and_declared_completion(self):
        reviewed(self.data['tasks'][0]);original=copy.deepcopy(self.data['tasks'][0])
        changes={'reviewer_name':' ','reviewed_at':None,'updated_at':None,'confirmation':False}
        for key,value in changes.items():
            self.data['tasks'][0]=copy.deepcopy(original);self.data['tasks'][0][key]=value
            with self.subTest(key=key),self.assertRaises(v.InvalidReturn):self.validate()
        self.data['tasks'][0]=copy.deepcopy(original);self.data['tasks'][0].update(selected_pixels=0,mask_rle={'order':'row-major-yx','start_value':0,'counts':[61440]})
        with self.assertRaises(v.InvalidReturn):self.validate()
    def test_unsuitable_is_a_reasoned_completed_empty_decision(self):
        task=self.data['tasks'][0];task.update(status='unsuitable',notes='SYNTHETIC unsuitable fixture',reviewer_name='SYNTHETIC',confirmation=True,reviewed_at=DATE,updated_at=DATE)
        report,_=self.validate();self.assertEqual(report['status_counts']['unsuitable'],1)
        task['notes']=' '
        with self.assertRaises(v.InvalidReturn):self.validate()
        task['notes']='reason';task.update(selected_pixels=1,mask_rle={'order':'row-major-yx','start_value':1,'counts':[1,61439]})
        with self.assertRaises(v.InvalidReturn):self.validate()
    def test_unfinished_tasks_cannot_claim_human_completion(self):
        for status in ('unreviewed','draft'):
            for key,value in [('reviewer_name','person'),('reviewed_at',DATE),('confirmation',True)]:
                original=copy.deepcopy(self.data['tasks'][0]);self.data['tasks'][0].update(status=status);self.data['tasks'][0][key]=value
                with self.subTest(status=status,key=key),self.assertRaises(v.InvalidReturn):self.validate()
                self.data['tasks'][0]=original
    def test_unreviewed_mask_must_be_blank(self):
        self.data['tasks'][0].update(selected_pixels=1,mask_rle={'order':'row-major-yx','start_value':1,'counts':[1,61439]})
        with self.assertRaises(v.InvalidReturn):self.validate()
    def test_horizon_and_post_output_context_cannot_be_promoted(self):
        for key,value in [('horizon_validated',True),('horizon_validated',0),('revision_context','before_outputs')]:
            original=self.data['tasks'][0][key];self.data['tasks'][0][key]=value
            with self.subTest(key=key),self.assertRaises(v.InvalidReturn):self.validate()
            self.data['tasks'][0][key]=original
    def test_timezone_aware_timestamps_are_required(self):
        for value in ['2026-11-30','2026-11-30T12:00:00','not-a-date',None,123]:
            with self.subTest(value=value),self.assertRaises(v.InvalidReturn):v.timestamp(value,'date')
        v.timestamp('2026-11-30T12:00:00.123Z','date');v.timestamp(DATE,'date')
    def test_unexpected_fields_are_not_silently_imported(self):
        self.data['tasks'][0]['output_path']='../../old_mask.npy'
        with self.assertRaises(v.InvalidReturn):self.validate()
    def test_duplicate_json_keys_and_nonfinite_constants_fail(self):
        for raw in [b'{"x":1,"x":2}',b'{"x":NaN}',b'{"x":Infinity}',b'{"x":-Infinity}',b'notjson',b'\xff']:
            with self.subTest(raw=raw),self.assertRaises(v.InvalidReturn):v.strict_json(raw)
    def test_catalog_is_bound_to_exact_existing_case_camera_inventory(self):
        original=copy.deepcopy(self.catalog)
        for key,value in [('source_frame_index',999),('view_index',True),('source_kind','observed_initial'),('image_sha256','invalid')]:
            self.catalog=copy.deepcopy(original);self.catalog['tasks'][0][key]=value
            with self.subTest(key=key),self.assertRaises(v.InvalidReturn):self.validate()
    def test_staging_preserves_rasters_and_refuses_overwrite(self):
        import numpy as np
        from PIL import Image
        reviewed(self.data['tasks'][0],1)
        self.data['tasks'][1].update(status='draft',selected_pixels=3,mask_rle={'order':'row-major-yx','start_value':1,'counts':[3,61437]})
        report,rasters=self.validate();raw=json.dumps(self.data).encode()
        with tempfile.TemporaryDirectory(prefix='cs689_mask_validator_') as temporary:
            parent=Path(temporary);sentinel=parent/'old_mask.npy';sentinel.write_bytes(b'UNCHANGED_HISTORICAL_FIXTURE')
            stage=parent/'new';v.stage_return(stage,raw,self.raw,self.data,report,rasters)
            task_id=self.data['tasks'][0]['task_id'];npypath=stage/'reviewed_masks'/f'{task_id}.npy'
            mask=np.load(npypath,allow_pickle=False)
            self.assertEqual(mask.shape,(192,320));self.assertEqual(mask.dtype,np.uint8)
            self.assertEqual(mask.tobytes(),rasters[task_id])
            self.assertTrue(np.array_equal(np.asarray(Image.open(npypath.with_suffix('.png'))),mask*255))
            self.assertEqual(len(list((stage/'reviewed_masks').glob('*.npy'))),1)
            self.assertEqual((stage/'returned_review.json').read_bytes(),raw)
            self.assertEqual((stage/'catalog.json').read_bytes(),self.raw)
            self.assertEqual(json.loads((stage/'staging_status.json').read_text())['status'],'staged_proposals_only')
            before={str(p):v.sha_bytes(p.read_bytes()) for p in stage.rglob('*') if p.is_file()}
            with self.assertRaises(v.InvalidReturn):v.stage_return(stage,raw,self.raw,self.data,report,rasters)
            self.assertEqual(before,{str(p):v.sha_bytes(p.read_bytes()) for p in stage.rglob('*') if p.is_file()})
            self.assertEqual(sentinel.read_bytes(),b'UNCHANGED_HISTORICAL_FIXTURE')
    def test_staging_requires_an_existing_parent(self):
        report,rasters=self.validate()
        with tempfile.TemporaryDirectory(prefix='cs689_mask_validator_') as temporary:
            target=Path(temporary)/'absent'/'new'
            with self.assertRaises(v.InvalidReturn):v.stage_return(target,b'{}',self.raw,self.data,report,rasters)
            self.assertFalse(target.exists())


if __name__=='__main__':unittest.main()
