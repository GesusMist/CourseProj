"""CPU contract tests for the fresh reproducer; no model, GPU, or downloads."""
import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

spec = importlib.util.spec_from_file_location("submission_reproduce", Path(__file__).with_name("reproduce.py"))
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)


class ReproduceTests(unittest.TestCase):
    def test_distances_exclude_slot_zero_and_weight_cameras_equally(self):
        a = np.zeros((3,3,3,2,2),np.float32)
        a[0] = np.array([.2,.4,.6],np.float32)[:,None,None,None]
        a[1] = np.array([0,.2,.2],np.float32)[:,None,None,None]
        masks={0:np.array([[1,0],[0,0]],np.uint8),1:np.ones((2,2),np.uint8)}
        rows=r.frame_metrics(a,a.copy(),np.zeros((3,3,2,2),np.float32),masks)
        summary=next(x for x in r.summarize_frames(rows) if x['view_scope']=='both_external_equal')
        self.assertAlmostEqual(summary['Dobs'],.35,places=7)
        self.assertAlmostEqual(summary['Dself'],.25,places=7)
        self.assertAlmostEqual(summary['R0'],.1,places=7)
        self.assertEqual(summary['pair_gap'],0)

    def test_branch_gap_and_initial_offset_have_distinct_meaning(self):
        a=np.full((3,5,3,2,2),.8,np.float32); b=np.full_like(a,.2)
        rows=r.frame_metrics(a,b,np.zeros((3,3,2,2),np.float32),{v:np.ones((2,2),bool) for v in (0,1)})
        for row in r.summarize_frames(rows):
            self.assertAlmostEqual(row['Dobs'],.5,places=7)
            self.assertAlmostEqual(row['pair_gap'],.6,places=7)
            self.assertAlmostEqual(row['R0'],.5,places=7)
            self.assertEqual(row['Dself'],0)

    def test_long_intervals_and_stitching_drop_later_slot_zero(self):
        chunks=[np.full((3,5,3,2,2),k/10,np.float32) for k in range(6)]
        stitched,seams=r.stitch_chunks(chunks)
        self.assertEqual(stitched.shape,(3,25,3,2,2)); self.assertEqual(len(seams),5)
        np.testing.assert_array_equal(stitched[:,5],chunks[1][:,1])
        rows=r.frame_metrics(stitched,stitched,np.zeros((3,3,2,2),np.float32),{v:np.ones((2,2),bool) for v in (0,1)})
        summaries={x['interval']:x for x in r.summarize_frames(rows) if x['view_scope']=='both_external_equal'}
        self.assertEqual(summaries['first_four_future']['Dobs'],0)
        self.assertAlmostEqual(summaries['later_twenty_future']['Dobs'],.3,places=7)
        self.assertAlmostEqual(summaries['all_future']['Dobs'],.25,places=7)

    def test_branch_history_is_independent_and_uses_generated_endpoints(self):
        initial=np.zeros((1,4,72,40),np.float32); poses=np.zeros((25,7),np.float64)
        a=r.initialize_branch(initial,poses[0],14); b=r.initialize_branch(initial,poses[0],14)
        for k in range(3):
            a=r.append_endpoint(a,np.full_like(initial,k+1),poses[4*(k+1)],k)
            b=r.append_endpoint(b,np.full_like(initial,-k-1),poses[4*(k+1)],k)
        aa=r.prepare_chunk(a,poses,3); bb=r.prepare_chunk(b,poses,3)
        self.assertFalse(np.array_equal(aa['condition_latents'],bb['condition_latents']))
        self.assertFalse(np.array_equal(aa['history_latents'],bb['history_latents']))
        self.assertEqual(a.chunks_completed,3); self.assertEqual(b.chunks_completed,3)
        self.assertTrue((initial==0).all())

    @staticmethod
    def control(active=False):
        gradients={f'branch{b}_{k}':np.array(30 if k=='step' else [1.],dtype=np.float32)
                   for b in (0,1) for k in ('step','latent_gradient','clean_gradient')} if active else {}
        records=[dict(branches=[dict(status='applied',realized_delta_rms=.001) for _ in range(2)]) for _ in range(3)] if active else []
        return dict(native={'generated_a':np.array([.1,.2],np.float32)},gradients=gradients,
                    diagnostics=dict(method='B_anchor' if active else 'M0',denoising_seconds=1.,guidance_records=records))

    def test_controls_allow_only_method_and_runtime_metadata_difference(self):
        a=self.control(True); b=copy.deepcopy(a); b['diagnostics'].update(method='M2',denoising_seconds=2.)
        self.assertTrue(r.assert_control(a,b,True)['passed'])
        b['native']['generated_a'][0]+=.01
        with self.assertRaises(RuntimeError):r.assert_control(a,b,True)

    def test_zero_control_requires_active_updates_and_gradient_evidence(self):
        a=self.control(True); a['gradients']={}
        with self.assertRaises(RuntimeError):r.assert_control(a,copy.deepcopy(a),True)
        a=self.control(True); a['diagnostics']['guidance_records'][0]['branches'][0]['status']='skipped'
        with self.assertRaises(RuntimeError):r.assert_control(a,copy.deepcopy(a),True)

    def test_video_lfs_pointer_requires_materialized_matching_content(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); video=root/'test.mp4'; content=b'fake-test-only-video'
            pointer=f'version https://git-lfs.github.com/spec/v1\noid sha256:{hashlib.sha256(content).hexdigest()}\nsize {len(content)}\n'.encode()
            with patch.object(r,'git_file',return_value=pointer):
                video.write_bytes(content);self.assertEqual(r.verify_video(root,video),hashlib.sha256(content).hexdigest())
                video.write_bytes(pointer)
                with self.assertRaises(ValueError):r.verify_video(root,video)

    def test_hashes_reject_same_size_stale_content(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model';path.write_bytes(b'abc')
            pin=dict(size_bytes=3,sha256=hashlib.sha256(b'abc').hexdigest(),git_blob_sha1=hashlib.sha1(b'blob 3\0abc').hexdigest())
            r.verify_file(path,pin);path.write_bytes(b'abd')
            with self.assertRaises(ValueError):r.verify_file(path,pin)

    def test_regular_git_video_blob_is_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);video=root/'example.mp4';content=b'ordinary-git-video-test-fixture'
            video.write_bytes(content)
            with patch.object(r,'git_file',return_value=content):
                self.assertEqual(r.verify_video(root,video),hashlib.sha256(content).hexdigest())
                video.write_bytes(content[:-1]+b'X')
                with self.assertRaises(ValueError):r.verify_video(root,video)

    def test_mask_validation_preserves_broad_binary_support(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'mask.npy';np.save(path,np.ones((192,320),np.uint8))
            self.assertEqual(r.load_mask(path).mean(),1)
            np.save(path,np.full((192,320),2,np.uint8))
            with self.assertRaises(ValueError):r.load_mask(path)

    def test_model_manifest_does_not_require_mask_download_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);entries=[]
            for index in range(20):
                path=root/f'model{index}';path.write_bytes(bytes([index]))
                entries.append(dict(relative_path=f'assets/model{index}',size_bytes=1,sha256=r.sha(path)))
            pins=r.verify_downloads(dict(schema_version=1,models=entries),root)
            self.assertEqual(len(pins),20)

    def test_paths_and_existing_outputs_are_rejected_before_work(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with self.assertRaises(ValueError):r.contained(root,'../escape')
            with self.assertRaises(FileExistsError):r.build_plan(argparse.Namespace(output=root))

    def test_plan_mode_never_calls_runner_or_creates_output(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/'new';args=['--study','short','--upstream',folder,'--assets',folder,'--masks',folder,'--output',str(out),'--plan']
            with patch.object(r,'build_plan',return_value={'kind':'test_plan'}),patch.object(r,'run') as execute,contextlib.redirect_stdout(io.StringIO()) as stdout:
                r.main(args)
            execute.assert_not_called();self.assertFalse(out.exists())
            self.assertEqual(json.loads(stdout.getvalue())['kind'],'test_plan')

    def test_cli_requires_explicit_mode_and_imports_no_torch(self):
        program="import runpy,sys; runpy.run_path(sys.argv[1],run_name='import_test'); assert 'torch' not in sys.modules"
        subprocess.run([sys.executable,'-B','-c',program,str(Path(r.__file__))],check=True)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as error:r.main(['--study','short','--upstream','.','--assets','.','--masks','.','--output','unused'])
        self.assertEqual(error.exception.code,2)


if __name__=='__main__':unittest.main()
