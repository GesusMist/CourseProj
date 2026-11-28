"""Synthetic verifier fixtures only, never GPU/model evidence."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('guidance_gate',ROOT/'scripts/check_guidance_gate.py')
gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)


class GuidanceGateContracts(unittest.TestCase):
    def test_snapshot_digest_uses_archived_source_not_live_checkout(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'source.tar.gz';files={'src/a.py':b'a=1\n','scripts/z.py':b'z=2\n','annotations/cohort.json':b'{}'}
            with tarfile.open(p,'w:gz') as ar:
                for name,data in files.items():
                    info=tarfile.TarInfo(name);info.size=len(data);ar.addfile(info,io.BytesIO(data))
            h=hashlib.sha256()
            for name in ['src/a.py','scripts/z.py']:h.update(name.encode());h.update(files[name])
            output=gate.verify_snapshot(p,h.hexdigest(),'annotations/cohort.json',hashlib.sha256(b'{}').hexdigest())
            self.assertEqual(output['source_files'],2)
            with self.assertRaisesRegex(ValueError,'Source snapshot'):
                gate.verify_snapshot(p,'0'*64,'annotations/cohort.json',hashlib.sha256(b'{}').hexdigest())

    def test_artifact_byte_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td);files=['arrays.npz','guidance_diagnostics.json']+[f'{b}_view{v}.mp4' for b in ('a','b') for v in range(3)]
            artifacts=[]
            for name in files:
                path=folder/name;path.write_bytes(b'a')
                artifacts.append({'path':name,'bytes':1,'sha256':gate.sha(path)})
            record={'artifacts':artifacts,'arrays_sha256':gate.sha(folder/'arrays.npz')}
            self.assertEqual(len(gate.verify_artifacts(folder,record)),8)
            (folder/'a_view0.mp4').write_bytes(b'b')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):gate.verify_artifacts(folder,record)

    @staticmethod
    def gradient_fixture(path,zero=False):
        arrays={}
        for b in range(2):
            arrays[f'branch{b}_step']=np.array(30)
            arrays[f'branch{b}_latent_gradient']=np.full((1,5,4,72,40),0. if zero else .25,dtype=np.float32)
            arrays[f'branch{b}_clean_gradient']=np.full((1,5,4,72,40),.5,dtype=np.float32)
        np.savez_compressed(path,**arrays)
        losses={k:1. for k in ['anchor_a','anchor_b','anchor','pair','total']}
        branch=dict(gradient_rms=.25,clean_gradient_rms=.5,realized_delta_rms=.001,trust_bound=.001,
                    fraction_latents_changed=.2,status='applied')
        return dict(gradient_mode='exact_current_step',guidance_steps=[30],denoiser_evaluations=[52,52],
            guidance_records=[dict(step=30,gradient_mode='exact_current_step',loss_before=losses,loss_after=losses,
                                   branches=[dict(branch),dict(branch)])])

    def test_real_gradient_artifact_values_recomputed(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'g.npz';diag=self.gradient_fixture(p)
            result=gate.verify_gradient_artifact(p,diag)
            self.assertEqual(result['applied_updates_per_branch'],[1,1])
            self.assertEqual(result['gradient_arrays'][0]['latent_gradient_rms'],.25)
            self.gradient_fixture(p,zero=True)
            with self.assertRaisesRegex(ValueError,'identically zero'):gate.verify_gradient_artifact(p,diag)

    def test_claimed_update_outside_trust_region_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'g.npz';diag=self.gradient_fixture(p)
            diag['guidance_records'][0]['branches'][1]['realized_delta_rms']=.01
            with self.assertRaisesRegex(ValueError,'trust region'):gate.verify_gradient_artifact(p,diag)

    def test_failed_or_running_model_run_never_passes(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for status in ['running','oom','failed']:
                (p/'run.json').write_text(json.dumps({'status':status,'reason':'synthetic fixture'}))
                with self.assertRaisesRegex(ValueError,'Smoke is'):gate.verify_run(p)


if __name__=='__main__':unittest.main()
