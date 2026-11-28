"""CPU-only six-call protocol contracts; no pretrained model is executed here."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from causal_guidance.sampling.paired import (
    CALLS, _numpy_rng_hash, compare_arrays, construct_pose_controls, run_paired, unpack_views, validate_paired_artifacts,
)


class PairedContracts(unittest.TestCase):
    def test_hold_preserves_current_absolute_pose_and_history_without_mutation(self):
        import numpy as np
        poses=np.arange(77,dtype=np.float64).reshape(11,7)
        original=poses.copy(); controls=construct_pose_controls(poses)
        np.testing.assert_array_equal(poses, original)
        np.testing.assert_array_equal(controls["replay"], original)
        np.testing.assert_array_equal(controls["hold"][:6], original[:6])
        np.testing.assert_array_equal(controls["hold"][6:],np.repeat(original[6:7],5,axis=0))
        controls["hold"][0,0]=-1
        np.testing.assert_array_equal(poses,original)

    def test_unpack_keeps_camera_height_bands_and_time_order(self):
        import torch
        packed=torch.empty(1,5,4,72,40)
        for view in range(3):
            for slot in range(5): packed[:,slot,:,view*24:(view+1)*24,:]=100*view+slot
        result=unpack_views(packed)
        self.assertEqual(tuple(result.shape),(3,5,4,24,40))
        for view in range(3):
            for slot in range(5): self.assertTrue(torch.all(result[view,slot]==100*view+slot).item())

    def test_comparison_requires_finite_arrays_and_detects_non_equivalence(self):
        import numpy as np
        x=np.zeros((3,2),dtype=np.float32)
        self.assertTrue(compare_arrays(x,x)["exact_equal"])
        self.assertFalse(compare_arrays(x,x+.01)["within_tolerance"])
        with self.assertRaises(ValueError): compare_arrays(x,np.full_like(x,np.nan))

    def test_pair_order_and_noise_diagnostic_only_change_declared_inputs(self):
        calls={name:(action,noise) for name,_,action,noise in CALLS}
        self.assertEqual(calls["paired_replay_A"],calls["swapped_replay_A"])
        self.assertEqual(calls["paired_hold_A"],calls["swapped_hold_A"])
        self.assertEqual(calls["paired_hold_A"][0],calls["independent_hold_B"][0])
        self.assertNotEqual(calls["paired_hold_A"][1],calls["independent_hold_B"][1])

    def test_numpy_rng_hash_includes_position_not_only_state_vector(self):
        import numpy as np
        rng=np.random.RandomState(31)
        state=rng.get_state()
        moved=(state[0],state[1],state[2]-1,state[3],state[4])
        self.assertNotEqual(_numpy_rng_hash(state),_numpy_rng_hash(moved))

    def test_no_allocation_fails_before_model_loading(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaisesRegex(RuntimeError,"Slurm allocation"): run_paired({},"/unused")

    def test_metadata_alone_cannot_satisfy_paired_completion(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td,"paired_metrics.json").write_text(json.dumps({"status":"completed","experiment_kind":"paired_unguided_diagnostic"}))
            with self.assertRaises(ValueError): validate_paired_artifacts(td)


if __name__=="__main__": unittest.main()
