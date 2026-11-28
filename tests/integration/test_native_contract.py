"""CPU-only adapter contract tests; these do not execute a pretrained model."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from causal_guidance.backbone.ctrl_world_adapter import (
    decode_views, frozen_state_digest, validate_native_artifacts,
)
from causal_guidance.sampling.native import run_native


class NativeContracts(unittest.TestCase):
    def test_no_allocation_refuses_before_model_loading(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "Slurm allocation"):
                run_native({}, "/unused")

    def test_missing_or_incomplete_native_metadata_cannot_resume(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                validate_native_artifacts(td)
            Path(td, "native_metrics.json").write_text(json.dumps({"status": "completed"}))
            with self.assertRaises(ValueError):
                validate_native_artifacts(td)

    def test_sequence_safe_calls_never_cross_cameras(self):
        import torch
        class ToyVAE:
            config = SimpleNamespace(scaling_factor=1.0)
            def __init__(self): self.calls = []
            def decode(self, x, num_frames):
                self.calls.append((x[:, 0, 0, 0].tolist(), num_frames))
                return SimpleNamespace(sample=x[:, :3])
        z = torch.arange(15).reshape(3, 5, 1, 1, 1).expand(3, 5, 4, 1, 1).float()
        vae = ToyVAE()
        safe = decode_views(vae, z, "sequence_safe", 7)
        self.assertEqual(vae.calls, [(list(map(float, range(i, i+5))), 5) for i in (0,5,10)])
        vae.calls.clear()
        legacy = decode_views(vae, z, "legacy_upstream", 7)
        self.assertEqual([n for _, n in vae.calls], [7, 7, 1])
        self.assertTrue(torch.equal(safe, legacy))  # toy has no temporal interaction
        self.assertEqual(vae.calls[0][0], list(map(float, range(7))))

    def test_frozen_digest_detects_buffer_mutation_and_gradients(self):
        import torch
        model = torch.nn.Linear(3, 2).eval().requires_grad_(False)
        model.register_buffer("counter", torch.zeros(1))
        first = frozen_state_digest(model)
        model.counter.add_(1)
        self.assertNotEqual(first, frozen_state_digest(model))
        model.weight.requires_grad_(True)
        with self.assertRaises(RuntimeError): frozen_state_digest(model)


if __name__ == "__main__":
    unittest.main()
