"""Synthetic tests of provenance and source-access boundaries, not model results."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image

from causal_guidance.data import pilot_inputs as inputs


class ExpansionInputContracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.current = np.array([.45, .1, .3, -3., .02, .04, 0.])
        self.case = dict(case_id="snapshot_0001", episode_id="0001", start_idx=0,
                         dataset_root="dataset", annotation_path="annotation.json",
                         candidate_manifest="candidates.jsonl", selected_view=0,
                         mask_path="mask.npy", action_family="opposite_native_x",
                         translation_magnitude_m=.03, factual_reference_validated=False,
                         source_role="official_new_setup_initial_snapshot", nominal_source_fps=4.)
        (self.root / "dataset").mkdir()
        self.frame = np.zeros((192, 320, 3), np.uint8)
        self.frame[..., 1] = 51
        self.case["initial_image_paths"] = []
        videos = []
        candidate_videos = []
        for view in range(3):
            video = self.root / "dataset" / f"view{view}.mp4"
            video.write_bytes(b"synthetic_reader_fixture")
            png = f"view{view}.png"
            Image.fromarray(self.frame).save(self.root / png)
            self.case["initial_image_paths"].append(png)
            videos.append({"video_path": video.name})
            candidate_videos.append({"sha256": inputs.file_hash(video)})
        # Unverified future states deliberately cannot be converted to numbers.
        self.annotation = dict(episode_id="0001", texts=["fixture"], videos=videos,
                               states=[self.current.tolist(), ["unverified future"]])
        self.annotation_path = self.root / "dataset/annotation.json"
        self.annotation_path.write_text(json.dumps(self.annotation))
        self.candidate = dict(case_id=self.case["case_id"], episode_id="0001", observed_initial_index=0,
                              annotation_sha256=inputs.file_hash(self.annotation_path), videos=candidate_videos)
        self.case["annotation_sha256"] = self.candidate["annotation_sha256"]
        self.write_candidate()
        mask = np.zeros((192, 320), np.uint8)
        mask[20:160, 5:29] = 1
        np.save(self.root / "mask.npy", mask)
        self.case["mask_sha256"] = inputs.file_hash(self.root / "mask.npy")
        self.read_indices = []

    def write_candidate(self):
        for key in ("source_role", "action_family", "factual_reference_validated", "dataset_root", "annotation_path"):
            self.candidate[key] = self.case[key]
        (self.root / "candidates.jsonl").write_text(json.dumps(self.candidate) + "\n")

    def reader(self, path):
        owner = self

        class Batch:
            def __init__(self, indices):
                self.indices = indices

            def asnumpy(self):
                return np.repeat(owner.frame[None], len(self.indices), axis=0)

        class Reader:
            def get_batch(self, indices):
                owner.read_indices.append(list(indices))
                return Batch(indices)

        return Reader()

    def load(self):
        return inputs.load_observations(self.root, self.case, video_reader=self.reader)

    def test_opposite_controls_preserve_history_orientation_and_gripper(self):
        controls = inputs.opposite_x_controls(self.current, .03)
        for name, sign in [("replay", 1), ("hold", -1)]:
            value = controls[name]
            np.testing.assert_array_equal(value[:7], np.repeat(self.current[None], 7, axis=0))
            np.testing.assert_allclose(value[6:, 0], self.current[0] + sign * np.arange(5) * .03 / 4)
            np.testing.assert_array_equal(value[:, 1:], np.repeat(self.current[None, 1:], 11, axis=0))

    def test_snapshot_reads_only_initial_and_never_creates_factual_target(self):
        value = self.load()
        self.assertEqual(self.read_indices, [[0], [0], [0]])
        self.assertNotIn("factual_reference", value["arrays"])
        self.assertNotIn("reference_original_uint8", value["arrays"])
        self.assertEqual(value["arrays"]["initial_original_uint8"].shape, (3, 192, 320, 3))
        self.assertFalse(value["metadata"]["factual_reference_validated"])
        self.assertEqual(value["metadata"]["branch_labels"]["b"], "negative native x")

    def test_snapshot_rejects_later_frame_or_factual_promotion(self):
        for changes in [dict(start_idx=1), dict(factual_reference_validated=True),
                        dict(factual_reference_validated="false")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                inputs.prepare_pose_inputs(self.annotation, dict(self.case, **changes))

    def test_recorded_window_keeps_original_targets_and_aligned_controls(self):
        self.case.update(action_family="replay_hold", factual_reference_validated=True,
                         source_role="recorded_droid_trajectory", nominal_source_fps=5.)
        self.annotation["states"] = [list(self.current + np.array([i*.01, 0, 0, 0, 0, 0, 0])) for i in range(5)]
        self.annotation_path.write_text(json.dumps(self.annotation))
        self.candidate["annotation_sha256"] = inputs.file_hash(self.annotation_path)
        self.case["annotation_sha256"] = self.candidate["annotation_sha256"]
        self.write_candidate()
        value = self.load()
        self.assertEqual(self.read_indices, [list(range(5))] * 3)
        self.assertEqual(value["arrays"]["factual_reference"].shape, (3, 5, 3, 192, 320))
        np.testing.assert_allclose(value["controls"]["replay"][6:], self.annotation["states"])
        np.testing.assert_allclose(value["controls"]["hold"][6:], np.repeat(self.current[None], 5, axis=0))

    def test_source_and_review_tampering_are_rejected(self):
        self.annotation_path.write_text(self.annotation_path.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "annotation changed"):
            self.load()
        self.candidate["annotation_sha256"] = inputs.file_hash(self.annotation_path)
        self.case["annotation_sha256"] = self.candidate["annotation_sha256"]
        self.write_candidate()
        Image.fromarray(255 - self.frame).save(self.root / self.case["initial_image_paths"][0])
        with self.assertRaisesRegex(ValueError, "audited input"):
            self.load()

    def test_initial_source_cannot_be_relabelled_as_factual_in_cohort_alone(self):
        self.case.update(source_role="recorded_droid_trajectory", action_family="replay_hold",
                         factual_reference_validated=True)
        with self.assertRaisesRegex(ValueError, "source contract differs"):
            self.load()

    def test_opposite_control_bounds_reject_nonfinite_and_large_requests(self):
        for magnitude in [0., -.01, .1, float("nan")]:
            with self.subTest(magnitude=magnitude), self.assertRaises(ValueError):
                inputs.opposite_x_controls(self.current, magnitude)
        with self.assertRaises(ValueError):
            inputs.opposite_x_controls(np.zeros(6), .03)

    def test_expansion_rejects_clipping_before_encoding(self):
        data = self.load()
        agent = mock.Mock()
        agent.state_p01 = np.array([0., -1., -1., -4., -1., -1., -1.])
        agent.state_p99 = np.array([.46, 1., 1., 4., 1., 1., 1.])
        agent.normalize_bound = lambda value, low, high: np.clip((value-low)/(high-low)*2-1, -1, 1)
        for shape in ((7,), (1, 7)):
            agent.state_p01 = agent.state_p01.reshape(shape)
            agent.state_p99 = agent.state_p99.reshape(shape)
            with self.subTest(shape=shape), mock.patch.object(inputs, "load_observations", return_value=data), \
                    self.assertRaisesRegex(ValueError, "would clip"):
                inputs.prepare_extended_inputs(agent, self.case, 0, self.root / "cache", self.root)
            agent.model.pipeline.vae.encode.assert_not_called()

    def test_full_cpu_encoding_accepts_native_row_bounds_without_action_changes(self):
        import torch
        data = self.load()
        low = np.array([0., -1., -1., -4., -1., -1., -1.])
        high = np.array([1., 1., 1., 4., 1., 1., 1.])
        normalizer = lambda value, lo, hi: np.clip(2 * (value-lo)/(hi-lo+1e-8)-1, -1, 1)
        def encode(rgb):
            self.assertEqual(tuple(rgb.shape), (1, 3, 192, 320))
            self.assertEqual(rgb.device.type, "cpu")
            return SimpleNamespace(latent_dist=SimpleNamespace(
                sample=lambda generator: torch.randn((1, 4, 24, 40), generator=generator)))
        vae = SimpleNamespace(encode=mock.Mock(side_effect=encode),
                              config=SimpleNamespace(scaling_factor=.18215))
        agent = SimpleNamespace(device="cpu", dtype=torch.float32, normalize_bound=normalizer,
                                model=SimpleNamespace(pipeline=SimpleNamespace(vae=vae)))
        outputs = []
        for shape in ((7,), (1, 7)):
            agent.state_p01, agent.state_p99 = low.reshape(shape), high.reshape(shape)
            folder = self.root / ("flat" if len(shape) == 1 else "native_row")
            with mock.patch.object(inputs, "load_observations", return_value=data):
                output = inputs.prepare_extended_inputs(agent, self.case, 0, folder, self.root)
            self.assertEqual(output["condition"].shape, (1, 4, 72, 40))
            self.assertEqual(output["history"].shape, (1, 6, 4, 72, 40))
            self.assertEqual(output["noise"].shape, (1, 5, 4, 72, 40))
            with np.load(folder / "inputs.npz") as cached:
                self.assertNotIn("factual_reference", cached.files)
                self.assertNotIn("reference_original_uint8", cached.files)
                for name, value in data["controls"].items():
                    np.testing.assert_array_equal(cached[name + "_requested_poses"], value)
                    np.testing.assert_array_equal(cached[name + "_effective_poses"], normalizer(value, low, high))
                outputs.append({key: cached[key] for key in cached.files})
        self.assertEqual(vae.encode.call_count, 6)
        for key in outputs[0]:
            np.testing.assert_array_equal(outputs[0][key], outputs[1][key])

    def test_malformed_native_bounds_fail_before_encoding(self):
        data = self.load()
        for low, high in [(np.zeros((7, 1)), np.ones((7, 1))),
                          (np.zeros(6), np.ones(6)),
                          (np.full((1, 7), np.nan), np.ones((1, 7))),
                          (np.ones((1, 7)), np.zeros((1, 7)))]:
            agent = mock.Mock(state_p01=low, state_p99=high)
            with self.subTest(shape=low.shape), mock.patch.object(inputs, "load_observations", return_value=data), \
                    self.assertRaisesRegex(ValueError, "bounds"):
                inputs.prepare_extended_inputs(agent, self.case, 0, self.root / "cache", self.root)
            agent.model.pipeline.vae.encode.assert_not_called()


if __name__ == "__main__":
    unittest.main()
