"""CPU-only wrapper fixtures: mocked sampling is never model evidence."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("expansion_run_pilot", ROOT / "scripts/run_pilot.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture_inputs(validated):
    metadata = dict(factual_reference_validated=validated,
        source_role="recorded_droid_trajectory" if validated else "official_new_setup_initial_snapshot",
        action_family="replay_hold" if validated else "opposite_native_x",
        branch_labels={"a": "replay", "b": "hold"} if validated else {"a": "positive native x", "b": "negative native x"},
        nominal_source_fps=5. if validated else 4., physical_timing_verified=False,
        input_reviewer_type="assistant", candidate_manifest_sha256="c" * 64,
        source_annotation_sha256="d" * 64, display_fps=5)
    if not validated:
        metadata["translation_magnitude_m"] = .03
    mask = np.zeros((192, 320), bool); mask[20:140, 5:30] = True
    arrays = {}
    if validated:
        arrays["factual_reference"] = np.full((3, 5, 3, 192, 320), .25, np.float32)
    return dict(condition="condition_fixture", history="history_fixture", noise="noise_fixture",
        initial=np.zeros((3, 3, 192, 320), np.float32), mask=mask,
        controls={"replay": np.zeros((11, 7)), "hold": np.ones((11, 7))},
        arrays=arrays, metadata=metadata, matched={"noise_sha256": "n" * 64},
        encoding_seed=123, noise_seed=456, original_instruction="synthetic fixture")


class ExpansionRunnerContracts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = dict(case_id="snapshot_0001", episode_id="0001", start_idx=0,
                         scene_id="shared_setup", selected_view=0)
        self.agent = SimpleNamespace(device=torch.device("cpu"),
            model=SimpleNamespace(pipeline=SimpleNamespace(vae="decoder_fixture", scheduler=SimpleNamespace(config={"prediction_type": "v_prediction"}))))

    def execute_fixture(self, inputs, folder="pair"):
        latents = torch.from_numpy(np.zeros((3, 5, 4, 24, 40), np.float32))
        decoded = torch.from_numpy(np.zeros((3, 5, 3, 192, 320), np.float32))
        result = dict(latents_a=latents, latents_b=latents.clone(),
                      diagnostics={"evidence_type": "synthetic_fixture_only"}, gradient_evidence={})
        with ExitStack() as stack:
            for name in ("empty_cache", "reset_peak_memory_stats", "synchronize"):
                stack.enter_context(mock.patch.object(torch.cuda, name))
            stack.enter_context(mock.patch.object(torch.cuda, "max_memory_allocated", return_value=0))
            stack.enter_context(mock.patch.object(torch.cuda, "max_memory_reserved", return_value=0))
            sampler = stack.enter_context(mock.patch("causal_guidance.sampling.guided.sample_guided_pair", return_value=result))
            decoder = stack.enter_context(mock.patch("causal_guidance.backbone.ctrl_world_adapter.decode_views", return_value=decoded))
            stack.enter_context(mock.patch("mediapy.write_video", side_effect=lambda p, *args, **kwargs: Path(p).write_bytes(b"CPU fixture only")))
            stack.enter_context(mock.patch("mediapy.read_video", return_value=np.zeros((5, 192, 320, 3), np.uint8)))
            stack.enter_context(redirect_stdout(io.StringIO()))
            record = runner.execute_pair(self.agent, inputs, self.case, 0, "M0", {}, self.root / folder,
                                         {"evidence_type": "synthetic_cpu_wrapper_test_only"})
        return record, sampler, decoder

    def test_explicit_dataset_root_routes_to_extended_preparer(self):
        case = dict(self.case, dataset_root="dataset")
        with mock.patch("causal_guidance.data.pilot_inputs.prepare_extended_inputs", return_value=mock.sentinel.inputs) as prepare:
            result = runner.prepare_inputs(mock.sentinel.agent, case, 7, self.root / "cache")
        self.assertIs(result, mock.sentinel.inputs)
        prepare.assert_called_once_with(mock.sentinel.agent, case, 7, self.root / "cache", runner.ROOT)

    def test_recorded_pair_preserves_factual_array_and_source_metadata(self):
        inputs = fixture_inputs(True)
        record, sampler, decoder = self.execute_fixture(inputs)
        self.assertEqual(record["status"], "completed")
        with np.load(self.root / "pair/arrays.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["factual_reference"], inputs["arrays"]["factual_reference"])
        for key, value in inputs["metadata"].items():
            self.assertEqual(record[key], value)
        sampler.assert_called_once()
        self.assertNotIn("factual_reference", sampler.call_args.kwargs)
        np.testing.assert_array_equal(sampler.call_args.args[6].numpy(), inputs["initial"])
        self.assertEqual(decoder.call_count, 2)
        self.assertEqual(len(list((self.root / "pair").glob("*.mp4"))), 6)

    def test_snapshot_pair_omits_factual_arrays_and_preserves_branch_semantics(self):
        inputs = fixture_inputs(False)
        record, sampler, _ = self.execute_fixture(inputs)
        with np.load(self.root / "pair/arrays.npz", allow_pickle=False) as saved:
            self.assertNotIn("factual_reference", saved.files)
            self.assertNotIn("reference_original_uint8", saved.files)
            self.assertEqual(saved["generated_a"].shape, (3, 5, 3, 192, 320))
        self.assertFalse(record["factual_reference_validated"])
        self.assertEqual(record["branch_labels"], {"a": "positive native x", "b": "negative native x"})
        self.assertEqual(record["source_role"], "official_new_setup_initial_snapshot")
        self.assertEqual(record["action_family"], "opposite_native_x")
        self.assertEqual(record["translation_magnitude_m"], .03)
        self.assertFalse(record["physical_timing_verified"])
        sampler.assert_called_once()

    def test_ineligible_supplied_target_fails_before_sampling_or_cuda(self):
        for key in ("factual_reference", "reference_original_uint8"):
            with self.subTest(key=key):
                inputs = fixture_inputs(False); inputs["arrays"][key] = np.zeros(1)
                folder = self.root / key
                with mock.patch("causal_guidance.sampling.guided.sample_guided_pair") as sampler, \
                     mock.patch.object(torch.cuda, "empty_cache") as cuda:
                    with self.assertRaisesRegex(ValueError, "must not carry factual targets"):
                        runner.execute_pair(self.agent, inputs, self.case, 0, "M0", {}, folder, {})
                sampler.assert_not_called(); cuda.assert_not_called()
                record = json.loads((folder / "pair.json").read_text())
                self.assertEqual(record["status"], "failed")
                self.assertFalse((folder / "arrays.npz").exists())

    def test_validated_source_without_target_fails_before_sampling(self):
        inputs = fixture_inputs(True); inputs["arrays"].clear()
        with mock.patch("causal_guidance.sampling.guided.sample_guided_pair") as sampler:
            with self.assertRaises(KeyError):
                runner.execute_pair(self.agent, inputs, self.case, 0, "M0", {}, self.root / "missing", {})
        sampler.assert_not_called()

    def test_main_deduplicates_archived_inputs_and_persists_cache_metadata(self):
        for name in ("src", "scripts", "configs", "protocols", "annotations", "dataset", "inputs", "docs/environment"):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        (self.root / "scripts/fixture.py").write_text("# synthetic snapshot fixture\n")
        (self.root / "dataset/annotation.json").write_text('{"episode_id":"0001"}')
        (self.root / "annotations/candidates.jsonl").write_text('{"case_id":"fixture"}\n')
        images = []
        for view in range(3):
            path = f"inputs/view{view}.png"; (self.root / path).write_bytes(b"archive fixture only"); images.append(path)
        mask = fixture_inputs(False)["mask"]
        np.save(self.root / "annotations/mask.npy", mask)
        common = dict(self.case, dataset_root="dataset", annotation_path="annotation.json",
            candidate_manifest="annotations/candidates.jsonl", initial_image_paths=images,
            mask_path="annotations/mask.npy", mask_sha256=runner.sha(self.root / "annotations/mask.npy"))
        cases = [dict(common, case_id=f"snapshot_{index}") for index in range(2)]
        (self.root / "annotations/cohort.json").write_text(json.dumps({"cases": cases}))
        config = dict(active_phase=2, experiment="synthetic_wrapper_only", split="dev", stage="pilot",
                      cohort="annotations/cohort.json", methods=["M0"], seeds=[0], guidance={})
        (self.root / "configs/fixture.yaml").write_text(yaml.safe_dump(config))
        native = self.root / "results/milestone2/2bd76594ca8e5b086ea8/native_metrics.json"
        native.parent.mkdir(parents=True); native.write_text('{"frozen_state_sha256":"fixture_frozen"}')
        (self.root / "docs/environment/requirements.lock.txt").write_text("synthetic fixture\n")
        storage = self.root / "storage"; (storage / "results/milestone2").mkdir(parents=True)
        metadata = fixture_inputs(False)["metadata"]

        def prepare(agent, case, seed, folder):
            folder.mkdir(parents=True)
            np.savez_compressed(folder / "inputs.npz", synthetic_fixture=np.zeros(1))
            return fixture_inputs(False)

        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(runner, "ROOT", self.root))
            stack.enter_context(mock.patch.object(runner, "prepare_inputs", side_effect=prepare))
            execute = stack.enter_context(mock.patch.object(runner, "execute_pair", return_value={"status": "completed"}))
            stack.enter_context(mock.patch("causal_guidance.backbone.ctrl_world_adapter.load_native_agent", return_value=(self.agent, None)))
            stack.enter_context(mock.patch("causal_guidance.backbone.ctrl_world_adapter.frozen_state_digest", return_value="fixture_frozen"))
            stack.enter_context(mock.patch.dict("os.environ", {"SLURM_JOB_ID": "synthetic_fixture", "PROJECT_STORAGE": str(storage)}))
            stack.enter_context(mock.patch("sys.argv", ["run_pilot.py", "--config", "configs/fixture.yaml"]))
            stack.enter_context(mock.patch.object(torch.cuda, "is_available", return_value=True))
            stack.enter_context(mock.patch.object(torch.cuda, "get_device_name", return_value="CPU mocked GPU"))
            for name in ("synchronize", "manual_seed_all", "empty_cache"):
                stack.enter_context(mock.patch.object(torch.cuda, name))
            stack.enter_context(mock.patch("signal.signal"))
            stack.enter_context(mock.patch("mediapy.set_ffmpeg"))
            stack.enter_context(mock.patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="unused"))
            stack.enter_context(redirect_stdout(io.StringIO()))
            runner.main()
        self.assertEqual(execute.call_count, 2)
        campaign = next((storage / "results/milestone2").glob("pilot_*"))
        with tarfile.open(campaign / "source_snapshot.tar.gz") as archive:
            names = [m.name for m in archive.getmembers() if m.isfile()]
        self.assertEqual(len(names), len(set(names)))
        for name in ["annotations/candidates.jsonl", "dataset/annotation.json", "annotations/mask.npy", *images]:
            self.assertEqual(names.count(name), 1)
        for case in cases:
            folder = campaign / "inputs" / f"{case['case_id']}_seed0"
            provenance = json.loads((folder / "provenance.json").read_text())
            for key, value in metadata.items():
                self.assertEqual(provenance[key], value)
            self.assertEqual(provenance["inputs_sha256"], runner.sha(folder / "inputs.npz"))
            self.assertIn("only the provided initial frame/state", provenance["future_reference_usage"])
        self.assertEqual(json.loads((campaign / "run.json").read_text())["status"], "completed")


if __name__ == "__main__":
    unittest.main()
