"""synthetic_test_only: workflow guards with tiny fixtures and no network/GPU."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from causal_guidance import config as config_module
from causal_guidance import cli

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSET_SCRIPT = PROJECT_ROOT / "scripts/fetch_assets.py"
spec = importlib.util.spec_from_file_location("test_project_fetch_assets", str(ASSET_SCRIPT))
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)


def git_blob(content):
    return hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()


def fixture_case(case_id="fixture", scene_id="fixture_scene", split="dev"):
    # Eligible here exercises counting, but this object never enters real manifests.
    return {"case_id": case_id, "scene_id": scene_id, "episode_id": "fixture_episode",
            "dataset_version": "workflow_fixture_not_a_model_result", "history_indices": [0, 1],
            "history_timestamps": [0., .1], "future_indices": [2, 3], "future_timestamps": [.2, .3],
            "sampling_interval_seconds": .1, "camera_ids": ["external"], "view_order": ["external"],
            "image_size_hw": [3, 4], "image_transforms": [], "initial_state": [0.] * 7,
            "instruction": "fixture", "action_pairs": [{"pair_id": "replay_hold"}, {"pair_id": "opposite"}],
            "calibration_id": None, "mask_ids": [], "split": split, "eligibility": "eligible", "review_status": "unreviewed"}


class TestConfigBoundaries(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cs689_config_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.base = {"active_phase": 2, "experiment": "native_smoke", "split": "dev", "seeds": [123],
                     "repetitions": 2, "gpu_walltime_hours": 1., "phase2_gpu_hours_cap": 8.}

    def load(self, changes=None):
        value = dict(self.base)
        value.update(changes or {})
        path = self.root / "case.yaml"
        path.write_text(json.dumps(value))
        with mock.patch.object(config_module, "ROOT", self.root):
            return config_module.load_config(path)

    def test_package_root_is_project_root(self):
        self.assertEqual(config_module.ROOT, PROJECT_ROOT)

    def test_native_accepts_one_seed_and_rejects_unexecuted_extra_seeds(self):
        self.assertEqual(self.load()["seeds"], [123])
        for seeds in ([], [123, 456], ["123"]):
            with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "exactly one integer seed"):
                self.load({"seeds": seeds})

    def test_holdout_phase_and_weight_updates_are_blocked(self):
        for change in ({"active_phase": 3}, {"split": "test"}, {"allow_weight_updates": True}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(change)

    def test_native_reproduction_and_allocation_cap_guards(self):
        for change in ({"repetitions": 1}, {"gpu_walltime_hours": 9.}, {"gpu_walltime_hours": 0.}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(change)


class TestPilotPlanning(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cs689_plan_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root / "manifests").mkdir()
        (self.root / "manifests/test_cases.jsonl").write_text("")
        self.config = {"experiment": "locality_pilot", "manifest": "manifests/dev_cases.jsonl",
                       "seeds": [1, 2], "methods": ["M0", "B_anchor", "M2"]}
        self.write_cases([fixture_case()])

    def write_cases(self, cases):
        (self.root / "manifests/dev_cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))

    def plan(self):
        with mock.patch.object(cli, "ROOT", self.root):
            return cli.plan(self.config)

    def test_exact_case_pair_seed_method_counts(self):
        self.write_cases([fixture_case(), fixture_case("second", "second_scene")])
        planned = self.plan()
        self.assertEqual(planned["paired_runs"], 2 * 2 * 2 * 3)
        self.assertEqual(planned["branch_videos"], 48)
        self.assertEqual(planned["unique_scenes"], 2)

    def test_duplicate_case_seed_and_method_cannot_inflate_plan(self):
        self.write_cases([fixture_case(), fixture_case()])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.plan()
        self.write_cases([fixture_case()])
        for key, value in (("seeds", [1, 1]), ("methods", ["M0", "M0"])):
            original = self.config[key]
            self.config[key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Duplicate"):
                self.plan()
            self.config[key] = original

    def test_test_record_and_scene_overlap_are_rejected(self):
        self.write_cases([fixture_case(split="test")])
        with self.assertRaisesRegex(ValueError, "split"):
            self.plan()
        self.write_cases([fixture_case()])
        test_case = fixture_case("heldout", split="test")
        (self.root / "manifests/test_cases.jsonl").write_text(json.dumps(test_case) + "\n")
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.plan()


class TestPinnedAssetIdentity(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cs689_asset_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.storage = self.root / "storage"
        for folder in ("scripts", "docs/environment", "manifests"):
            (self.root / folder).mkdir(parents=True)
        (self.root / "scripts/fetch_assets.py").write_text(ASSET_SCRIPT.read_text())
        for stamp in ("setup_completed_job.txt", "assets_completed_job.txt"):
            (self.root / "docs/environment" / stamp).write_text("synthetic_test_only\n")
        for name, filenames in fetch.SOURCES.items():
            siblings = []
            for filename in filenames:
                content = ("fixture:" + name + ":" + filename).encode()
                path = self.storage / "assets" / name / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                siblings.append({"rfilename": filename, "size": len(content), "blobId": git_blob(content)})
            metadata = {"id": name.replace("--", "/"), "sha": "a" * 40, "siblings": siblings}
            (self.root / "docs/environment" / (name + ".json")).write_text(json.dumps(metadata))
        with mock.patch.object(fetch, "ROOT", self.root):
            self.records = [dict(r, status="verified_local") for r in fetch.asset_plan(self.storage)]
        self.write_manifest()
        self.config = {"project_storage": str(self.storage), "upstream_commit": "pinned"}

    def write_manifest(self):
        (self.root / "manifests/assets.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.records))

    def blockers(self):
        with mock.patch.object(cli, "ROOT", self.root), mock.patch.object(cli.subprocess, "check_output", side_effect=["pinned\n", ""]):
            return cli.native_blockers(self.config)

    def test_exact_identity_rejects_stale_revision_and_storage(self):
        self.assertEqual(self.blockers(), [])
        self.records[0]["revision"] = "b" * 40
        self.write_manifest()
        self.assertTrue(any("exact pinned" in b for b in self.blockers()))
        self.config["project_storage"] = str(self.root / "different_storage")
        self.assertTrue(any("active storage" in b for b in self.blockers()))

    def test_same_size_stale_metadata_is_rejected(self):
        path = Path(self.records[0]["path"])
        original = path.read_bytes()
        path.write_bytes(b"X" * len(original))
        self.assertTrue(any("metadata content mismatch" in b for b in self.blockers()))


class FakeResponse(io.BytesIO):
    def __init__(self, content, status=200, headers=None):
        super().__init__(content)
        self.status = status
        self.headers = headers or {}


class TestAssetPartialRecovery(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cs689_partial_test_")
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "small.bin"
        self.content = b"abcdef"
        self.record = {"path": str(self.path), "expected_bytes": 6, "url": "https://example.invalid/never-accessed",
                       "publisher_sha256": hashlib.sha256(self.content).hexdigest(), "git_blob_sha1": None}
        self.partial = self.path.with_name(self.path.name + ".partial")

    def test_complete_partial_validates_without_network(self):
        self.partial.write_bytes(self.content)
        with mock.patch.object(fetch.urllib.request, "urlopen") as network:
            result = fetch.stage(self.record)
        network.assert_not_called()
        self.assertEqual(result["status"], "verified_local")
        self.assertEqual(self.path.read_bytes(), self.content)

    def test_resume_valid_content_range_and_server_restart(self):
        for status, response_content, headers in ((206, b"def", {"Content-Range": "bytes 3-5/6"}), (200, self.content, {})):
            with self.subTest(status=status):
                if self.path.exists():
                    self.path.unlink()
                self.partial.write_bytes(b"abc")
                with mock.patch.object(fetch.urllib.request, "urlopen", return_value=FakeResponse(response_content, status, headers)):
                    self.assertEqual(fetch.stage(self.record)["status"], "verified_local")
                self.assertEqual(self.path.read_bytes(), self.content)

    def test_wrong_range_does_not_append_and_oversize_is_preserved(self):
        self.partial.write_bytes(b"abc")
        response = FakeResponse(b"def", 206, {"Content-Range": "bytes 2-4/6"})
        with mock.patch.object(fetch.urllib.request, "urlopen", return_value=response), self.assertRaisesRegex(ValueError, "Content-Range"):
            fetch.stage(self.record)
        self.assertEqual(self.partial.read_bytes(), b"abc")
        self.partial.write_bytes(b"oversized")
        with mock.patch.object(fetch.urllib.request, "urlopen") as network, self.assertRaisesRegex(ValueError, "Oversized"):
            fetch.stage(self.record)
        network.assert_not_called()
        self.assertEqual(self.partial.read_bytes(), b"oversized")

    def test_same_size_non_lfs_stale_file_is_not_verified(self):
        self.path.write_bytes(b"XXXXXX")
        self.record.update(publisher_sha256=None, git_blob_sha1=git_blob(self.content))
        with mock.patch.object(fetch.urllib.request, "urlopen") as network, self.assertRaisesRegex(ValueError, "Git blob mismatch"):
            fetch.stage(self.record)
        network.assert_not_called()


class TestEvaluationIntegrity(unittest.TestCase):
    def test_direct_pilot_campaign_routes_to_its_strict_validator(self):
        with tempfile.TemporaryDirectory(prefix="cs689_pilot_cli_") as temporary:
            directory=Path(temporary)
            config={"experiment":"locality_pilot","cohort":"fixture.json","stage":"pilot","split":"dev"}
            (directory/"run.json").write_text(json.dumps({"run_id":"pilot_fixture","status":"completed","config":config}))
            validator=types.ModuleType("validate_pilot_artifacts")
            validator.validate_pilot_artifacts=mock.Mock(return_value={"artifact_validation":"passed","pairs":18})
            output=io.StringIO()
            with mock.patch.dict("sys.modules", {validator.__name__:validator}), contextlib.redirect_stdout(output):
                result=cli.main(["evaluate","--runs",str(directory),"--split","dev"])
            report=json.loads(output.getvalue())
            self.assertEqual(result,0)
            validator.validate_pilot_artifacts.assert_called_once_with(directory.resolve())
            self.assertEqual(report["validated_completed_runs"],1)
            self.assertEqual(report["paired_method_comparison"],"available_per_validated_pilot_campaign")
            command=report["pilot_comparisons"][0]["analysis_command"]
            self.assertEqual(command[command.index("--runs")+1],str(directory.resolve()))
            self.assertEqual(report["integrity_failures"],[])

    def test_parent_directory_separates_smoke_and_individual_pilot_comparisons(self):
        with tempfile.TemporaryDirectory(prefix="cs689_pilot_parent_cli_") as temporary:
            root=Path(temporary)
            for name,stage,status in (("pilot_smoke","smoke","completed"),("pilot_a","pilot","completed"),
                                      ("pilot_b","pilot","completed"),("pilot_failed","pilot","oom")):
                directory=root/name;directory.mkdir()
                config={"experiment":"locality_pilot","cohort":"fixture.json","stage":stage,"split":"dev"}
                if stage == "smoke":
                    del config["experiment"]  # Historical real smoke schema.
                (directory/"run.json").write_text(json.dumps({"run_id":name,"status":status,"config":config}))
            validator=types.ModuleType("validate_pilot_artifacts")
            validator.validate_pilot_artifacts=mock.Mock(return_value={"artifact_validation":"passed"})
            output=io.StringIO()
            with mock.patch.dict("sys.modules", {validator.__name__:validator}), contextlib.redirect_stdout(output):
                cli.main(["evaluate","--runs",str(root),"--split","dev"])
            report=json.loads(output.getvalue())
            self.assertEqual(report["attempted_runs"],4)
            self.assertEqual(report["validated_completed_runs"],3)
            self.assertEqual([r["run_id"] for r in report["guidance_smoke_runs"]],["pilot_smoke"])
            self.assertEqual([r["run_id"] for r in report["pilot_comparisons"]],["pilot_a","pilot_b"])
            for comparison in report["pilot_comparisons"]:
                self.assertEqual(Path(comparison["path"]).name,comparison["run_id"])
                self.assertNotEqual(comparison["path"],str(root))
            self.assertEqual(validator.validate_pilot_artifacts.call_count,3)

    def test_stale_completion_is_not_validated_and_test_split_is_excluded(self):
        with tempfile.TemporaryDirectory(prefix="cs689_evaluate_test_") as temporary:
            root = Path(temporary)
            for run_id, split, status in (("valid", "dev", "completed"), ("stale", "dev", "completed"),
                                          ("heldout", "test", "completed"), ("failed", "dev", "oom")):
                directory = root / run_id
                directory.mkdir()
                (directory / "run.json").write_text(json.dumps({"run_id": run_id, "status": status, "config": {"split": split}}))
            adapter = types.ModuleType("causal_guidance.backbone.ctrl_world_adapter")
            def validate(path):
                if path.name == "stale":
                    raise ValueError("fixture missing artifact")
            adapter.validate_native_artifacts = mock.Mock(side_effect=validate)
            output = io.StringIO()
            with mock.patch.dict("sys.modules", {adapter.__name__: adapter}), contextlib.redirect_stdout(output):
                result = cli.main(["evaluate", "--runs", str(root), "--split", "dev"])
            self.assertEqual(result, 0)
            report = json.loads(output.getvalue())
            self.assertEqual(report["attempted_runs"], 3)
            self.assertEqual(report["recorded_completed_runs"], 2)
            self.assertEqual(report["validated_completed_runs"], 1)
            self.assertEqual(report["integrity_failures"][0]["run_id"], "stale")
            self.assertEqual(adapter.validate_native_artifacts.call_count, 2)


if __name__ == "__main__":
    unittest.main()
