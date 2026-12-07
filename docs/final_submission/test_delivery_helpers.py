"""Small stdlib checks for delivery wrappers; no model imports or suite reruns."""

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


wrapper = load("build_native_evidence")
portable = load("validate_portable")
extractor = load("extract_delivery")
source_wrapper = load("build_source_delivery")


def tar_bytes(entries):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, data, kind in entries:
            entry = tarfile.TarInfo(name)
            entry.type = kind
            entry.size = len(data) if kind == tarfile.REGTYPE else 0
            if kind == tarfile.SYMTYPE:
                entry.linkname = "/tmp/outside"
            archive.addfile(entry, io.BytesIO(data) if entry.isfile() else None)
    return output.getvalue()


class EvidenceWrapperChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "checkout"
        (self.root / "scripts").mkdir(parents=True)
        (self.root / "src").mkdir()
        shutil.copyfile(ROOT / "scripts/package_final_submission.py", self.root / "scripts/package_final_submission.py")
        (self.root / "src/a.py").write_text("answer = 42\n")
        self.packager = wrapper.load_packager(self.root)
        self.folder = self.root / "results/milestone2/example"
        self.folder.mkdir(parents=True)
        content = b"answer = 41\n"
        self.sources = {"src/a.py": hashlib.sha256(content).hexdigest()}
        (self.folder / "source_manifest.json").write_text(json.dumps(self.sources))
        (self.folder / "source_snapshot.tar.gz").write_bytes(tar_bytes([("src/a.py", content, tarfile.REGTYPE)]))
        records = [{"path": str(p.relative_to(self.root)), "bytes": p.stat().st_size,
                    "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(self.folder.iterdir())]
        self.selection = self.root / "selection.json"
        self.selection.write_text(json.dumps({"status": "ready", "files": [r["path"] for r in records], "file_records": records}))
        self.args = argparse.Namespace(root=self.root, include_manifest=self.selection, external_root=[],
                                       output=Path(self.temp.name) / "native.zip", max_file_bytes=2**20,
                                       max_total_bytes=4*2**20, list=False)

    def test_pinned_snapshot_round_trip_independent_verification_and_no_clobber(self):
        built = wrapper.build(self.args, self.packager)
        checked = wrapper.verify(self.args.output, self.packager)
        self.assertEqual(checked["archive_sha256"], built["archive_sha256"])
        self.assertEqual(len(checked["source_snapshot_checks"]), 1)
        with self.assertRaises(FileExistsError):
            wrapper.build(self.args, self.packager)

    def test_stale_pin_and_unfinalized_selection_refuse_build(self):
        payload = json.loads(self.selection.read_text())
        payload["status"] = "draft"
        self.selection.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "not finalized"):
            wrapper.build(self.args, self.packager)
        payload["status"] = "ready"
        payload["file_records"][0]["bytes"] += 1
        self.selection.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "differs from pinned selection"):
            wrapper.build(self.args, self.packager)

    def test_snapshot_rejects_traversal_symlinks_private_models_and_secrets(self):
        cases = [("../escape", b"x", tarfile.REGTYPE),
                 ("src/link.py", b"", tarfile.SYMTYPE),
                 ("configs/local.yaml", b"x", tarfile.REGTYPE),
                 ("weights/model.safetensors", b"x", tarfile.REGTYPE),
                 ("src/secret.py", b"ghp_" + b"A" * 35, tarfile.REGTYPE)]
        for name, data, kind in cases:
            with self.subTest(name=name):
                sources = {name: hashlib.sha256(data).hexdigest()}
                with self.assertRaises(ValueError):
                    wrapper.inspect_snapshot(io.BytesIO(tar_bytes([(name, data, kind)])), sources, self.packager)

    def test_snapshot_rejects_changed_missing_duplicate_and_extra_members(self):
        good = ("src/a.py", b"answer = 41\n", tarfile.REGTYPE)
        cases = [[("src/a.py", b"changed", tarfile.REGTYPE)], [], [good, good],
                 [good, ("src/extra.py", b"extra", tarfile.REGTYPE)]]
        for entries in cases:
            with self.subTest(entries=len(entries)):
                with self.assertRaises(ValueError):
                    wrapper.inspect_snapshot(io.BytesIO(tar_bytes(entries)), self.sources, self.packager)

    def test_historical_subset_needs_complete_pinned_inventory(self):
        entries = [("src/a.py", b"answer = 41\n", tarfile.REGTYPE),
                   ("scripts/helper.sh", b"#!/bin/sh\ntrue\n", tarfile.REGTYPE)]
        complete = {name: hashlib.sha256(data).hexdigest() for name, data, kind in entries}
        result = wrapper.inspect_snapshot(io.BytesIO(tar_bytes(entries)), self.sources, self.packager, complete)
        self.assertEqual(result["additional_pinned_safe_members"], 1)
        complete["src/a.py"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Historical source manifest differs"):
            wrapper.inspect_snapshot(io.BytesIO(tar_bytes(entries)), self.sources, self.packager, complete)

    def test_other_nested_archive_is_not_permitted(self):
        payload = json.loads(self.selection.read_text())
        path = self.folder / "other.tar.gz"
        path.write_bytes(b"not a permitted snapshot")
        name = str(path.relative_to(self.root))
        payload["files"].append(name)
        payload["file_records"].append({"path": name, "bytes": path.stat().st_size,
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.selection.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "Explicit selection rejected"):
            wrapper.build(self.args, self.packager)

    def build_overlapping_archives(self, conflict=False):
        source = Path(self.temp.name) / "source.zip"
        self.packager.build(self.root, source, "source", [], {}, 2**20, 4*2**20)
        path = self.root / "src/a.py"
        if conflict:
            path.write_text("answer = 43\n")
        payload = json.loads(self.selection.read_text())
        payload["files"].append("src/a.py")
        payload["file_records"].append({"path": "src/a.py", "bytes": path.stat().st_size,
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        self.selection.write_text(json.dumps(payload))
        wrapper.build(self.args, self.packager)
        return [("source", source), ("evidence", self.args.output)]

    def test_combined_extraction_preserves_both_manifests_and_identical_shared_file(self):
        archives = self.build_overlapping_archives()
        target = Path(self.temp.name) / "review"
        result = extractor.extract(archives, target, wrapper, self.packager)
        self.assertEqual(result["identical_shared_files_deduplicated"], 1)
        project = target / "CS689Zhengzhong"
        self.assertTrue((project / "SOURCE_PACKAGE_MANIFEST.json").is_file())
        self.assertTrue((project / "NATIVE_EVIDENCE_PACKAGE_MANIFEST.json").is_file())
        self.assertEqual((project / "src/a.py").read_text(), "answer = 42\n")
        with self.assertRaises(FileExistsError):
            extractor.extract(archives, target, wrapper, self.packager)

    def test_combined_extraction_rejects_conflicting_shared_file_before_writing(self):
        archives = self.build_overlapping_archives(conflict=True)
        target = Path(self.temp.name) / "review"
        with self.assertRaisesRegex(ValueError, "Conflicting shared delivery file"):
            extractor.extract(archives, target, wrapper, self.packager)
        self.assertFalse(target.exists())

    def source_figure_fixture(self):
        folder = self.root / "docs/environment/final_wrapup_20261206"
        folder.mkdir(parents=True)
        figure = folder / "plot.png"
        figure.write_bytes(b"synthetic PNG fixture")
        (folder / "unrelated_preview.png").write_bytes(b"not an audited final figure")
        sha = hashlib.sha256(figure.read_bytes()).hexdigest()
        (folder / "derived_outputs_manifest.json").write_text(json.dumps({"status": "passed", "outputs": {"plot.png": sha}}))
        name = str(figure.relative_to(self.root))
        selection = self.root / "source_additions.json"
        selection.write_text(json.dumps({"files": [name], "file_records": [{"path": name, "sha256": sha, "bytes": figure.stat().st_size}]}))
        args = argparse.Namespace(**vars(self.args))
        args.include_manifest = selection
        args.output = Path(self.temp.name) / "source-with-final-figure.zip"
        return args, figure

    def test_source_wrapper_includes_only_audited_final_preview(self):
        args, figure = self.source_figure_fixture()
        result = source_wrapper.build(args, self.packager)
        self.assertEqual(len(result["audited_final_pngs"]), 1)
        import zipfile
        with zipfile.ZipFile(args.output) as archive:
            self.assertIn("CS689Zhengzhong/" + str(figure.relative_to(self.root)), archive.namelist())
            self.assertNotIn("CS689Zhengzhong/docs/environment/final_wrapup_20261206/unrelated_preview.png", archive.namelist())

    def test_source_wrapper_rejects_changed_audited_figure(self):
        args, figure = self.source_figure_fixture()
        figure.write_bytes(b"changed PNG fixture")
        with self.assertRaisesRegex(ValueError, "Explicit source addition differs from pin"):
            source_wrapper.build(args, self.packager)


class PortableExclusionChecks(unittest.TestCase):
    def test_only_three_named_upstream_checks_are_skipped(self):
        class CandidateInventory(unittest.TestCase):
            def test_official_records_preserve_unknowns_and_exclude_current_slot(self):
                self.fail("must be explicitly skipped")

            def test_candidate_serialization_is_deterministic_and_strict_json(self):
                self.fail("must be explicitly skipped")

            def test_refuses_to_overwrite_eligible_manifest(self):
                self.assertTrue(True)

        CandidateInventory.__module__ = "test_candidates"
        CandidateInventory.__qualname__ = "CandidateInventory"
        class ExpandedInputTests(unittest.TestCase):
            def test_real_prepared_cohorts_preserve_scope_and_sources(self):
                self.fail("must be explicitly skipped")
        ExpandedInputTests.__module__ = "test_expanded_inputs"
        ExpandedInputTests.__qualname__ = "ExpandedInputTests"
        loader = unittest.TestLoader()
        original = unittest.TestSuite([loader.loadTestsFromTestCase(CandidateInventory),
                                       loader.loadTestsFromTestCase(ExpandedInputTests)])
        with patch.object(unittest.TestLoader, "discover", return_value=original):
            suite, excluded = portable.discover("integration")
        result = unittest.TestResult()
        suite.run(result)
        self.assertEqual(set(excluded), portable.UPSTREAM_TESTS)
        self.assertEqual(result.testsRun, 4)
        self.assertEqual(len(result.skipped), 3)
        self.assertTrue(result.wasSuccessful())


if __name__ == "__main__":
    unittest.main(verbosity=2)
