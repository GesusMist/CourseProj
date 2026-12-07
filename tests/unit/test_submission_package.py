"""Small filesystem fixtures for source/evidence packaging and ZIP validation."""
import importlib.util
import json
from pathlib import Path
import stat
import tempfile
import unittest
import zipfile


SPEC = importlib.util.spec_from_file_location(
    "package_final_submission", Path(__file__).resolve().parents[2] / "scripts/package_final_submission.py")
package = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(package)


class SubmissionPackage(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "checkout"
        self.root.mkdir()
        self.write("README.md", "Project fixture\n")
        self.write("src/example.py", "value = 1\n")
        self.write("tests/unit/test_example.py", "# test fixture\n")

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return path

    def build(self, name="source.zip", kind="source", selected=None, external=None):
        output = self.base / name
        result = package.build(self.root, output, kind, selected or [], external or {}, 2**20, 4*2**20)
        return output, result

    def test_working_tree_sources_masks_and_report_are_included_without_git(self):
        self.write("scripts/new_untracked.py", "# new implementation\n")
        self.write("annotations/masks/region.npy", "small mask fixture")
        self.write("reports/final_20261206/main.tex", "Report fixture\n")
        output, result = self.build()
        with zipfile.ZipFile(output) as archive:
            manifest = json.loads(archive.read("CS689Zhengzhong/PACKAGE_MANIFEST.json"))
        paths = {row["path"] for row in manifest["files"]}
        self.assertTrue({"scripts/new_untracked.py", "annotations/masks/region.npy",
                         "reports/final_20261206/main.tex"}.issubset(paths))
        self.assertEqual(result["status"], "passed")
        self.assertFalse((self.root / ".git").exists())

    def test_private_weights_native_arrays_and_galleries_are_excluded(self):
        for path in ("configs/local.yaml", "configs/.env", "docs/model.safetensors",
                     "docs/arrays.npz", "reports/milestone2/case_atlas/casebook.pdf",
                     "artifacts/old.zip", "src/__pycache__/example.pyc"):
            self.write(path, "excluded fixture")
        output, _ = self.build()
        with zipfile.ZipFile(output) as archive:
            names = archive.namelist()
        self.assertFalse(any("local.yaml" in p or "arrays.npz" in p or "casebook.pdf" in p
                             or "safetensors" in p or "__pycache__" in p for p in names))

    def test_manifest_and_archive_hashes_are_deterministic(self):
        _, first = self.build("first.zip")
        _, second = self.build("second.zip")
        self.assertEqual(first["manifest_sha256"], second["manifest_sha256"])
        self.assertEqual(first["archive_sha256"], second["archive_sha256"])

    def test_no_overwrite(self):
        output, _ = self.build()
        before = output.read_bytes()
        with self.assertRaises(FileExistsError):
            self.build()
        self.assertEqual(output.read_bytes(), before)

    def test_evidence_requires_explicit_manifest_and_external_root(self):
        external = self.base / "saved_results"
        external.mkdir()
        (external / "arrays.npz").write_bytes(b"native array fixture")
        (self.root / "results").symlink_to(external, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.build(kind="evidence")
        with self.assertRaises(ValueError):
            self.build(kind="evidence", selected=["results/arrays.npz"])
        output, result = self.build(kind="evidence", selected=["results/arrays.npz"], external={"results": external})
        self.assertEqual(result["kind"], "evidence")
        self.assertEqual(package.verify_archive(output)["status"], "passed")

    def test_file_symlinks_are_not_materialized(self):
        target = self.base / "outside.txt"
        target.write_text("outside fixture")
        (self.root / "docs").mkdir()
        (self.root / "docs/link.txt").symlink_to(target)
        output, _ = self.build()
        with zipfile.ZipFile(output) as archive:
            self.assertNotIn("CS689Zhengzhong/docs/link.txt", archive.namelist())
        with self.assertRaises(ValueError):
            self.build("explicit.zip", selected=["docs/link.txt"])

    def test_selection_rejects_traversal_and_reserved_members(self):
        for entry in ("../secret.txt", "/absolute.txt", "a\\b", "a/../b", "PACKAGE_MANIFEST.json"):
            manifest = self.base / "selection.json"
            manifest.write_text(json.dumps({"files": [entry]}))
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                package.read_selection(manifest)

    def test_strong_secret_signature_refuses_export_without_printing_value(self):
        self.write("docs/accidental.txt", "-----BEGIN " + "OPENSSH PRIVATE KEY-----\nfixture\n")
        with self.assertRaisesRegex(ValueError, "Possible private key in docs/accidental.txt"):
            self.build()

    def test_independent_verifier_rejects_tampering_traversal_and_symlinks(self):
        original, _ = self.build()
        for attack in ("tamper", "traversal", "symlink"):
            damaged = self.base / (attack + ".zip")
            with zipfile.ZipFile(original) as source, zipfile.ZipFile(damaged, "w") as dest:
                for info in source.infolist():
                    data = source.read(info.filename)
                    if info.filename.endswith("/README.md"):
                        if attack == "tamper":
                            data += b"tampered"
                        elif attack == "traversal":
                            info.filename = "CS689Zhengzhong/../README.md"
                        else:
                            info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    dest.writestr(info, data)
            with self.subTest(attack=attack), self.assertRaises(ValueError):
                package.verify_archive(damaged)


if __name__ == "__main__":
    unittest.main()
