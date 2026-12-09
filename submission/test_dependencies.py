"""Data-free downloader tests: synthetic six-byte files and mocked transports."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.request import Request

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("portable_dependencies", HERE / "fetch_dependencies.py")
deps = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(deps)


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}


class Opener:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status, self.headers = data, status, headers
        self.requests = []

    def open(self, request, timeout):
        self.requests.append(request)
        return Response(self.data, self.status, self.headers)


class DependencyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="cs689-dependency-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.storage = self.root / "external"
        self.payload = b"abc123"
        self.item = {
            "repo_id": "example/fixture", "revision": "a" * 40, "filename": "tiny.bin",
            "relative_path": "assets/example--fixture/tiny.bin",
            "url": "https://huggingface.co/example/fixture/resolve/" + "a" * 40 + "/tiny.bin",
            "size_bytes": 6, "sha256": hashlib.sha256(self.payload).hexdigest(),
            "git_blob_sha1": hashlib.sha1(b"blob 6\0" + self.payload).hexdigest(),
        }
        self.path = self.storage / self.item["relative_path"]
        self.partial = self.path.with_name(self.path.name + ".partial")
        self.lock = self.path.with_name(self.path.name + ".download.lock")

    def test_plan_creates_no_files_and_supports_group_selection(self):
        for flags, count in (([], 20), (["--models"], 20)):
            with self.subTest(flags=flags):
                text = subprocess.check_output(
                    [sys.executable, "-B", str(HERE / "fetch_dependencies.py"),
                     "--storage", str(self.storage), *flags], text=True)
                plan = json.loads(text)
                self.assertEqual(plan["file_count"], count)
                self.assertFalse(plan["download"])
                self.assertFalse(self.storage.exists())

    def test_valid_download_is_published_and_existing_valid_file_skipped(self):
        with patch.object(deps, "build_opener", return_value=Opener(self.payload)):
            self.assertEqual(deps.download(self.item, self.storage), "downloaded_and_verified")
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.lock.exists())
        with patch.object(deps, "build_opener", side_effect=AssertionError("Unexpected network")):
            self.assertEqual(deps.download(self.item, self.storage), "already_verified")

    def test_existing_corrupt_file_is_preserved(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_bytes(b"wrong!")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            deps.download(self.item, self.storage)
        self.assertEqual(self.path.read_bytes(), b"wrong!")

    def test_corrupt_download_is_not_published(self):
        with patch.object(deps, "build_opener", return_value=Opener(b"wrong!")):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                deps.download(self.item, self.storage)
        self.assertFalse(self.path.exists())
        self.assertTrue(self.partial.exists())
        self.assertFalse(self.lock.exists())

    def test_resume_and_server_ignoring_range(self):
        self.path.parent.mkdir(parents=True)
        for status in (206, 200):
            with self.subTest(status=status):
                self.partial.write_bytes(self.payload[:3])
                opener = Opener(self.payload[3:] if status == 206 else self.payload,
                                status, {"Content-Range": "bytes 3-5/6"})
                with patch.object(deps, "build_opener", return_value=opener):
                    deps.download(self.item, self.storage)
                self.assertEqual(opener.requests[0].get_header("Range"), "bytes=3-")
                self.assertEqual(self.path.read_bytes(), self.payload)
                self.path.unlink()

    def test_inconsistent_range_and_oversized_partial_are_refused(self):
        self.path.parent.mkdir(parents=True)
        self.partial.write_bytes(self.payload[:3])
        with patch.object(deps, "build_opener", return_value=Opener(self.payload[3:], 206,
                                                                  {"Content-Range": "bytes 0-2/6"})):
            with self.assertRaisesRegex(ValueError, "resume range"):
                deps.download(self.item, self.storage)
        self.assertEqual(self.partial.read_bytes(), self.payload[:3])
        self.partial.write_bytes(self.payload + b"!")
        with patch.object(deps, "build_opener", side_effect=AssertionError("Unexpected network")):
            with self.assertRaisesRegex(ValueError, "Oversized"):
                deps.download(self.item, self.storage)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.lock.exists())

    def test_oversized_response_is_not_published(self):
        with patch.object(deps, "build_opener", return_value=Opener(self.payload + b"!")):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                deps.download(self.item, self.storage)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.lock.exists())

    def test_existing_lock_prevents_concurrent_writes(self):
        self.path.parent.mkdir(parents=True)
        self.lock.write_text("other synthetic invocation")
        with self.assertRaises(FileExistsError):
            deps.download(self.item, self.storage)
        self.assertEqual(self.lock.read_text(), "other synthetic invocation")
        self.assertFalse(self.partial.exists())

    def test_destination_symlink_escape_is_rejected(self):
        self.storage.mkdir()
        outside = self.root / "elsewhere"
        outside.mkdir()
        (self.storage / "assets").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escapes"):
            deps.destination(self.storage, self.item)

    def test_manifest_rejects_traversal_and_missing_content_hash(self):
        manifest = deps.load_manifest()
        for key, value in (("relative_path", "assets/../../escape"), ("sha256", None)):
            with self.subTest(key=key):
                altered = json.loads(json.dumps(manifest))
                altered["models"][0][key] = value
                if key == "sha256": altered["models"][0]["git_blob_sha1"] = None
                path = self.root / "manifest.json"
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError): deps.load_manifest(path)

    def test_redirect_strips_credentials_and_rejects_http(self):
        request = Request("https://huggingface.co/example", headers={"Authorization": "Bearer synthetic"})
        redirected = deps.SafeRedirects().redirect_request(
            request, None, 302, "Found", {}, "https://cdn.example.test/file")
        self.assertFalse(redirected.has_header("Authorization"))
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            deps.SafeRedirects().redirect_request(request, None, 302, "Found", {}, "http://cdn.example.test/file")

    def test_optional_hf_token_is_limited_to_huggingface(self):
        with patch.dict(os.environ, {"HF_TOKEN": "synthetic-hf"}, clear=True):
            hf = deps.download_request(self.item, 0)
            other = deps.download_request({**self.item, "url": "https://cdn.example.test/file"}, 0)
        self.assertEqual(hf.get_header("Authorization"), "Bearer synthetic-hf")
        self.assertFalse(other.has_header("Authorization"))
        with patch.dict(os.environ, {}, clear=True):
            public = deps.download_request(self.item, 0)
        self.assertFalse(public.has_header("Authorization"))


if __name__ == "__main__":
    unittest.main()
