#!/usr/bin/env python3
"""Plan or explicitly download the 20 pinned external model asset files.

Requires Python 3.11+, standard library only. No downloads or directory creation
occur without --download. Optional HF_TOKEN is used only as an authorization header and is never
written to disk or printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

MANIFEST = Path(__file__).with_name("dependencies.json")
BLOCK_SIZE = 8 * 1024 * 1024


class SafeRedirects(HTTPRedirectHandler):
    """Keep credentials off download/CDN hosts reached by redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing a download redirect outside HTTPS")
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urlsplit(newurl).netloc != urlsplit(req.full_url).netloc:
            redirected.remove_header("Authorization")
        return redirected


def load_manifest(path: Path = MANIFEST) -> dict:
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dependency manifest schema")
    seen = set()
    for group, count in (("models", 20),):
        if len(manifest.get(group, [])) != count:
            raise ValueError(f"Expected exactly {count} pinned {group}")
        for item in manifest[group]:
            relative = PurePosixPath(item["relative_path"])
            prefix = "assets"
            if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != prefix:
                raise ValueError("Unsafe destination in dependency manifest")
            if str(relative) in seen:
                raise ValueError("Duplicate dependency destination")
            seen.add(str(relative))
            if not isinstance(item["size_bytes"], int) or item["size_bytes"] <= 0:
                raise ValueError("Invalid pinned file size")
            if not re.fullmatch(r"[0-9a-f]{40}", item["revision"]):
                raise ValueError("Dependency revision must be an immutable commit")
            hashes = [("sha256", 64), ("git_blob_sha1", 40)]
            if not any(item.get(key) for key, _ in hashes):
                raise ValueError("Dependency is missing a content hash")
            for key, length in hashes:
                if item.get(key) and not re.fullmatch(r"[0-9a-f]{%d}" % length, item[key]):
                    raise ValueError("Invalid pinned content hash")
            host = "huggingface.co"
            parsed = urlsplit(item["url"])
            if parsed.scheme != "https" or parsed.netloc != host:
                raise ValueError("Unexpected dependency source host")
    return manifest


def destination(storage: Path, item: dict) -> Path:
    path = storage.joinpath(*PurePosixPath(item["relative_path"]).parts)
    if path.is_symlink() or not path.resolve().is_relative_to(storage.resolve()):
        raise ValueError("Dependency destination escapes storage or is a symlink")
    return path


def verify(path: Path, item: dict) -> None:
    """Validate length and both applicable publisher hash formats, streaming."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size != item["size_bytes"]:
        raise ValueError(f"File size/type mismatch: {item['relative_path']}")
    sha256 = hashlib.sha256()
    git_sha1 = hashlib.sha1(b"blob " + str(item["size_bytes"]).encode() + b"\0")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
            sha256.update(block)
            git_sha1.update(block)
    for key, actual in (("sha256", sha256.hexdigest()), ("git_blob_sha1", git_sha1.hexdigest())):
        if item.get(key) and actual != item[key]:
            raise ValueError(f"{key} mismatch: {item['relative_path']}")


def download_request(item: dict, offset: int) -> Request:
    url = item["url"]
    headers = {"User-Agent": "CS689-pinned-dependency-fetcher/1"}
    token = os.environ.get("HF_TOKEN") if urlsplit(url).hostname == "huggingface.co" else None
    if token:
        headers["Authorization"] = "Bearer " + token
    if offset:
        headers["Range"] = f"bytes={offset}-"
    return Request(url, headers=headers)


def download(item: dict, storage: Path) -> str:
    path = destination(storage, item)
    if path.exists():
        verify(path, item)  # Preserve mismatched existing files for inspection.
        return "already_verified"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    lock = path.with_name(path.name + ".download.lock")
    # Exclusive lock prevents two invocations from writing the same partial file.
    with lock.open("x"):
        pass
    try:
        if partial.is_symlink() or (partial.exists() and not partial.is_file()):
            raise ValueError("Unsafe partial-download path")
        offset = partial.stat().st_size if partial.exists() else 0
        expected = item["size_bytes"]
        if offset > expected:
            raise ValueError("Oversized partial download; inspect it before retrying")
        if offset < expected:
            opener = build_opener(SafeRedirects())
            with opener.open(download_request(item, offset), timeout=120) as response:
                append = bool(offset and response.status == 206)
                if response.status == 206:
                    content_range = response.headers.get("Content-Range", "")
                    if not content_range.startswith(f"bytes {offset}-"):
                        raise ValueError("Server returned an inconsistent resume range")
                written = offset if append else 0
                with partial.open("ab" if append else "wb") as stream:
                    while True:
                        block = response.read(BLOCK_SIZE)
                        if not block:
                            break
                        written += len(block)
                        if written > expected:
                            raise ValueError("Download exceeds the pinned file size")
                        stream.write(block)
                    stream.flush()
                    os.fsync(stream.fileno())
        verify(partial, item)
        if path.exists() or path.is_symlink():
            raise ValueError("Destination appeared during download; preserving both files")
        os.replace(partial, path)
        return "downloaded_and_verified"
    finally:
        lock.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage", type=Path, required=True, help="External dependency directory")
    parser.add_argument("--models", action="store_true", help="Select the 20 pinned model files")
    parser.add_argument("--download", action="store_true", help="Download the pinned model files; otherwise print a plan")
    args = parser.parse_args()
    storage = args.storage.expanduser().resolve()
    manifest = load_manifest()
    groups = ["models"]
    items = [item for group in groups for item in manifest[group]]
    plan = {"download": args.download, "storage": str(storage), "groups": groups,
            "file_count": len(items), "total_bytes": sum(i["size_bytes"] for i in items),
            "files": [{"path": str(destination(storage, i)), "source_url": i["url"],
                       "size_bytes": i["size_bytes"]} for i in items]}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.download:
        return
    for item in items:
        print(json.dumps({"file": item["relative_path"], "status": "checking_or_downloading"}), flush=True)
        status = download(item, storage)
        print(json.dumps({"file": item["relative_path"], "status": status}), flush=True)
    print(json.dumps({"status": "verified", "file_count": len(items)}))


if __name__ == "__main__":
    try:
        main()
    except HTTPError as exc:
        raise SystemExit(f"Download failed (HTTP {exc.code}); check access and optional HF_TOKEN.")
    except URLError:
        raise SystemExit("Download failed; check network access and retry to resume the partial file.")
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc))
