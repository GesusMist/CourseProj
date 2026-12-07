#!/usr/bin/env python3
"""Create and independently verify a source ZIP or an explicitly selected evidence ZIP.

Uses only the Python standard library. It reads the working tree, including
untracked files, and never needs Git metadata or executes project/model code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = {".gitignore", "AGENTS.md", "README.md", "STATUS.md", "codex_audit.md",
             "codex_verified.md", "pyproject.toml", "requirements-runtime.txt",
             "projectproposal.pdf", "projectproposal.tex"}
TOP_DIRS = {"src", "scripts", "tests", "configs", "slurm", "protocols",
            "manifests", "annotations", "docs", "reports", "artifacts"}
CACHE_DIRS = {".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
              ".ruff_cache", ".venv", "venv", "env", "node_modules", ".aws",
              ".ssh", ".codex", ".vscode-server"}
PRIVATE_NAMES = {"local.yaml", "local.yml", ".env", "auth.json", "credentials",
                 "credentials.json", "credentials.yaml", "credentials.yml", ".netrc",
                 ".npmrc", ".pypirc", ".git-credentials", "id_rsa", "id_ed25519", "id_ecdsa"}
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin"}
ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz", ".7z", ".gz")
MEDIA_SUFFIXES = {".mp4", ".mov", ".avi", ".webm", ".gif"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".svg", ".webp"}
BUILD_SUFFIXES = {".pyc", ".pyo", ".aux", ".bbl", ".blg", ".fls", ".fdb_latexmk",
                  ".synctex", ".tmp", ".partial", ".copying", ".lock"}
OLD_REPORTS = {"baseline_checkpoint", "pre_cvpr_checkpoint", "case_atlas",
               "final_presentation_20261129"}
SECRETS = [
    ("private key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
    ("GitHub token", re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{60,})\b")),
    ("Hugging Face token", re.compile(rb"\bhf_[A-Za-z0-9]{30,}\b")),
    ("API secret", re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{40,}\b")),
]
MANIFEST_NAME = "PACKAGE_MANIFEST.json"
START_NAME = "PACKAGE_README.md"


def canonical(value):
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def safe_relative(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Archive paths must be nonempty POSIX relative paths")
    path = PurePosixPath(value)
    if path.is_absolute() or any(p in ("", ".", "..") for p in value.split("/")):
        raise ValueError("Unsafe archive path: " + value)
    return path


def beneath(path, parent):
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def excluded(relative, kind):
    p = safe_relative(relative)
    if any(part in CACHE_DIRS for part in p.parts):
        return "cache, environment, or private application directory"
    if p.name.lower() in PRIVATE_NAMES or p.name.lower().startswith(".env.") or p.suffix.lower() in {".pem", ".key"}:
        return "private configuration or credential filename"
    if p.suffix.lower() in WEIGHT_SUFFIXES:
        return "model or binary weight file"
    if p.suffix.lower() in BUILD_SUFFIXES:
        return "temporary or build output"
    if p.name.lower().endswith(ARCHIVE_SUFFIXES):
        return "nested archive; preserve separately as numerical evidence"
    if kind == "evidence":
        return None
    if p.name.endswith((".zip.integrity.json", ".zip.sha256")):
        return "package-builder sidecar; kept adjacent to its ZIP"
    if p.suffix.lower() in MEDIA_SUFFIXES:
        return "generated video/gallery media"
    if p.suffix.lower() in {".npz", ".npy"} and p.parts[0] != "annotations":
        return "native array; select explicitly for a separate evidence ZIP"
    if p.parts[0] == "reports" and any(part in OLD_REPORTS for part in p.parts):
        return "superseded report copy or generated gallery"
    if any(part in {"build", "rendered", "screenshots", "node_modules"} for part in p.parts):
        return "generated build or preview directory"
    if p.parts[0] == "docs" and "environment" in p.parts and p.suffix.lower() in IMAGE_SUFFIXES:
        return "historical preview; report figures are bundled under reports/"
    if p.parts[0] == "artifacts" and p.suffix.lower() not in {".json", ".md", ".txt", ".sha256"}:
        return "generated handoff artifact; source and report assets are selected separately"
    return None


def external_roots(values):
    result = {}
    for value in values:
        name, separator, target = value.partition("=")
        prefix = safe_relative(name)
        if not separator or len(prefix.parts) != 1 or prefix.parts[0] in CACHE_DIRS:
            raise ValueError("External roots use a single safe prefix=absolute-directory")
        path = Path(target)
        if not path.is_absolute() or not path.is_dir():
            raise ValueError("External root must be an existing absolute directory")
        if name in result:
            raise ValueError("Duplicate external-root prefix: " + name)
        result[name] = path.resolve()
    return result


def resolve_input(root, relative, external):
    rel = safe_relative(relative)
    source = root.joinpath(*rel.parts)
    resolved = source.resolve(strict=True)
    if not resolved.is_file() or source.is_symlink():
        raise ValueError("Input must be a regular file, not a file symlink: " + relative)
    prefix = rel.parts[0]
    if prefix in external:
        base = external[prefix]
        if (root / prefix).resolve() != base or not beneath(resolved, base):
            raise ValueError("Input escaped its explicit external root: " + relative)
        remainder = rel.parts[1:]
        current = base
    else:
        if not beneath(resolved, root):
            raise ValueError("External input needs an explicit --external-root: " + relative)
        current = root
        remainder = rel.parts
    for part in remainder:
        current = current / part
        if current.is_symlink():
            raise ValueError("Nested symlink is not an archive input: " + relative)
    return resolved


def scan_secrets(path, relative):
    # Strong credential signatures only; do not print the matching value.
    suffix = Path(relative).suffix.lower()
    if suffix in {".pdf", ".png", ".jpg", ".jpeg", ".npy", ".npz", ".xlsx"} | MEDIA_SUFFIXES:
        return
    with path.open("rb") as stream:
        previous = b""
        for chunk in iter(lambda: stream.read(2**20), b""):
            data = previous + chunk
            for label, expression in SECRETS:
                if expression.search(data):
                    raise ValueError("Possible " + label + " in " + relative)
            previous = data[-512:]


def production_digest(root):
    h = hashlib.sha256()
    for prefix in ("src", "scripts"):
        for path in sorted((root / prefix).rglob("*.py")):
            if path.is_symlink():
                raise ValueError("Production source symlink: " + str(path))
            h.update(str(path.relative_to(root)).encode())
            h.update(path.read_bytes())
    return h.hexdigest()


def read_selection(path):
    if path is None:
        return []
    value = json.loads(Path(path).read_text())
    rows = value.get("files") if isinstance(value, dict) else None
    if not isinstance(rows, list) or not rows or not all(isinstance(p, str) for p in rows):
        raise ValueError("Selection manifest must contain a nonempty files array of relative path strings")
    if len(rows) != len(set(rows)):
        raise ValueError("Duplicate selected input")
    for row in rows:
        safe_relative(row)
        if row in {START_NAME, MANIFEST_NAME}:
            raise ValueError("Reserved package member: " + row)
    return rows


def collect(root, kind, selected, external, max_file_bytes):
    candidates = set(selected)
    skipped = []
    if kind == "source":
        candidates.update(p for p in TOP_FILES if (root / p).is_file())
        for top in sorted(TOP_DIRS):
            directory = root / top
            if directory.is_symlink():
                skipped.append({"path": top, "reason": "directory symlink; requires explicit selection"})
                continue
            if not directory.is_dir():
                continue
            for base, dirs, files in os.walk(directory, followlinks=False):
                keep = []
                for name in sorted(dirs):
                    path = Path(base) / name
                    relative = path.relative_to(root).as_posix()
                    reason = excluded(relative, kind)
                    if path.is_symlink() or reason:
                        skipped.append({"path": relative, "reason": reason or "directory symlink"})
                    else:
                        keep.append(name)
                dirs[:] = keep
                candidates.update((Path(base) / n).relative_to(root).as_posix() for n in files)
    files = []
    explicit = set(selected)
    for relative in sorted(candidates):
        reason = excluded(relative, kind)
        if reason:
            if relative in explicit:
                raise ValueError("Explicit selection rejected (" + reason + "): " + relative)
            skipped.append({"path": relative, "reason": reason})
            continue
        if (root / relative).is_symlink() and relative not in explicit:
            skipped.append({"path": relative, "reason": "file symlink; preserve its independent artifact separately"})
            continue
        path = resolve_input(root, relative, external)
        info = path.stat()
        if info.st_size > max_file_bytes:
            raise ValueError("Input exceeds --max-file-bytes; use a separate evidence ZIP: " + relative)
        scan_secrets(path, relative)
        files.append({"path": relative, "bytes": info.st_size, "sha256": digest_file(path),
                      "executable": bool(info.st_mode & 0o111), "_source": path,
                      "_identity": (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)})
    return files, sorted(skipped, key=lambda row: row["path"])


def package_readme(kind):
    return ("# CS689 project " + kind + " package\n\n"
            "Verify without installing model dependencies:\n\n"
            "`python scripts/package_final_submission.py --verify /path/to/package.zip`\n\n"
            "See docs/final_submission/README.md for setup, tests, report building,\n"
            "external assets, and the scope of reproducibility. Historical absolute\n"
            "execution paths are provenance, not portable defaults.\n\n"
            + ("This source package includes the current working files, including untracked\n"
               "source. It excludes model weights, environments, private local configuration,\n"
               "native result arrays, videos, nested archives, and historical gallery media.\n"
               "Bundled numerical summaries are evidence records; rerunning native numerical\n"
               "audits also requires the corresponding immutable result arrays and inputs.\n"
               if kind == "source" else
               "This evidence package contains only files explicitly named in the supplied\n"
               "selection manifest. It is not a complete source or model environment.\n"
               "Consult the matching source package and per-run provenance before reanalysis.\n")
            + "\nPACKAGE_MANIFEST.json lists every other member and its SHA256. The adjacent\n"
            "integrity JSON records the manifest and complete ZIP hashes. No coursework\n"
            "submission, upload, Git operation, or experiment is performed by packaging.\n").encode()


def zip_info(name, executable=False):
    info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = (stat.S_IFREG | (0o755 if executable else 0o644)) << 16
    return info


def verify_archive(path):
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [item.filename for item in infos]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member")
        roots = set()
        for item in infos:
            rel = safe_relative(item.filename)
            roots.add(rel.parts[0])
            if len(rel.parts) < 2 or item.is_dir() or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("ZIP must contain regular files under one root directory")
            if stat.S_IFMT(item.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ValueError("Nonregular ZIP member")
        if len(roots) != 1:
            raise ValueError("ZIP must use one root directory")
        prefix = roots.pop() + "/"
        payload = archive.read(prefix + MANIFEST_NAME)
        manifest = json.loads(payload)
        if manifest.get("schema_version") != 1 or manifest.get("root_directory") != prefix[:-1]:
            raise ValueError("Unsupported or inconsistent manifest")
        rows = manifest.get("files")
        if not isinstance(rows, list):
            raise ValueError("Missing file manifest")
        expected = {}
        for row in rows:
            relative = str(safe_relative(row["path"]))
            if relative in expected or relative == MANIFEST_NAME:
                raise ValueError("Duplicate or recursive manifest entry")
            expected[relative] = row
        if set(names) != {prefix + p for p in expected} | {prefix + MANIFEST_NAME}:
            raise ValueError("ZIP membership differs from manifest")
        for relative, row in expected.items():
            h = hashlib.sha256(); length = 0
            with archive.open(prefix + relative) as stream:
                for block in iter(lambda: stream.read(2**20), b""):
                    h.update(block); length += len(block)
            if length != row["bytes"] or h.hexdigest() != row["sha256"]:
                raise ValueError("ZIP member checksum mismatch: " + relative)
    return {"status": "passed", "archive_sha256": digest_file(path),
            "manifest_sha256": hashlib.sha256(payload).hexdigest(),
            "files": len(expected), "kind": manifest["kind"],
            "path_and_symlink_checks": "passed", "all_member_hashes": "passed"}


def build(root, output, kind, selected, external, max_file_bytes, max_total_bytes, list_only=False):
    root = root.resolve()
    if kind == "evidence" and not selected:
        raise ValueError("Evidence packaging requires an explicit --include-manifest")
    files, skipped = collect(root, kind, selected, external, max_file_bytes)
    if not files:
        raise ValueError("No package inputs")
    total = sum(row["bytes"] for row in files)
    if total > max_total_bytes:
        raise ValueError("Selected bytes exceed --max-total-bytes")
    public_rows = [{k: v for k, v in row.items() if not k.startswith("_")} for row in files]
    readme = package_readme(kind)
    public_rows.append({"path": START_NAME, "bytes": len(readme),
                        "sha256": hashlib.sha256(readme).hexdigest(), "executable": False})
    manifest = {"schema_version": 1, "kind": kind, "root_directory": "CS689Zhengzhong",
                "source_digest": production_digest(root), "files": sorted(public_rows, key=lambda r: r["path"]),
                "excluded": skipped, "explicit_selection": sorted(selected),
                "external_prefixes": sorted(external), "git_metadata_required": False,
                "native_reanalysis_requires_separate_arrays": kind == "source"}
    payload = canonical(manifest)
    plan = {"kind": kind, "files": len(public_rows), "input_bytes": total,
            "manifest_sha256": hashlib.sha256(payload).hexdigest(), "excluded_entries": len(skipped),
            "source_digest": manifest["source_digest"]}
    if list_only:
        return plan
    output = Path(output).absolute()
    sidecar = Path(str(output) + ".integrity.json")
    checksum = Path(str(output) + ".sha256")
    partial = Path(str(output) + ".partial")
    if any(p.exists() or p.is_symlink() for p in (output, sidecar, checksum, partial)):
        raise FileExistsError("Refusing to overwrite an existing package or sidecar")
    if beneath(output, root) and output.parts[len(root.parts)] != "artifacts":
        raise ValueError("Write inside artifacts/ or outside the source tree")
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = manifest["root_directory"] + "/"
    try:
        with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for row in files:
                h = hashlib.sha256(); length = 0
                with row["_source"].open("rb") as source, archive.open(zip_info(prefix + row["path"], row["executable"]), "w", force_zip64=True) as dest:
                    for block in iter(lambda: source.read(2**20), b""):
                        dest.write(block); h.update(block); length += len(block)
                if length != row["bytes"] or h.hexdigest() != row["sha256"]:
                    raise RuntimeError("Input changed while packaging: " + row["path"])
            archive.writestr(zip_info(prefix + START_NAME), readme)
            archive.writestr(zip_info(prefix + MANIFEST_NAME), payload)
        result = verify_archive(partial)
        for row in files:
            now = row["_source"].stat()
            if (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns) != row["_identity"]:
                raise RuntimeError("Input changed before publication: " + row["path"])
        if production_digest(root) != manifest["source_digest"]:
            raise RuntimeError("Production source changed before publication")
        result.update(plan, archive=output.name, archive_bytes=partial.stat().st_size,
                      source_inputs_unchanged=True)
        # Atomic no-clobber publication even if another writer creates output now.
        os.link(partial, output)
        partial.unlink()
        with sidecar.open("x") as stream:
            stream.write(canonical(result).decode())
        with checksum.open("x") as stream:
            stream.write(result["archive_sha256"] + "  " + output.name + "\n")
        return result
    except BaseException:
        # Retain any partial archive for inspection; never overwrite or remove user files.
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--kind", choices=("source", "evidence"), default="source")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--include-manifest", type=Path)
    parser.add_argument("--external-root", action="append", default=[], metavar="PREFIX=ABSOLUTE_DIRECTORY")
    parser.add_argument("--max-file-bytes", type=int, default=64 * 2**20)
    parser.add_argument("--max-total-bytes", type=int, default=512 * 2**20)
    parser.add_argument("--list", action="store_true", help="Inspect selection and hashes without writing an archive")
    parser.add_argument("--verify", type=Path, help="Verify an existing ZIP without model dependencies")
    args = parser.parse_args(argv)
    if args.verify:
        result = verify_archive(args.verify)
    else:
        if not args.list and args.output is None:
            parser.error("--output is required unless --list or --verify is used")
        if min(args.max_file_bytes, args.max_total_bytes) <= 0:
            parser.error("Byte limits must be positive")
        result = build(args.root, args.output, args.kind, read_selection(args.include_manifest),
                       external_roots(args.external_root), args.max_file_bytes, args.max_total_bytes, args.list)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
