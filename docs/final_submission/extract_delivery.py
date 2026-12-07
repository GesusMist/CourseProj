#!/usr/bin/env python3
"""Verify and combine delivery ZIPs in a new directory without overwriting files."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_wrapper():
    spec = importlib.util.spec_from_file_location("build_native_evidence", HERE / "build_native_evidence.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extract(archives, destination, wrapper, packager):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("Use a new extraction directory; existing files are never overwritten")
    checked = []
    entries = {}
    duplicate_count = 0
    for role, path in archives:
        result = wrapper.verify(path, packager) if role == "evidence" else packager.verify_archive(path)
        if result["kind"] != role:
            raise ValueError("Archive kind differs from selected role: " + role)
        with zipfile.ZipFile(path) as archive:
            payload = archive.read("CS689Zhengzhong/PACKAGE_MANIFEST.json")
            if hashlib.sha256(payload).hexdigest() != result["manifest_sha256"]:
                raise ValueError("Archive manifest changed after verification")
            manifest = json.loads(payload)
        prefix = "SOURCE" if role == "source" else "NATIVE_EVIDENCE"
        rows = manifest["files"] + [{"path": "PACKAGE_MANIFEST.json", "bytes": len(payload),
                                     "sha256": result["manifest_sha256"], "executable": False}]
        for row in rows:
            original = row["path"]
            packager.safe_relative(original)
            name = prefix + "_" + original if original in {"PACKAGE_MANIFEST.json", "PACKAGE_README.md"} else original
            if name in entries:
                other = entries[name][2]
                if any(row[key] != other[key] for key in ("bytes", "sha256", "executable")):
                    raise ValueError("Conflicting shared delivery file: " + name)
                duplicate_count += 1
            else:
                entries[name] = (path, original, row)
        checked.append({"role": role, "archive": path.name, **result})
    destination.mkdir(parents=True, exist_ok=False)
    project = destination / "CS689Zhengzhong"
    for path in dict.fromkeys(item[0] for item in entries.values()):
        with zipfile.ZipFile(path) as archive:
            for name, (owner, original, row) in entries.items():
                if owner != path:
                    continue
                target = project / name
                target.parent.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256()
                length = 0
                with archive.open("CS689Zhengzhong/" + original) as source, target.open("xb") as output:
                    for block in iter(lambda: source.read(2**20), b""):
                        output.write(block)
                        digest.update(block)
                        length += len(block)
                if digest.hexdigest() != row["sha256"] or length != row["bytes"]:
                    raise ValueError("Archive input changed during extraction: " + name)
                target.chmod(0o755 if row["executable"] else 0o644)
    result = {"status": "passed", "project_directory": str(project), "files": len(entries),
              "identical_shared_files_deduplicated": duplicate_count,
              "archive_metadata_preserved_under_role_prefixes": True, "archives": checked}
    (destination / "DELIVERY_EXTRACTION.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    args = parser.parse_args()
    archives = [(role, path) for role, path in (("source", args.source), ("evidence", args.evidence)) if path]
    if not archives:
        parser.error("Supply --source, --evidence, or both")
    wrapper = load_wrapper()
    result = extract(archives, args.destination.absolute(), wrapper, wrapper.load_packager(ROOT))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
