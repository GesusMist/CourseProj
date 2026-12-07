#!/usr/bin/env python3
"""Package explicitly pinned evidence, permitting only audited source snapshots.

The production packager remains unchanged. This narrow extension validates the
complete explicit selection and each source_snapshot.tar.gz against its adjacent
source_manifest.json, then reuses deterministic ZIP construction and independent
verification. No tar member is extracted or executed.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import tarfile
import zipfile


ROOT = Path(__file__).resolve().parents[2]
BASE_SHA256 = "a0e8c840ca3e39228fcf60edf1beb4e5f92fa52ed19a951853a09448fbb644ba"
MAX_SNAPSHOT_MEMBERS = 10000
MAX_SNAPSHOT_MEMBER_BYTES = 256 * 2**20
MAX_SNAPSHOT_EXPANDED_BYTES = 1024 * 2**20
SNAPSHOT_INVENTORY = "docs/final_submission/source_snapshot_inventory_20261206.json"


def load_packager(root):
    path = root / "scripts/package_final_submission.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("Frozen package builder changed; review this extension before proceeding")
    spec = importlib.util.spec_from_file_location("final_submission_packager", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inspect_snapshot(stream, source_manifest, packager, complete_manifest=None):
    if not isinstance(source_manifest, dict) or not source_manifest:
        raise ValueError("Snapshot requires a nonempty adjacent source manifest")
    complete_manifest = source_manifest if complete_manifest is None else complete_manifest
    if not isinstance(complete_manifest, dict) or not complete_manifest:
        raise ValueError("Invalid complete snapshot member inventory")
    for name, digest in complete_manifest.items():
        packager.safe_relative(name)
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("Invalid source-manifest digest for " + name)
    if any(complete_manifest.get(name) != digest for name, digest in source_manifest.items()):
        raise ValueError("Historical source manifest differs from complete snapshot inventory")
    seen = set()
    expanded = 0
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            name = member.name
            packager.safe_relative(name)
            if not member.isfile() or name in seen:
                raise ValueError("Nonregular or duplicate snapshot member: " + name)
            if packager.excluded(name, "evidence"):
                raise ValueError("Prohibited snapshot member: " + name)
            if name not in complete_manifest:
                raise ValueError("Unlisted snapshot member: " + name)
            seen.add(name)
            expanded += member.size
            if len(seen) > MAX_SNAPSHOT_MEMBERS or not 0 <= member.size <= MAX_SNAPSHOT_MEMBER_BYTES:
                raise ValueError("Snapshot member limit exceeded")
            if expanded > MAX_SNAPSHOT_EXPANDED_BYTES:
                raise ValueError("Snapshot expanded-byte limit exceeded")
            h = hashlib.sha256()
            length = 0
            previous = b""
            binary = Path(name).suffix.lower() in {".pdf", ".png", ".jpg", ".jpeg", ".npy", ".npz", ".xlsx"} | packager.MEDIA_SUFFIXES
            with archive.extractfile(member) as contents:
                for chunk in iter(lambda: contents.read(2**20), b""):
                    length += len(chunk)
                    h.update(chunk)
                    if not binary:
                        for label, expression in packager.SECRETS:
                            if expression.search(previous + chunk):
                                raise ValueError("Possible " + label + " in snapshot member " + name)
                        previous = chunk[-512:]
            if length != member.size or h.hexdigest() != complete_manifest[name]:
                raise ValueError("Snapshot member differs from source manifest: " + name)
    if seen != set(complete_manifest):
        raise ValueError("Source snapshot omits manifest members")
    return {"status": "passed", "members": len(seen), "expanded_bytes": expanded,
            "historical_source_manifest_members": len(source_manifest),
            "additional_pinned_safe_members": len(seen) - len(source_manifest),
            "all_member_sha256": "passed", "regular_paths_only": True,
            "private_model_and_secret_checks": "passed"}


def verify(path, packager):
    result = packager.verify_archive(path)
    snapshots = {}
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("CS689Zhengzhong/PACKAGE_MANIFEST.json"))
        inventory_name = "CS689Zhengzhong/" + SNAPSHOT_INVENTORY
        inventory = json.loads(archive.read(inventory_name))["snapshots"] if inventory_name in archive.namelist() else {}
        for row in manifest["files"]:
            name = row["path"]
            reason = packager.excluded(name, "evidence")
            if reason and not (name.endswith("/source_snapshot.tar.gz") and reason == "nested archive; preserve separately as numerical evidence"):
                raise ValueError("Prohibited evidence archive member: " + name)
            if name.endswith("/source_snapshot.tar.gz"):
                prefix = "CS689Zhengzhong/"
                source_name = str(Path(name).with_name("source_manifest.json"))
                sources = json.loads(archive.read(prefix + source_name))
                complete = inventory.get(name)
                if complete and complete["archive_sha256"] != row["sha256"]:
                    raise ValueError("Snapshot differs from complete inventory pin: " + name)
                with archive.open(prefix + name) as stream:
                    snapshots[name] = inspect_snapshot(stream, sources, packager,
                                                       complete["members"] if complete else None)
    result["source_snapshot_checks"] = snapshots
    return result


def build(args, packager):
    metadata = json.loads(args.include_manifest.read_text())
    if not args.list and metadata.get("status") != "ready":
        raise ValueError("Evidence selection is not finalized with status=ready")
    selected = packager.read_selection(args.include_manifest)
    rows = metadata.get("file_records", [])
    expected = {row["path"]: row for row in rows}
    if len(expected) != len(rows) or set(expected) != set(selected):
        raise ValueError("Every selected file requires exactly one pinned file_records entry")
    for name, row in expected.items():
        if not isinstance(row.get("sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", row["sha256"]) is None:
            raise ValueError("Invalid expected digest: " + name)
        if not isinstance(row.get("bytes"), int) or row["bytes"] < 0:
            raise ValueError("Invalid expected size: " + name)
    external = packager.external_roots(args.external_root)
    inventory = {}
    if SNAPSHOT_INVENTORY in expected:
        path = packager.resolve_input(args.root, SNAPSHOT_INVENTORY, external)
        if packager.digest_file(path) != expected[SNAPSHOT_INVENTORY]["sha256"]:
            raise ValueError("Complete snapshot inventory differs from pinned selection")
        inventory = json.loads(path.read_text())["snapshots"]
    snapshots = {}
    for name in selected:
        if name.endswith("/source_snapshot.tar.gz"):
            source_name = str(Path(name).with_name("source_manifest.json"))
            if source_name not in expected:
                raise ValueError("Selected snapshot requires selected source_manifest.json")
            path = packager.resolve_input(args.root, name, external)
            source_path = packager.resolve_input(args.root, source_name, external)
            if packager.digest_file(path) != expected[name]["sha256"]:
                raise ValueError("Snapshot differs from pinned digest: " + name)
            if packager.digest_file(source_path) != expected[source_name]["sha256"]:
                raise ValueError("Source manifest differs from pinned digest: " + source_name)
            complete = inventory.get(name)
            if complete and complete["archive_sha256"] != expected[name]["sha256"]:
                raise ValueError("Snapshot differs from complete inventory pin: " + name)
            with path.open("rb") as stream:
                snapshots[name] = inspect_snapshot(stream, json.loads(source_path.read_text()), packager,
                                                   complete["members"] if complete else None)

    original_excluded = packager.excluded
    original_collect = packager.collect
    original_readme = packager.package_readme

    def excluded(name, kind):
        reason = original_excluded(name, kind)
        if kind == "evidence" and name in snapshots and reason == "nested archive; preserve separately as numerical evidence":
            return None
        return reason

    def collect(*values):
        files, skipped = original_collect(*values)
        for row in files:
            pin = expected[row["path"]]
            if row["sha256"] != pin["sha256"] or row["bytes"] != pin["bytes"]:
                raise ValueError("Evidence differs from pinned selection: " + row["path"])
        return files, skipped

    def readme(kind):
        return original_readme(kind) + (
            "\nThis evidence package includes explicitly pinned immutable source_snapshot.tar.gz files. "
            "Their complete regular-member inventories, content hashes, and private/model/secret exclusions "
            "were checked against their adjacent source_manifest.json and the complete snapshot inventory "
            "without extracting or executing them. Some historical source manifests cover a subset of "
            "the archived files; additional safe shell/config files have explicit per-member pins. "
            "Never extract historical snapshots over current production code. Verify both ZIP and nested "
            "snapshot content with `python -B docs/final_submission/build_native_evidence.py --verify ARCHIVE.zip`.\n"
        ).encode()

    packager.excluded = excluded
    packager.collect = collect
    packager.package_readme = readme
    try:
        result = packager.build(args.root, args.output, "evidence", selected, external,
                                args.max_file_bytes, args.max_total_bytes, args.list)
    finally:
        packager.excluded = original_excluded
        packager.collect = original_collect
        packager.package_readme = original_readme
    result["source_snapshot_checks"] = snapshots
    result["selection_sha256"] = packager.digest_file(args.include_manifest)
    result["frozen_packager_sha256"] = BASE_SHA256
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--include-manifest", type=Path)
    parser.add_argument("--external-root", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-file-bytes", type=int, default=256 * 2**20)
    parser.add_argument("--max-total-bytes", type=int, default=4 * 2**30)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args()
    args.root = args.root.resolve()
    packager = load_packager(args.root)
    if args.verify:
        result = verify(args.verify, packager)
    else:
        if args.include_manifest is None or (not args.list and args.output is None):
            parser.error("Building requires --include-manifest and --output (or --list)")
        result = build(args, packager)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
