#!/usr/bin/env python3
"""Build source/report delivery including the final audited figure PNGs only.

The generic frozen packager excludes historical docs/environment previews. The
final report checks all files in its derived-output manifest, including four PNGs.
This extension permits only those explicitly selected, checksum-pinned figures.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
DERIVED = "docs/environment/final_wrapup_20261206/derived_outputs_manifest.json"


def load_packager(root):
    path = Path(__file__).with_name("build_native_evidence.py")
    spec = importlib.util.spec_from_file_location("build_native_evidence", path)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    return wrapper.load_packager(root)


def build(args, packager):
    selected = packager.read_selection(args.include_manifest)
    metadata = json.loads(args.include_manifest.read_text())
    expected = {row["path"]: row for row in metadata["file_records"]}
    if set(expected) != set(selected) or len(expected) != len(metadata["file_records"]):
        raise ValueError("Every explicit source addition needs exactly one size/SHA record")
    evidence = json.loads((args.root / DERIVED).read_text())
    if evidence.get("status") != "passed":
        raise ValueError("Final derived-output manifest has not passed")
    figures = {str(Path(DERIVED).parent / name): sha for name, sha in evidence["outputs"].items() if name.endswith(".png")}
    for name, sha in figures.items():
        packager.safe_relative(name)
        if name not in expected or expected[name]["sha256"] != sha:
            raise ValueError("Final audited PNG missing or pin differs: " + name)
    original_excluded = packager.excluded
    original_collect = packager.collect

    def excluded(name, kind):
        reason = original_excluded(name, kind)
        if kind == "source" and name in figures and reason == "historical preview; report figures are bundled under reports/":
            return None
        return reason

    def collect(*values):
        files, skipped = original_collect(*values)
        for row in files:
            if row["path"] in expected:
                pin = expected[row["path"]]
                if row["sha256"] != pin["sha256"] or row["bytes"] != pin["bytes"]:
                    raise ValueError("Explicit source addition differs from pin: " + row["path"])
        return files, skipped

    packager.excluded = excluded
    packager.collect = collect
    try:
        result = packager.build(args.root, args.output, "source", selected,
                                packager.external_roots(args.external_root),
                                args.max_file_bytes, args.max_total_bytes, args.list)
    finally:
        packager.excluded = original_excluded
        packager.collect = original_collect
    result["audited_final_pngs"] = figures
    result["selection_sha256"] = packager.digest_file(args.include_manifest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--include-manifest", type=Path, default=ROOT / "docs/final_submission/source_additions_20261206.json")
    parser.add_argument("--external-root", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-file-bytes", type=int, default=64 * 2**20)
    parser.add_argument("--max-total-bytes", type=int, default=512 * 2**20)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.output is None and not args.list:
        parser.error("Supply --output or --list")
    args.root = args.root.resolve()
    print(json.dumps(build(args, load_packager(args.root)), indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
