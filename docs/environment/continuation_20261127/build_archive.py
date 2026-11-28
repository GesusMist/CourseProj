"""Build and verify a continuation supplement; never overwrite an archive."""
from pathlib import Path
import datetime
import hashlib
import io
import json
import os
import tarfile

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "artifacts/continuation_20261127.tar.gz"
SIDECAR = DEST.with_name("continuation_20261127.json")
RUNS = ["guidance_diagnostic_20261127_89ed5fbd821f44120b3a",
        "guidance_diagnostic_strict_20261127_0ef3464485cbfdd23c1c"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if DEST.exists() or SIDECAR.exists():
        raise FileExistsError("Version the destination before rebuilding")
    files = {}
    def add(path):
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and "__pycache__" not in child.parts and child.suffix != ".pyc":
                    add(child)
        elif path.is_file():
            files[str(path.relative_to(ROOT))] = path
        else:
            raise FileNotFoundError(path)
    for relative in ["AGENTS.md", "README.md", "STATUS.md", "codex_verified.md", "codex_audit.md",
                     "src", "scripts", "tests", "slurm/guidance_diagnostic.sbatch",
                     "configs/milestone2/guidance_diagnostic.yaml",
                     "configs/milestone2/guidance_diagnostic_strict.yaml",
                     "docs/decisions.md", "docs/blockers.md", "docs/literature.md",
                     "docs/research_update_20261127.md", "docs/study_continuation_20261127.md",
                     "docs/continuation_findings_20261127.md", "docs/motion_measurement_plan.md",
                     "docs/environment/continuation_20261127", "annotations/motion_review_20261127",
                     "manifests/experiment_ledger.jsonl", "manifests/jobs/3285107.json",
                     "manifests/jobs/3285110.json"]:
        add(ROOT / relative)
    for run in RUNS:
        path = ROOT / "results/milestone2" / run
        record = json.loads((path / "run.json").read_text())
        if record["status"] not in ("completed", "failed", "budget_exhausted"):
            raise ValueError("This package requires terminal diagnostic records")
        add(path)
    for job in ("3285107", "3285110"):
        record = json.loads((ROOT / "manifests/jobs" / (job + ".json")).read_text())
        if record.get("artifact_validation") not in ("passed", "failed_attempt_provenance_passed"):
            raise ValueError("Independent artifact validation required")
        for suffix in ("out", "err"):
            add(ROOT / "logs/slurm" / f"cs689-grad-diagnostic-{job}.{suffix}")
        add(ROOT / "manifests/submission_attempts" / (record["attempt_id"] + ".json"))
    readme = ("November 27, 2026 development continuation supplement.\n"
              "Start with docs/continuation_findings_20261127.md.\n"
              "Contains the completed default diagnostic and failed strict attempt,\n"
              "including executed-source snapshots,\n"
              "native tensors, independent audits, CPU tests, research notes and assistant\n"
              "motion annotations. No model weights, private local configuration, final\n"
              "holdout or new completed videos. Reexecution additionally requires the\n"
              "pinned Ctrl-World environment/assets and original baseline evidence from\n"
              "the preserved baseline/expanded archives. Some audit scripts record original\n"
              "absolute paths; relocate their inputs explicitly after extraction.\n"
              "Assistant labels are not human labels; unresolved motion is not zero motion.\n").encode()
    manifest = []
    temporary = DEST.with_suffix(DEST.suffix + ".partial")
    try:
        with tarfile.open(temporary, "w:gz", compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                data = path.read_bytes()
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                entry.mode = 0o644
                archive.addfile(entry, io.BytesIO(data))
                manifest.append({"path": name, "bytes": len(data), "sha256": sha(data)})
            entry = tarfile.TarInfo("PACKAGE_README.txt")
            entry.size = len(readme)
            archive.addfile(entry, io.BytesIO(readme))
            manifest.append({"path": entry.name, "bytes": len(readme), "sha256": sha(readme)})
        with tarfile.open(temporary, "r:gz") as archive:
            members = archive.getmembers()
            assert len(members) == len(manifest)
            for row, member in zip(manifest, members):
                assert member.isfile() and member.name == row["path"]
                data = archive.extractfile(member).read()
                assert len(data) == row["bytes"] and sha(data) == row["sha256"]
        # Also detect input changes while the package was being written.
        assert all(sha(files[row["path"]].read_bytes()) == row["sha256"]
                   for row in manifest if row["path"] in files)
        os.replace(temporary, DEST)
        result = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "kind": "verified_development_continuation_supplement",
                  "archive": DEST.name, "archive_bytes": DEST.stat().st_size,
                  "archive_sha256": sha(DEST.read_bytes()), "archive_content_verification": "passed",
                  "members": len(manifest), "files": manifest}
        SIDECAR.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()
