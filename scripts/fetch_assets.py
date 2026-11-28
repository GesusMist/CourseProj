#!/usr/bin/env python3
"""Stage only the pinned files needed by the native loader; no dataset expansion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "yjguo--Ctrl-World": {"checkpoint-10000.pt", "README.md"},
    "openai--clip-vit-base-patch32": {"config.json", "pytorch_model.bin", "merges.txt", "vocab.json", "tokenizer_config.json", "special_tokens_map.json", "README.md"},
    "stabilityai--stable-video-diffusion-img2vid": {
        "model_index.json", "LICENSE.md", "README.md",
        "feature_extractor/preprocessor_config.json", "image_encoder/config.json",
        "image_encoder/model.safetensors", "scheduler/scheduler_config.json",
        "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    },
}


def asset_plan(storage):
    records = []
    for name, required in SOURCES.items():
        metadata = json.loads((ROOT / "docs/environment" / (name + ".json")).read_text())
        available = {f["rfilename"]: f for f in metadata["siblings"]}
        if required - available.keys():
            raise ValueError("Missing upstream files: " + str(required - available.keys()))
        for filename in sorted(required):
            info = available[filename]
            records.append({
                "repo_id": metadata["id"], "revision": metadata["sha"],
                "filename": filename, "expected_bytes": info["size"],
                "publisher_sha256": info.get("lfs", {}).get("sha256"),
                "git_blob_sha1": None if info.get("lfs") else info["blobId"],
                "path": str(storage / "assets" / name / filename),
                "url": "https://huggingface.co/{}/resolve/{}/{}?download=true".format(metadata["id"], metadata["sha"], filename),
            })
    return records


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stage(record):
    dest = Path(record["path"])
    expected = record["expected_bytes"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file() or dest.stat().st_size != expected:
        partial = dest.with_name(dest.name + ".partial")
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > expected:
            raise ValueError("Oversized partial download; preserve and inspect: " + str(partial))
        if offset < expected:
            headers = {"Range": "bytes={}-".format(offset)} if offset else {}
            request = urllib.request.Request(record["url"], headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                append = bool(offset and response.status == 206)
                if append and not response.headers.get("Content-Range", "").startswith("bytes {}-".format(offset)):
                    raise ValueError("Invalid resume Content-Range")
                with partial.open("ab" if append else "wb") as f:
                    while True:
                        block = response.read(8 * 1024 * 1024)
                        if not block:
                            break
                        f.write(block)
        if partial.stat().st_size != expected:
            raise ValueError("Incomplete download: " + str(dest))
        os.replace(partial, dest)
    digest = sha256(dest)
    if record["publisher_sha256"] and digest != record["publisher_sha256"]:
        raise ValueError("SHA256 mismatch: " + str(dest))
    if record.get("git_blob_sha1"):
        content = dest.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if blob != record["git_blob_sha1"]:
            raise ValueError("Pinned Git blob mismatch: " + str(dest))
    return dict(record, sha256=digest, status="verified_local", bytes=dest.stat().st_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--storage", type=Path, default=Path(os.environ.get("PROJECT_STORAGE", os.path.expandvars("${SCRATCH}/cs689_causal_guidance"))))
    args = parser.parse_args()
    records = asset_plan(args.storage)
    print(json.dumps({"files": len(records), "bytes": sum(r["expected_bytes"] for r in records), "download": args.download}))
    if not args.download:
        return
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Large asset staging/checksums require a Slurm CPU allocation")
    manifest = ROOT / "manifests/assets.jsonl"
    completed = []
    for record in records:
        print("Staging {} {}".format(record["repo_id"], record["filename"]), flush=True)
        completed.append(stage(record))
        tmp = manifest.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in completed))
        os.replace(tmp, manifest)
    (ROOT / "docs/environment/assets_completed_job.txt").write_text(os.environ["SLURM_JOB_ID"] + "\n")


if __name__ == "__main__":
    main()
