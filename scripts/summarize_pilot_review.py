#!/usr/bin/env python3
"""Summarize a finalized assistant-only blind review without replacing unknowns."""
import argparse
import datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_pilot import file_hash, source_contract
from causal_guidance.utils.provenance import atomic_json

FLAGS = ("missing_gripper", "duplicated_gripper", "deformed_arm_or_gripper",
         "apparent_flicker", "apparent_motion")


def matched_source_contract(source,task,review):
    expected=source_contract(source)
    if source_contract(task)!=expected or source_contract(review)!=expected:
        raise ValueError("Reviewed source eligibility or branch semantics changed")
    return expected


def summarize(review_dir, output):
    folder = Path(review_dir).resolve()
    manifest_path = folder.parent / "figure_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    paths = {name: folder / name for name in ("review_tasks.json", "identity_key.json", "assistant_visual_review.json")}
    hashes = {name: file_hash(path) for name, path in paths.items()}
    for name in ("review_tasks.json", "identity_key.json"):
        if hashes[name] != manifest["outputs"]["blinded_review/" + name]:
            raise ValueError("Review tasks or identity key changed after figure generation")
    source_summary = Path(manifest["source_summary"])
    if file_hash(source_summary) != manifest["source_summary_sha256"]:
        raise ValueError("Analysis summary changed after figure generation")
    analysis = json.loads(source_summary.read_text())
    metadata = {}
    for source in analysis["provenance"]:
        path = Path(source["metadata_path"])
        if file_hash(path) != source["metadata_sha256"]:
            raise ValueError("Source pair metadata changed after analysis")
        metadata[source["metadata_sha256"]] = json.loads(path.read_text())
    def indexed(name):
        records = json.loads(paths[name].read_text())
        index = {r["review_id"]: r for r in records}
        if len(index) != len(records):
            raise ValueError("Duplicate anonymous review identity")
        return index
    tasks, key, reviews = (indexed(name) for name in paths)
    if set(tasks) != set(key) or set(tasks) != set(reviews):
        raise ValueError("Review identities do not match the complete anonymous task set")
    joined = []
    for review_id in sorted(reviews):
        review, task, identity = reviews[review_id], tasks[review_id], key[review_id]
        if review["review_status"] != "assistant_reviewed" or review["reviewer_type"] != "assistant_visual_inspection":
            raise ValueError("This summarizer accepts finalized assistant reviews only")
        if review["calibrated_action_correctness"] is not None:
            raise ValueError("Contact-sheet review cannot establish calibrated action correctness")
        if any(review[k] != task[k] for k in ("case_id", "image", "selected_view")):
            raise ValueError("Reviewed task identity changed")
        image_hash = file_hash(folder / task["image"])
        if review["source_tasks_sha256"] != hashes["review_tasks.json"] or review["source_image_sha256"] != image_hash:
            raise ValueError("Review source hashes do not match reviewed materials")
        if image_hash != manifest["outputs"]["blinded_review/" + task["image"]]:
            raise ValueError("Reviewed image changed after figure generation")
        source = metadata[identity["metadata_sha256"]]
        if (any(source[k] != identity[k] for k in ("case_id", "run_id", "seed", "method"))
                or source["case_id"] != task["case_id"] or source["selected_view"] != task["selected_view"]):
            raise ValueError("Anonymous identity key does not match source run")
        for branch in ("branch_a", "branch_b"):
            if any(value is not None and type(value) is not bool for value in (review[branch][k] for k in FLAGS)):
                raise ValueError("Review flags must be booleans or unknown/null")
        joined.append({**review, **identity, **matched_source_contract(source,task,review)})
    def counts(records):
        branches = [r[b] for r in records for b in ("branch_a", "branch_b")]
        return {flag:{"true":sum(b[flag] is True for b in branches),
                      "false":sum(b[flag] is False for b in branches),
                      "unknown":sum(b[flag] is None for b in branches),
                      "total_branches":len(branches)} for flag in FLAGS}
    result = {
        "evidence_type":"assistant_visual_inspection", "status":"finalized",
        "created_at_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "scope":{"method_pairs":len(joined), "branches":2*len(joined),
                 "cases":len({r["case_id"] for r in joined}), "seeds":sorted({r["seed"] for r in joined}),
                 "views_per_pair":1, "view_selection":"Selected external view only",
                 "source_roles":sorted({r["source_role"] for r in joined}),
                 "action_families":sorted({r["action_family"] for r in joined}),
                 "factual_reference_pairs":sum(r["factual_reference_validated"] for r in joined),
                 "slots":[0,1,2,3,4], "presentation":"Five-frame contact sheets; no video playback",
                 "independent_human_output_reviews":0, "calibrated_action_evaluations":0},
        "overall_flags":counts(joined),
        "methods":{method:{"method_pairs":sum(r["method"]==method for r in joined),
                    "flags":counts([r for r in joined if r["method"]==method])}
                   for method in sorted({r["method"] for r in joined})},
        "interpretation":["False artifact flags mean no obvious gross artifact in visible portions at contact-sheet resolution, not proof of correct fine geometry",
            "Null flags remain unknown; still-frame apparent flicker is not a complete temporal-video assessment",
            "Method identities were joined only after the independent assistant finalized its anonymous review",
            "This is not a human rating, calibrated action measure, or visual review of every exported video"],
        "source_hashes":{**hashes, "figure_manifest.json":file_hash(manifest_path),
                         "analysis_summary.json":file_hash(source_summary), "summarizer.py":file_hash(__file__)},
        "records":joined}
    atomic_json(Path(output), result)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.review_dir,args.output)
    print(json.dumps({"scope":result["scope"],"overall_flags":result["overall_flags"],"output":str(args.output)}))
