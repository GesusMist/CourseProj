#!/usr/bin/env python3
"""Export a fixed, blinded 30-frame development endpoint-review package.

Uses saved lossless arrays only. No model inference, labels, metric scores,
calibration fit, or held-out data. Future images are EVALUATION ONLY.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = "pilot_a7a01624017344a5e44d"
CASES = ("official_899_start8", "official_1799_start23", "official_18599_start14")
METHODS = ("M0", "B_anchor", "M2")
MUTABLE = {"review_status", "visibility", "gripper_xy", "uncertainty_radius_pixels", "multiple_grippers", "notes", "reviewer", "reviewed_at"}
VISIBILITY = ("visible", "occluded", "out_of_frame", "ambiguous")
DEFINITION = "Center of the visible gripper jaws/pinch region. Use the same anatomical point across images; mark ambiguous if this point cannot be identified reliably. Do not click the arm wrist or an expected target location."


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fixed_selection(cohort):
    cases = {case["case_id"]: case for case in cohort["cases"]}
    if cohort.get("split") != "dev" or cohort.get("held_out_test_used"):
        raise ValueError("Only the historical development cohort is allowed")
    selected = []
    for case_id in CASES:
        case = cases[case_id]
        if case["selected_view"] not in (0, 1):
            raise ValueError("An external camera is required")
        common = {"case_id": case_id, "seed": 0, "view": case["selected_view"], "start_idx": case["start_idx"]}
        selected.append(dict(common, method="M0", array_key="initial", slot=0, source_kind="observed_initial"))
        selected.extend(dict(common, method="M0", array_key="factual_reference", slot=slot,
                             source_kind="recorded_future_evaluation_only") for slot in (1, 2, 4))
        for method in METHODS:
            for branch in ("a", "b"):
                selected.append(dict(common, method=method, array_key="generated_" + branch, slot=4,
                                     source_kind="generated_future_evaluation_only"))
    assert len(selected) == 30
    return selected


def task_id(selection):
    return "frame_" + hashlib.sha256(canonical(selection).encode()).hexdigest()[:16]


def empty_task(selection):
    return {"task_id": task_id(selection), "image_path": "frames/" + task_id(selection) + ".png",
            "image_size_hw": [192, 320], "usage": "development_evaluation_only",
            "landmark_definition": DEFINITION, "review_status": "unreviewed", "visibility": None,
            "gripper_xy": None, "uncertainty_radius_pixels": None, "multiple_grippers": None,
            "notes": "", "reviewer": None, "reviewed_at": None}


def validate_responses(document, original, require_complete=False):
    """Reject changed sources, incomplete claimed human review, and invented defaults."""
    if set(document) != set(original) or any(document[k] != original[k] for k in original if k != "tasks"):
        raise ValueError("Package metadata changed")
    tasks = document.get("tasks")
    if not isinstance(tasks, list) or len(tasks) != len(original["tasks"]):
        raise ValueError("Task count changed")
    reference = {task["task_id"]: task for task in original["tasks"]}
    if len({t.get("task_id") for t in tasks}) != len(tasks):
        raise ValueError("Duplicate task identity")
    completed = 0
    for task in tasks:
        base = reference.get(task.get("task_id"))
        if base is None or set(task) != set(base) or any(task[k] != base[k] for k in base if k not in MUTABLE):
            raise ValueError("Task source or identity changed")
        status = task["review_status"]
        if status == "unreviewed":
            if any(task[k] is not None for k in ("visibility", "gripper_xy", "uncertainty_radius_pixels", "multiple_grippers", "reviewer", "reviewed_at")):
                raise ValueError("Unreviewed tasks must retain empty labels")
            continue
        if status != "human_reviewed":
            raise ValueError("Unsupported review status")
        if not isinstance(task["reviewer"], str) or not task["reviewer"].strip() or not isinstance(task["reviewed_at"], str) or not task["reviewed_at"].strip():
            raise ValueError("Human reviewer identity and review time are required")
        try:
            parsed_time = datetime.datetime.fromisoformat(task["reviewed_at"].replace("Z", "+00:00"))
            if parsed_time.utcoffset() is None:
                raise ValueError("A timezone is required")
        except (ValueError, TypeError) as error:
            raise ValueError("Review time must be a timezone-qualified ISO timestamp") from error
        if task["visibility"] not in VISIBILITY or task["multiple_grippers"] not in ("single", "multiple", "unknown"):
            raise ValueError("Visibility and multiplicity judgments are required")
        if not isinstance(task["notes"], str):
            raise ValueError("Notes must be text")
        if task["visibility"] == "visible":
            xy, radius = task["gripper_xy"], task["uncertainty_radius_pixels"]
            if not isinstance(xy, list) or len(xy) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in xy):
                raise ValueError("Visible landmark needs finite x/y coordinates")
            h, w = task["image_size_hw"]
            if not (0 <= xy[0] < w and 0 <= xy[1] < h):
                raise ValueError("Landmark outside image bounds")
            if type(radius) not in (int, float) or not math.isfinite(radius) or not 0 < radius <= max(h, w):
                raise ValueError("Visible landmark needs positive finite uncertainty radius")
            if task["multiple_grippers"] != "single":
                raise ValueError("Multiple or uncertain grippers require an ambiguous landmark")
        elif task["gripper_xy"] is not None or task["uncertainty_radius_pixels"] is not None:
            raise ValueError("Uncertain/nonvisible landmarks cannot carry coordinates")
        completed += 1
    if require_complete and completed != len(tasks):
        raise ValueError("Human review remains incomplete")
    return {"tasks": len(tasks), "human_reviewed": completed, "unreviewed": len(tasks) - completed,
            "action_guidance_validated": False, "direction_scoring_validated": False,
            "note": "Schema checks do not authenticate a reviewer or validate measurement accuracy."}


def build(output, run_root=None):
    import numpy as np
    from PIL import Image
    output = Path(output)
    if output.exists():
        raise ValueError("Refusing to overwrite an existing review package")
    cohort_path = ROOT / "annotations/validated_review/cohort.json"
    cohort = json.loads(cohort_path.read_text())
    selected = fixed_selection(cohort)
    output.mkdir(parents=True)
    (output / "frames").mkdir()
    selection_plan = {"schema_version": 1, "campaign": CAMPAIGN, "split": "dev", "seed": 0,
        "selection_rule": "All three original cases, original external views, one observed initial, factual slots1/2/4, and generated replay/hold slot4 for each of three methods. No output-based exclusions.",
        "selection_frozen_before_export": True, "selection_is_retrospective": True,
        "prior_aggregate_results_known": True, "selection_uses_new_landmark_measurements": False,
        "future_images_usage": "evaluation_only_never_guidance_masks_targets_or_calibration",
        "selected": selected, "held_out_test_used": False}
    # Materialize the selection before loading any factual/generated image arrays.
    dump(output / "selection_plan.json", selection_plan)
    run_root = Path(run_root) if run_root else ROOT / "results/milestone2" / CAMPAIGN
    cache = {}; sources = []; tasks = []
    for selection in selected:
        identity = (selection["case_id"], selection["method"])
        if identity not in cache:
            path = run_root / (selection["case_id"] + "_seed0_" + selection["method"]) / "pair.json"
            metadata = json.loads(path.read_text())
            for field, expected in (("case_id", selection["case_id"]), ("method", selection["method"]), ("seed", 0),
                                    ("status", "completed"), ("split", "dev"), ("decoder_policy", "sequence_safe"),
                                    ("selected_view", selection["view"])):
                if metadata.get(field) != expected:
                    raise ValueError("Source pair contract mismatch: " + field)
            arrays_path = path.parent / metadata["arrays_file"]
            if arrays_path.resolve().parent != path.parent.resolve() or digest(arrays_path) != metadata["arrays_sha256"]:
                raise ValueError("Source array path/hash mismatch")
            with np.load(arrays_path, allow_pickle=False) as saved:
                arrays = {key: saved[key] for key in ("initial", "factual_reference", "generated_a", "generated_b")}
            if not np.array_equal(arrays["factual_reference"][:, 0], arrays["initial"]):
                raise ValueError("Factual slot0 must be the initial observation")
            cache[identity] = (metadata, arrays, path, arrays_path)
        metadata, arrays, path, arrays_path = cache[identity]
        key, view, slot = selection["array_key"], selection["view"], selection["slot"]
        frame = arrays[key][view] if key == "initial" else arrays[key][view, slot]
        if frame.shape != (3, 192, 320) or not np.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
            raise ValueError("Saved frame violates RGB01 CHW contract")
        task = empty_task(selection)
        image = np.rint(frame.transpose(1, 2, 0) * 255).astype(np.uint8)
        Image.fromarray(image).save(output / task["image_path"])
        task["image_sha256"] = digest(output / task["image_path"])
        tasks.append(task)
        source = dict(selection, task_id=task["task_id"], source_pair_path=str(path.resolve()),
                      source_pair_sha256=digest(path), source_arrays_path=str(arrays_path.resolve()),
                      source_arrays_sha256=metadata["arrays_sha256"], source_frame_dtype=str(frame.dtype),
                      source_frame_shape=list(frame.shape),
                      source_frame_sha256=hashlib.sha256(np.ascontiguousarray(frame).tobytes()).hexdigest(),
                      image_sha256=task["image_sha256"], processed_frame_index=selection["start_idx"] + slot,
                      nominal_relative_seconds=slot / 5, physical_timing_verified=False,
                      source_temporal_scope="observed" if slot == 0 else "future_evaluation_only",
                      branch_semantics="hold_initial_pose" if key == "generated_b" else "recorded_pose_replay" if key == "generated_a" else None,
                      matched_inputs=metadata["matched_inputs"])
        sources.append(source)
    # Confirm all source methods really share conditions/actions/noise, independently of filenames.
    for case_id in CASES:
        entries = [cache[(case_id, method)] for method in METHODS]
        if any(entry[0]["matched_inputs"] != entries[0][0]["matched_inputs"] for entry in entries[1:]):
            raise ValueError("Compared methods do not share cached inputs")
        if any(not np.array_equal(entry[1]["initial"], entries[0][1]["initial"]) or
               not np.array_equal(entry[1]["factual_reference"], entries[0][1]["factual_reference"]) for entry in entries[1:]):
            raise ValueError("Methods differ in initial or factual reference images")
    random.Random(68920261127).shuffle(tasks)
    document = {"schema_version": 1, "package_id": "motion_review_20261127", "usage": "development_evaluation_only",
                "landmark_definition": DEFINITION, "tasks": tasks}
    dump(output / "review_tasks.json", document)
    dump(output / "identity_key.json", {"warning": "Do not inspect before completing blinded review.", "sources": sources})
    provenance = {"campaign": CAMPAIGN, "cohort_path": str(cohort_path), "cohort_sha256": digest(cohort_path),
                  "source_run_sha256": digest(run_root / "run.json"), "builder_path": "scripts/prepare_motion_review.py",
                  "builder_sha256": digest(Path(__file__)), "selected_frame_count": len(tasks),
                  "float_to_png": "round(saved clamped RGB01 *255) to uint8, no resize; original float frame hashes retained",
                  "calibration_records": 0, "verified_camera_projection": False, "physical_timing_verified": False,
                  "direction_only_scoring": "not_yet_validated; factual replay may be evaluated after independent visible-landmark review and detectable-motion checks",
                  "held_out_test_used": False, "labels_created": 0, "action_guidance_validated": False,
                  "generated_output_selection": "fixed complete endpoint strata; no visibility-based filtering"}
    dump(output / "provenance.json", provenance)
    schema = {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Independent motion review responses",
              "type": "object", "required": ["schema_version", "package_id", "usage", "landmark_definition", "tasks"],
              "properties": {"schema_version": {"const": 1}, "package_id": {"const": "motion_review_20261127"},
                  "usage": {"const": "development_evaluation_only"}, "landmark_definition": {"const": DEFINITION},
                  "tasks": {"type": "array", "minItems": 30, "maxItems": 30, "items": {"type": "object",
                      "required": list(tasks[0]), "properties": {
                          "task_id": {"type": "string"}, "image_path": {"type": "string"}, "image_sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                          "image_size_hw": {"const": [192, 320]}, "usage": {"const": "development_evaluation_only"},
                          "landmark_definition": {"const": DEFINITION}, "review_status": {"enum": ["unreviewed", "human_reviewed"]},
                          "visibility": {"enum": [None, *VISIBILITY]}, "gripper_xy": {"oneOf": [{"type": "null"}, {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}]},
                          "uncertainty_radius_pixels": {"type": ["number", "null"], "exclusiveMinimum": 0},
                          "multiple_grippers": {"enum": [None, "single", "multiple", "unknown"]}, "notes": {"type": "string"},
                          "reviewer": {"type": ["string", "null"]}, "reviewed_at": {"type": ["string", "null"]}}, "additionalProperties": False}}},
              "additionalProperties": False, "$comment": "The Python validator additionally checks immutable source identity, bounds and conditional response requirements; JSON Schema alone is insufficient."}
    dump(output / "review_schema.json", schema)
    (output / "index.html").write_text(HTML.replace("__DOCUMENT__", canonical(document).replace("</", "<\\/")), encoding="utf-8")
    dump(output / "validation.json", validate_responses(document, document))
    (output / "README.md").write_text(README, encoding="utf-8")
    files = sorted(p for p in output.rglob("*") if p.is_file())
    dump(output / "bundle_manifest.json", {"files": [{"path": str(p.relative_to(output)), "sha256": digest(p), "bytes": p.stat().st_size} for p in files]})
    return provenance


README = """# Independent motion review: 30 fixed development frames

Open `index.html` in a local browser. Click the gripper's visible pinch/jaw center,
choose visibility and multiplicity, and give an uncertainty radius in native pixels.
Use **ambiguous**, **occluded**, or **out of frame** instead of guessing. The image
is displayed at 2× but coordinates remain on the 320×192 source grid. Complete the
reviewer field and explicitly press **Save as human reviewed** for each task.
Download `motion_review_completed.json`; original files remain unchanged. You can
import that file to resume. Browser local storage is only a convenience; export
before closing. No method, branch, factual/generated status or expected action is
shown during annotation. Do not open `identity_key.json` until your review is saved.

The 30 tasks are all three original development cases, seed 0, original external
views. Each contributes the initial frame, factual slots 1/2/4, and generated final
slot 4 from replay/hold for M0, B_anchor and M2. Selection was fixed before export
and new landmark measurements; previous aggregate findings were already known.
This is an exploratory retrospective measurement set, not a pristine holdout.

Every response begins UNREVIEWED. Previous initial human coordinates are not copied
or displayed, so those can be independently rechecked. PNGs come from saved float
arrays with no resize; hashes and exact array slots are in the identity key.
Future frames are EVALUATION ONLY. They cannot supply guidance masks, action-loss
targets, camera calibration, or tracking templates. Hold has no observed factual
future. This set cannot validate full-trajectory tracking or arbitrary commanded
motion. Endpoint replay direction may become measurable if human uncertainty is
smaller than observed motion; no such conclusion is recorded yet.

Validate a completed export from the repository root:

```
/scratch/user/shig/cs689_causal_guidance/env/bin/python -B scripts/prepare_motion_review.py validate --responses /path/to/motion_review_completed.json --require-complete
```

The validator checks response structure and immutable sources, not reviewer
identity or measurement correctness. Human review and an independent second-pass
uncertainty check are still needed before scoring. The package contains no labels
or model performance scores.
"""

HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Independent gripper review</title>
<style>body{font:16px system-ui;max-width:1050px;margin:24px auto;padding:0 18px;color:#152738;background:#f8fafc}h1{font-size:26px}p{line-height:1.45}.panel{display:flex;gap:22px;flex-wrap:wrap}canvas{width:640px;height:auto;max-width:100%;border:2px solid #566b80;background:#eee;cursor:crosshair;image-rendering:auto}label{display:block;margin:12px 0}input,select,textarea,button{font:inherit;padding:7px;max-width:100%}textarea{width:300px;height:65px}button{margin:5px 5px 5px 0;cursor:pointer}.status{font-weight:bold;color:#6b4200}.error{color:#b02424}small{display:block}#counts{padding:10px;background:#e7edf5}#message{min-height:26px}.tools{margin-top:15px}</style>
<h1>Independent gripper landmark review</h1><p>Locate the <b>visible center of the gripper jaws/pinch region</b>, using the same anatomical point each time. If the landmark is hidden, duplicated, or unclear, record uncertainty rather than guessing. Annotate what you see; no expected motion is provided.</p><p id="counts"></p><label>Reviewer name or ID <input id="reviewer" autocomplete="name"></label><div class="panel"><div><canvas id="canvas" width="640" height="384"></canvas><small>Image display: 2×. All coordinates and uncertainty use the native 320×192 grid.</small><p id="coords">No point selected</p></div><div><div id="taskstatus" class="status"></div><label>Visibility <select id="visibility"><option value="">Choose</option><option>visible</option><option>occluded</option><option value="out_of_frame">out of frame</option><option>ambiguous</option></select></label><label>Grippers <select id="multiple"><option value="">Choose</option><option value="single">one identifiable gripper</option><option value="multiple">multiple/duplicated grippers</option><option value="unknown">cannot tell</option></select></label><label>Uncertainty radius (native pixels)<input id="radius" type="number" min="0.1" max="320" step="0.5" placeholder="e.g. 2"></label><label>Notes<textarea id="notes" placeholder="Visibility or landmark ambiguity"></textarea></label><button id="save">Save as human reviewed</button><button id="clear">Reset this task</button></div></div><p id="message" role="status"></p><div><button id="previous">← Previous</button><button id="next">Next →</button><button id="unreviewed">Next unreviewed</button></div><div class="tools"><button id="download">Download review JSON</button><label>Resume saved review <input id="import" type="file" accept=".json"></label></div><p>30 fixed development frames; all start unreviewed. Future images are for evaluation only. This package creates no action score or calibration. Save/export your work before closing. The source identity key is separate; leave it closed until annotation is complete.</p>
<script>
const original=__DOCUMENT__; let data=structuredClone(original), index=0, point=null, loadedImage=null;
const $=id=>document.getElementById(id), ctx=$('canvas').getContext('2d'); const storeKey='cs689-motion-review-20261127-v1';
const mutable=new Set(['review_status','visibility','gripper_xy','uncertainty_radius_pixels','multiple_grippers','notes','reviewer','reviewed_at']);
function safeImport(value){if(value.package_id!==original.package_id||value.schema_version!==1||value.usage!==original.usage||value.landmark_definition!==original.landmark_definition||value.tasks?.length!==30)throw Error('Wrong package');const ids=new Set();for(const t of value.tasks){const b=original.tasks.find(x=>x.task_id===t.task_id);if(!b||ids.has(t.task_id)||Object.keys(t).length!==Object.keys(b).length)throw Error('Changed task identity');ids.add(t.task_id);for(const k of Object.keys(b)){if(!(k in t)||(!mutable.has(k)&&JSON.stringify(t[k])!==JSON.stringify(b[k])))throw Error('Changed source metadata');}if(!['unreviewed','human_reviewed'].includes(t.review_status))throw Error('Invalid review status');}return value;}
try{const cached=localStorage.getItem(storeKey);if(cached)data=safeImport(JSON.parse(cached));}catch(e){$('message').textContent='No valid local autosave loaded. Original tasks remain available.';}
function persist(){try{localStorage.setItem(storeKey,JSON.stringify(data));}catch(e){$('message').textContent='Browser autosave unavailable. Download your review JSON.';}}
function draw(){ctx.clearRect(0,0,640,384);if(loadedImage)ctx.drawImage(loadedImage,0,0,640,384);if(point){ctx.strokeStyle='#ff2f56';ctx.lineWidth=2;ctx.beginPath();ctx.arc(point[0]*2,point[1]*2,8,0,Math.PI*2);ctx.stroke();ctx.beginPath();ctx.moveTo(point[0]*2-12,point[1]*2);ctx.lineTo(point[0]*2+12,point[1]*2);ctx.moveTo(point[0]*2,point[1]*2-12);ctx.lineTo(point[0]*2,point[1]*2+12);ctx.stroke();}$('coords').textContent=point?`Native x=${point[0].toFixed(1)}, y=${point[1].toFixed(1)}`:'No point selected';}
function render(){const t=data.tasks[index];point=t.gripper_xy?[...t.gripper_xy]:null;loadedImage=null;$('visibility').value=t.visibility||'';$('multiple').value=t.multiple_grippers||'';$('radius').value=t.uncertainty_radius_pixels??'';$('notes').value=t.notes||'';if(t.reviewer)$('reviewer').value=t.reviewer;$('taskstatus').textContent=t.review_status.toUpperCase();$('counts').textContent=`Frame ${index+1} of 30 · ${data.tasks.filter(x=>x.review_status==='human_reviewed').length} reviewed`;$('message').textContent='';draw();const img=new Image();const id=t.task_id;img.onload=()=>{if(data.tasks[index].task_id===id){loadedImage=img;draw();}};img.onerror=()=>{$('message').textContent='Image could not load. Keep index.html beside the frames folder.';};img.src=t.image_path;}
$('canvas').onclick=e=>{if(!loadedImage)return;const r=$('canvas').getBoundingClientRect(),cs=getComputedStyle($('canvas')),bx=parseFloat(cs.borderLeftWidth),by=parseFloat(cs.borderTopWidth),w=r.width-bx-parseFloat(cs.borderRightWidth),h=r.height-by-parseFloat(cs.borderBottomWidth);point=[Math.min(319.999,Math.max(0,(e.clientX-r.left-bx)/w*320)),Math.min(191.999,Math.max(0,(e.clientY-r.top-by)/h*192))];$('visibility').value='visible';draw();};
$('visibility').onchange=()=>{if($('visibility').value!=='visible'){point=null;$('radius').value='';draw();}};
$('save').onclick=()=>{try{const v=$('visibility').value,m=$('multiple').value,r=Number($('radius').value),reviewer=$('reviewer').value.trim();if(!reviewer)throw Error('Enter the human reviewer name or ID.');if(!v||!m)throw Error('Choose visibility and multiplicity.');if(v==='visible'&&(!point||!(r>0&&r<=320)||m!=='single'))throw Error('A visible landmark requires one gripper, a clicked point, and positive uncertainty radius. Otherwise choose ambiguous.');Object.assign(data.tasks[index],{review_status:'human_reviewed',visibility:v,gripper_xy:v==='visible'?point:null,uncertainty_radius_pixels:v==='visible'?r:null,multiple_grippers:m,notes:$('notes').value,reviewer,reviewed_at:new Date().toISOString()});persist();render();$('message').textContent='Saved. Move to the next frame when ready.';}catch(e){$('message').textContent=e.message;}};
$('clear').onclick=()=>{const id=data.tasks[index].task_id;data.tasks[index]=structuredClone(original.tasks.find(t=>t.task_id===id));persist();render();};
$('previous').onclick=()=>{index=(index+29)%30;render();};$('next').onclick=()=>{index=(index+1)%30;render();};$('unreviewed').onclick=()=>{for(let step=1;step<=30;step++){const j=(index+step)%30;if(data.tasks[j].review_status==='unreviewed'){index=j;render();return;}}$('message').textContent='All tasks reviewed. Download the JSON.';};
$('download').onclick=()=>{const blob=new Blob([JSON.stringify(data,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='motion_review_completed.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
$('import').onchange=async e=>{try{data=safeImport(JSON.parse(await e.target.files[0].text()));persist();render();$('message').textContent='Saved review imported.';}catch(error){$('message').textContent=error.message;}};
render();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("build")
    make.add_argument("--output", type=Path, default=ROOT / "annotations/motion_review_20261127")
    check = sub.add_parser("validate")
    check.add_argument("--package", type=Path, default=ROOT / "annotations/motion_review_20261127")
    check.add_argument("--responses", type=Path)
    check.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build(args.output), indent=2))
    else:
        manifest = json.loads((args.package / "bundle_manifest.json").read_text())
        for entry in manifest["files"]:
            path = (args.package / entry["path"]).resolve()
            if args.package.resolve() not in path.parents or digest(path) != entry["sha256"]:
                raise ValueError("Bundle file hash mismatch: " + entry["path"])
        original = json.loads((args.package / "review_tasks.json").read_text())
        responses = json.loads(args.responses.read_text()) if args.responses else original
        print(json.dumps(validate_responses(responses, original, args.require_complete), indent=2))


if __name__ == "__main__":
    main()
