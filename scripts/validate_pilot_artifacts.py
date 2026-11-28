#!/usr/bin/env python3
"""Validate an entire saved locality campaign without inference or file mutation."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from evaluate_pilot import load_pair, file_hash, MATCH_FIELDS, METHODS, source_contract
from causal_guidance.utils.provenance import digest_json


def array_hash(array):
    return hashlib.sha256(str(array.shape).encode()+str(array.dtype).encode()+array.tobytes()).hexdigest()


def contained(root, relative):
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("Artifact path escapes the campaign")
    return path


def finite_arrays(path):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    if not arrays or any(not np.issubdtype(a.dtype, np.number) and a.dtype != bool for a in arrays.values()):
        raise ValueError("Array archive must contain numeric/binary data")
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Nonfinite values in saved arrays")
    return arrays


def source_snapshot(root, run):
    """Verify archived source rather than comparing with a later live checkout."""
    snapshot = root / "source_snapshot.tar.gz"
    with tarfile.open(snapshot, "r:gz") as archive:
        names = [m.name for m in archive.getmembers() if m.isfile()]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate paths in source snapshot")
        source = hashlib.sha256()
        for prefix in ("src", "scripts"):
            for name in sorted(n for n in names if n.startswith(prefix+"/") and n.endswith(".py")):
                source.update(name.encode())
                source.update(archive.extractfile(name).read())
        if source.hexdigest() != run["source_digest"]:
            raise ValueError("Archived executed-source digest differs from run metadata")
        cohort_bytes = archive.extractfile(run["config"]["cohort"]).read()
        if hashlib.sha256(cohort_bytes).hexdigest() != run["cohort_sha256"]:
            raise ValueError("Archived cohort hash differs from run metadata")
        cohort = json.loads(cohort_bytes)
        cases = cohort["cases"] if isinstance(cohort, dict) else cohort
        masks = {}
        for case in cases:
            if case["mask_path"] not in names:
                continue  # A subset campaign archives only its selected masks.
            raw = archive.extractfile(case["mask_path"]).read()
            if hashlib.sha256(raw).hexdigest() != case["mask_sha256"]:
                raise ValueError("Archived mask differs from the frozen cohort")
            if Path(case["mask_path"]).suffix == ".npy":
                mask = np.load(io.BytesIO(raw), allow_pickle=False)
            else:
                from PIL import Image
                mask = np.asarray(Image.open(io.BytesIO(raw)).convert("L"))
            masks[case["case_id"]] = mask > 0
            if source_contract(case)["source_role"]!="legacy_recorded_validation":
                if case["source_role"]=="official_new_setup_initial_snapshot" and case["start_idx"]!=0:
                    raise ValueError("Official initial snapshots may consume only frame/state zero")
                candidate_path=case["candidate_manifest"]
                annotation_path=str(Path(case["dataset_root"])/case["annotation_path"])
                if candidate_path not in names or annotation_path not in names:
                    raise ValueError("Extended source snapshot omits pinned candidates or annotation")
                candidate_bytes=archive.extractfile(candidate_path).read()
                annotation_bytes=archive.extractfile(annotation_path).read()
                annotation_hash=hashlib.sha256(annotation_bytes).hexdigest()
                if annotation_hash!=case["annotation_sha256"]:
                    raise ValueError("Archived source annotation differs from reviewed cohort")
                candidates=[json.loads(line) for line in candidate_bytes.splitlines() if line.strip()]
                selected=[r for r in candidates if r["case_id"]==case["case_id"]]
                if len(selected)!=1 or selected[0]["annotation_sha256"]!=annotation_hash:
                    raise ValueError("Archived candidate does not pin the selected annotation")
                if selected[0]["observed_initial_index"]!=case["start_idx"] or str(selected[0]["episode_id"])!=str(case["episode_id"]):
                    raise ValueError("Archived candidate frame/episode differs from cohort")
                annotation=json.loads(annotation_bytes)
                if str(annotation["episode_id"])!=str(case["episode_id"]):
                    raise ValueError("Archived annotation episode differs from cohort")
                case["_archived_annotation_states"]=annotation["states"]
                case["_archived_candidate_sha256"]=hashlib.sha256(candidate_bytes).hexdigest()
                case["_archived_annotation_sha256"]=annotation_hash
                from PIL import Image
                images=[]
                for path,expected in zip(case["initial_image_paths"],case["initial_image_sha256s"]):
                    if path not in names:
                        raise ValueError("Extended source snapshot omits an audited initial image")
                    content=archive.extractfile(path).read()
                    if hashlib.sha256(content).hexdigest()!=expected:
                        raise ValueError("Archived initial image differs from reviewed cohort")
                    images.append(np.asarray(Image.open(io.BytesIO(content)).convert("RGB")))
                if len(images)!=3 or any(a.shape!=(192,320,3) for a in images):
                    raise ValueError("Archived initial images violate the three-view input contract")
                case["_archived_initial_uint8"]=np.stack(images)
    return cases, masks, file_hash(snapshot)


def verify_action_controls(arrays, contract):
    """Validate requested action semantics before native normalization/clipping."""
    a,b=arrays["replay_requested_poses"],arrays["hold_requested_poses"]
    history=np.repeat(a[6:7],7,axis=0)
    if not np.array_equal(a[:7],history) or not np.array_equal(b[:7],history):
        raise ValueError("Action history/current slot must repeat the same observed pose")
    if contract["action_family"]=="replay_hold":
        if not np.array_equal(b[6:],np.repeat(a[6:7],5,axis=0)):
            raise ValueError("Hold conditioning is not the current absolute pose")
    else:
        current=a[6].copy()
        expected_a=np.repeat(current[None],11,axis=0)
        expected_b=expected_a.copy()
        ramp=np.arange(5)*contract["translation_magnitude_m"]/4
        expected_a[6:,0]+=ramp
        expected_b[6:,0]-=ramp
        if not np.allclose(a,expected_a,atol=1e-9,rtol=0) or not np.allclose(b,expected_b,atol=1e-9,rtol=0):
            raise ValueError("Synthetic controls do not implement the declared opposite-x ramps")
    if np.max(np.abs(arrays["replay_effective_poses"][6:]-arrays["hold_effective_poses"][6:]))<=1e-6:
        raise ValueError("Action pair collapses after normalization/clipping")


def verify_inputs(root, case, seed, expected_mask):
    if expected_mask.shape!=(192,320) or not .01<=float(expected_mask.mean())<=.8:
        raise ValueError("Archived mask has invalid dimensions or coverage")
    folder = contained(root, f"inputs/{case['case_id']}_seed{seed}")
    metadata = json.loads((folder/"provenance.json").read_text())
    contract=source_contract(case)
    if source_contract(metadata)!=contract or source_contract(metadata.get("case",{}))!=contract:
        raise ValueError("Cached input source/action contract differs from archived cohort")
    if "_archived_candidate_sha256" in case:
        if metadata.get("candidate_manifest_sha256")!=case["_archived_candidate_sha256"] or metadata.get("source_annotation_sha256")!=case["_archived_annotation_sha256"]:
            raise ValueError("Cached provenance source hashes differ from archived inputs")
    if file_hash(folder/"inputs.npz") != metadata.get("inputs_sha256"):
        raise ValueError("Cached input archive changed")
    arrays = finite_arrays(folder/"inputs.npz")
    shape = (3,5,3,192,320)
    required_shapes = {"initial": (3,3,192,320), "condition_latents": (1,4,72,40),
        "history_latents": (1,6,4,72,40), "raw_noise": (1,5,4,72,40),
        "mask": (192,320), "replay_requested_poses": (11,7), "hold_requested_poses": (11,7),
        "replay_effective_poses": (11,7), "hold_effective_poses": (11,7),
        "frame_indices": (5,) if contract["factual_reference_validated"] else (1,)}
    if contract["factual_reference_validated"]:
        required_shapes.update(factual_reference=shape,reference_original_uint8=(3,5,192,320,3))
    else:
        required_shapes["initial_original_uint8"]=(3,192,320,3)
        if any(k in arrays for k in ("factual_reference","reference_original_uint8")):
            raise ValueError("Snapshot-only inputs must not contain unverified future references")
    if any(key not in arrays or arrays[key].shape != expected for key, expected in required_shapes.items()):
        raise ValueError("Cached input shape/schema differs from the native contract")
    count=5 if contract["factual_reference_validated"] else 1
    if not np.array_equal(arrays["frame_indices"], np.arange(case["start_idx"],case["start_idx"]+count)):
        raise ValueError("Cached input frame alignment changed")
    if contract["factual_reference_validated"]:
        original = arrays["reference_original_uint8"]
        if original.dtype != np.uint8 or not np.array_equal(arrays["factual_reference"], original.transpose(0,1,4,2,3).astype(np.float32)/255):
            raise ValueError("Factual reference is not the saved original RGB conversion")
        if not np.array_equal(arrays["initial"], arrays["factual_reference"][:,0]):
            raise ValueError("Observed initial differs from factual current slot")
    else:
        original=arrays["initial_original_uint8"]
        if original.dtype!=np.uint8 or not np.array_equal(arrays["initial"],original.transpose(0,3,1,2).astype(np.float32)/255):
            raise ValueError("Snapshot initial differs from the saved original RGB conversion")
    if not np.array_equal(arrays["mask"],expected_mask):
        raise ValueError("Cached mask differs from archived frozen mask")
    if not np.array_equal(arrays["history_latents"],np.repeat(arrays["condition_latents"][:,None],6,axis=1)):
        raise ValueError("Cached history is not the declared repeated initial realization")
    verify_action_controls(arrays,contract)
    if "_archived_initial_uint8" in case:
        initial=case["_archived_initial_uint8"].transpose(0,3,1,2).astype(np.float32)/255
        if not np.array_equal(arrays["initial"],initial):
            raise ValueError("Cached current image differs from archived audited input")
        if contract["action_family"]=="replay_hold":
            expected=np.asarray([case["_archived_annotation_states"][int(i)] for i in arrays["frame_indices"]],dtype=np.float64)
            if not np.array_equal(arrays["replay_requested_poses"][6:],expected):
                raise ValueError("Replay conditioning differs from archived recorded poses")
        elif not np.array_equal(arrays["replay_requested_poses"][6],np.asarray(case["_archived_annotation_states"][case["start_idx"]],dtype=np.float64)):
            raise ValueError("Synthetic controls do not start at the archived snapshot pose")
    matched = {"condition_sha256":array_hash(arrays["condition_latents"]),
        "history_sha256":array_hash(arrays["history_latents"]),"noise_sha256":array_hash(arrays["raw_noise"]),
        "actions_sha256":digest_json({"replay":arrays["replay_effective_poses"].tolist(),
                                      "hold":arrays["hold_effective_poses"].tolist()}),
        "mask_sha256":case["mask_sha256"]}
    if metadata.get("matched_inputs")!=matched or metadata.get("case",{}).get("case_id")!=case["case_id"]:
        raise ValueError("Cached input provenance does not match actual arrays")
    return arrays, matched


def verify_artifact_list(folder, metadata, verify_video_decode):
    declared = {}
    for item in metadata.get("artifacts",[]):
        path = contained(folder,item["path"])
        if path in declared or not path.is_file() or item.get("bytes",0)<=0:
            raise ValueError("Missing, empty, duplicate or unsafe pair artifact")
        if path.stat().st_size!=item["bytes"] or file_hash(path)!=item.get("sha256"):
            raise ValueError("Pair artifact size/hash mismatch: "+path.name)
        declared[path] = item
    required = {folder/"arrays.npz",folder/"guidance_diagnostics.json"}
    required |= {folder/f"{branch}_view{view}.mp4" for branch in ("a","b") for view in range(3)}
    if not required.issubset(declared):
        raise ValueError("Pair artifact manifest omits required arrays/diagnostics/six videos")
    if metadata["arrays_sha256"]!=declared[folder/"arrays.npz"]["sha256"]:
        raise ValueError("Pair array hash declarations disagree")
    if verify_video_decode:
        import mediapy,imageio_ffmpeg
        mediapy.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        for path in required:
            if path.suffix==".mp4":
                video=mediapy.read_video(path)
                if video.shape!=(5,192,320,3) or not np.isfinite(video).all():
                    raise ValueError("Decoded display video has unexpected frames/shape")
    return declared


def verify_diagnostics(folder, metadata, arrays, inputs, declared):
    diagnostic = json.loads((folder/"guidance_diagnostics.json").read_text())
    settings=metadata["settings"]
    for key in ("gradient_mode","guidance_steps","step_size","trust_ratio"):
        if diagnostic.get(key)!=settings.get(key):
            raise ValueError("Guidance diagnostic settings disagree with pair metadata")
    if diagnostic.get("method")!=metadata["method"] or diagnostic.get("future_slots")!=[1,2,3,4]:
        raise ValueError("Guidance diagnostic identity/frame contract differs")
    if diagnostic.get("guidance_decode_policy")!="sequence_safe_5_frames_per_view":
        raise ValueError("Guidance used an unexpected decoder")
    expected_trace=[{"before":i,"after":i+1} for i in range(50)]
    if diagnostic.get("solver_advances")!=[50,50] or diagnostic.get("scheduler_step_trace")!=[expected_trace,expected_trace]:
        raise ValueError("Scheduler did not advance exactly once per branch/native step")
    if diagnostic.get("effective_poses_a")!=inputs["replay_effective_poses"].tolist() or diagnostic.get("effective_poses_b")!=inputs["hold_effective_poses"].tolist():
        raise ValueError("Guidance diagnostics use different effective actions")
    weights = (0.,0.) if metadata["method"]=="M0" else (settings["anchor_weight"],0. if metadata["method"]=="B_anchor" else settings["pair_weight"])
    if (diagnostic.get("anchor_weight"),diagnostic.get("pair_weight"))!=weights:
        raise ValueError("Method loss weights do not implement the declared comparison")
    active=settings["step_size"]>0 and settings["trust_ratio"]>0 and any(v>0 for v in weights)
    records=diagnostic.get("guidance_records",[])
    expected_steps=settings["guidance_steps"] if active else []
    if [r.get("step") for r in records]!=expected_steps:
        raise ValueError("Guidance correction records are missing or extra")
    applied=skipped=0
    for correction in records:
        if len(correction.get("branches",[]))!=2:
            raise ValueError("Missing branch correction diagnostics")
        for loss_name in ("loss_before","loss_after"):
            values=correction.get(loss_name,{})
            if not values or any(not isinstance(v,(int,float)) or not np.isfinite(v) for v in values.values()):
                raise ValueError("Invalid saved guidance loss")
        for branch in correction["branches"]:
            delta=branch.get("realized_delta_rms")
            bound=branch.get("trust_bound")
            if delta is None or bound is None or not np.isfinite(delta) or not np.isfinite(bound) or delta<0 or bound<0 or delta>bound*(1+1e-6):
                raise ValueError("Saved correction violates finite trust region")
            if branch.get("status")=="applied":
                if not branch.get("gradient_nonzero") or delta<=0:
                    raise ValueError("Applied correction lacks nonzero gradient/update evidence")
                applied+=1
            elif branch.get("status")=="skipped" and branch.get("reason"):
                skipped+=1
            else:
                raise ValueError("Correction status/reason missing")
    if active:
        if folder/"gradient_evidence.npz" not in declared:
            raise ValueError("Active guidance lacks its saved input-gradient evidence")
        gradients=finite_arrays(folder/"gradient_evidence.npz")
        for branch in (0,1):
            for key in (f"branch{branch}_latent_gradient",f"branch{branch}_clean_gradient"):
                if key not in gradients or gradients[key].shape!=(1,5,4,72,40):
                    raise ValueError("Saved gradient layout differs from current latent")
    for key in ("latents_a","latents_b"):
        if key not in arrays or arrays[key].shape!=(3,5,4,24,40) or not np.isfinite(arrays[key]).all():
            raise ValueError("Missing finite final latent arrays")
    return {"applied_branch_corrections":applied,"skipped_branch_corrections":skipped,
            "guidance_active":active}


def validate_pilot_artifacts(output_dir, verify_video_decode=False, allow_synthetic=False):
    root=Path(output_dir).resolve()
    run=json.loads((root/"run.json").read_text())
    cfg=run.get("config",{})
    if run.get("status")!="completed" or cfg.get("active_phase")!=2 or cfg.get("split")!="dev" or not cfg.get("cohort"):
        raise ValueError("Pilot campaign is not a completed development Phase2 run")
    if run.get("holdout_consumed") is not False or run.get("frozen_state_unchanged") is not True:
        raise ValueError("Holdout/frozen-model evidence is missing")
    if not isinstance(run.get("source_digest"),str) or len(run["source_digest"])!=64:
        raise ValueError("Executed source digest missing")
    cases,masks,snapshot_hash=source_snapshot(root,run)
    cohort={case["case_id"]:case for case in cases}
    selected=cfg.get("case_ids") or list(cohort)
    seeds,methods=cfg.get("seeds",[]),cfg.get("methods",[])
    if len(set(selected))!=len(selected) or not set(selected).issubset(cohort) or not selected:
        raise ValueError("Campaign declares invalid or duplicate cases")
    if not seeds or any(type(s) is not int for s in seeds) or len(set(seeds))!=len(seeds):
        raise ValueError("Campaign seeds must be distinct integers")
    if not methods or not set(methods).issubset(METHODS) or len(set(methods))!=len(methods):
        raise ValueError("Campaign methods invalid or duplicated")
    expected={(case,seed,method) for case in selected for seed in seeds for method in methods}
    inputs={}
    for case in selected:
        if case not in masks:
            raise ValueError("Selected case mask absent from the archived snapshot")
        for seed in seeds:
            inputs[(case,seed)]=verify_inputs(root,cohort[case],seed,masks[case])
    regular,controls={},[]
    aggregate_diagnostics={"applied_branch_corrections":0,"skipped_branch_corrections":0}
    for path in sorted(root.rglob("pair.json")):
        metadata,arrays=load_pair(path,allow_synthetic=allow_synthetic)
        if arrays is None:
            raise ValueError("Completed campaign contains an incomplete or failed pair")
        identity=(metadata["case_id"],metadata["seed"],metadata["method"])
        if identity not in expected or metadata.get("source_digest")!=run["source_digest"]:
            raise ValueError("Pair identity or executed source differs from campaign")
        if metadata.get("experiment_id")!=run["run_id"] or str(metadata.get("slurm_job_id"))!=str(run.get("slurm_job_id")):
            raise ValueError("Pair belongs to a different experiment/job")
        case=cohort[metadata["case_id"]]
        if source_contract(metadata)!=source_contract(case):
            raise ValueError("Pair source/action contract differs from archived cohort")
        cached,matched=inputs[identity[:2]]
        if metadata["matched_inputs"]!=matched or metadata["selected_view"]!=case["selected_view"] or metadata["scene_id"]!=case["scene_id"]:
            raise ValueError("Pair conditioning, mask, camera or scene differs from fixed cohort")
        copied=("initial","mask","factual_reference") if source_contract(case)["factual_reference_validated"] else ("initial","mask")
        for key in copied:
            if not np.array_equal(arrays[key],cached[key]):
                raise ValueError("Pair copied input differs from cached input: "+key)
        if arrays["generated_a"].shape!=(3,5,3,192,320):
            raise ValueError("Pilot output resolution/horizon differs from native")
        declared=verify_artifact_list(path.parent,metadata,verify_video_decode)
        counts=verify_diagnostics(path.parent,metadata,arrays,cached,declared)
        if metadata.get("stage")=="equivalence":
            if cfg.get("stage")!="smoke" or metadata["method"]!="M2" or metadata["settings"].get("step_size")!=0:
                raise ValueError("Unexpected equivalence-stage control")
            controls.append((metadata,{k:arrays[k] for k in ("latents_a","latents_b","generated_a","generated_b")}))
        else:
            if identity in regular or metadata.get("stage")!=cfg.get("stage") or metadata.get("settings")!=cfg.get("guidance"):
                raise ValueError("Duplicate or inconsistent scientific pair")
            retained={k:arrays[k] for k in ("latents_a","latents_b","generated_a","generated_b")} if cfg.get("stage")=="smoke" and metadata['method']=='M0' else None
            regular[identity]=(metadata,retained)
            for key in aggregate_diagnostics:aggregate_diagnostics[key]+=counts[key]
    if set(regular)!=expected:
        raise ValueError("Completed campaign lacks the exact declared case/seed/method matrix")
    declared_paths=[contained(root,x) for x in run.get("pairs",[])]
    actual_paths=[Path(item[0]["metadata_path"]).parent for item in regular.values()]
    if len(declared_paths)!=len(set(declared_paths)) or set(declared_paths)!=set(actual_paths):
        raise ValueError("Root pair list does not match validated scientific pair directories")
    if cfg.get("stage")=="smoke" and "M0" in methods:
        if len(controls)!=len(selected)*len(seeds):
            raise ValueError("Smoke campaign lacks exactly one zero-strength control per unit")
        for metadata,arrays in controls:
            native=regular[(metadata['case_id'],metadata['seed'],'M0')][1]
            for key in ("latents_a","latents_b","generated_a","generated_b"):
                if not np.allclose(arrays[key],native[key],atol=1e-5,rtol=1e-5):
                    raise ValueError("Saved zero-strength control differs from M0")
        checks=run.get("checks",{})
        if not checks.get("native_vs_guided_M0",{}).get("within_tolerance") or not checks.get("zero_strength"):
            raise ValueError("Smoke campaign equivalence checks missing")
        if not all(x.get("within_tolerance") for x in checks['zero_strength'].values()):
            raise ValueError("Smoke zero-strength equivalence check failed")
    return {"status":"completed","artifact_validation":"passed","run_id":run["run_id"],
        "pairs":len(regular),"branches":2*len(regular),"cases":len(selected),"seeds":seeds,"methods":methods,
        "declared_scene_labels":len({cohort[c]['scene_id'] for c in selected}),"physical_scene_independence_verified":False,
        "equivalence_controls":len(controls),"source_snapshot_sha256":snapshot_hash,
        "source_digest":run['source_digest'],"run_record_sha256":file_hash(root/'run.json'),
        "all_artifact_hashes_verified":True,"display_videos_redecoded":verify_video_decode,
        "frozen_state_unchanged":True,**aggregate_diagnostics}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--decode-videos',action='store_true')
    args=parser.parse_args(argv)
    print(json.dumps(validate_pilot_artifacts(args.run,args.decode_videos),indent=2))


if __name__=='__main__':main()
