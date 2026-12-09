#!/usr/bin/env python3
"""Fresh inference for the reported locality design; no historical outputs required.

Use --plan to verify external inputs without importing torch, or --run to execute
on CUDA. Re-encoding uses the original case/seed streams, but numerical equality
with the archived experiment is not asserted. Only the four primary locality
metrics are reproduced here, not the secondary PSNR/SSIM or original runtimes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from causal_guidance.utils.provenance import atomic_json, digest_json
from causal_guidance.sampling.long_rollout import (
    initialize_branch, prepare_chunk, append_endpoint, pack_endpoint,
    make_pose_sequences, stitch_chunks, timeline,
)

CASES = {"short": (("899", 8), ("1799", 23), ("18599", 14)),
         "long": (("18599", 14), ("199", 6))}
METHODS = {"M0": ("M0", 0.), "B_anchor": ("B_anchor", 0.),
           "M2_full": ("M2", 1.), "M2_quarter": ("M2", .25)}
METRICS = ("Dobs", "pair_gap", "R0", "Dself")
SETTINGS = dict(guidance_steps=[30, 40, 45], step_size=.001,
                trust_ratio=.001, anchor_weight=1., gradient_mode="exact_current_step")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def contained(root, relative):
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Expected a relative dependency path")
    path = (Path(root) / name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Dependency escapes its specified directory")
    return path


def verify_file(path, pin):
    """Stream both publisher SHA256 and Git blob checks without loading weights."""
    size = pin["size_bytes"]
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or wrong-sized dependency: {path}")
    h = hashlib.sha256(); blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block); blob.update(block)
    if not (pin.get("sha256") or pin.get("git_blob_sha1")):
        raise ValueError("Dependency lacks a content pin")
    for key, actual in (("sha256", h.hexdigest()), ("git_blob_sha1", blob.hexdigest())):
        if pin.get(key) and pin[key] != actual:
            raise ValueError(f"{key} mismatch: {path}")
    return h.hexdigest()


def load_mask(path):
    value = np.load(path, allow_pickle=False)
    if value.dtype != np.uint8 or value.shape != (192, 320) or not np.isin(value, [0, 1]).all():
        raise ValueError(f"Mask must be binary uint8 [192,320]: {path}")
    if value.mean() < .01:
        raise ValueError(f"Mask support is negligible: {path}")
    return value


def verify_downloads(dependencies, assets):
    pins = {}
    if dependencies["schema_version"] != 1 or len(dependencies["models"]) != 20:
        raise ValueError("Expected the pinned 20 model files")
    for entry in dependencies["models"]:
        path = contained(assets, Path(entry["relative_path"]).relative_to("assets"))
        if str(path) in pins: raise ValueError("Duplicate dependency")
        pins[str(path)] = verify_file(path, entry)
    return pins


def git_file(upstream, relative):
    return subprocess.check_output(["git", "-C", str(upstream), "show", f"HEAD:{relative}"])


def verify_video(upstream, path):
    relative = path.relative_to(upstream).as_posix()
    blob = git_file(upstream, relative)
    match = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?", blob)
    if match:
        pin = {"size_bytes": int(match[2]), "sha256": match[1].decode()}
    else:
        if blob.startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Malformed Git LFS pointer: {relative}")
        pin = {"size_bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    return verify_file(path, pin)


def build_plan(args):
    from causal_guidance.backbone.ctrl_world_adapter import verify_upstream
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("Output must be a new directory; existing work is never overwritten")
    upstream = verify_upstream(args.upstream)
    dep_path = ROOT / "submission/dependencies.json"
    deps = json.loads(dep_path.read_text())
    pins = verify_downloads(deps, args.assets)
    sources = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve(), dep_path]
    pins.update({str(p): sha(p) for p in sources})
    stat = contained(upstream, "dataset_meta_info/droid/stat.json")
    if stat.read_bytes() != git_file(upstream, stat.relative_to(upstream).as_posix()):
        raise ValueError("Native normalization statistics changed")
    pins[str(stat)] = sha(stat)
    chunks = 1 if args.study == "short" else 6
    cases = []
    base = upstream / "dataset_example/droid_subset"
    for episode, start in CASES[args.study]:
        case_id = f"official_{episode}_start{start}"
        path = contained(base, f"annotation/val/{episode}.json")
        if path.read_bytes() != git_file(upstream, path.relative_to(upstream).as_posix()):
            raise ValueError("Annotation differs from pinned upstream")
        annotation = json.loads(path.read_text()); states = np.asarray(annotation["states"], dtype=np.float64)
        if str(annotation["episode_id"]) != episode or states.ndim != 2 or states.shape[1] != 7 or not np.isfinite(states).all():
            raise ValueError("Invalid recorded episode/poses")
        mapping = timeline(start, chunks, len(states))
        if len(annotation["videos"]) != 3: raise ValueError("Three source cameras required")
        videos = [contained(base, row["video_path"]) for row in annotation["videos"]]
        expected = [contained(base, f"videos/val/{episode}/{v}.mp4") for v in range(3)]
        if videos != expected: raise ValueError("Unexpected camera order/identity")
        pins[str(path)] = sha(path)
        for video in videos: pins[str(video)] = verify_video(upstream, video)
        mask_paths = [contained(args.masks, f"{case_id}__view{v}.npy") for v in (0, 1)]
        for path in mask_paths:
            load_mask(path)
            pins[str(path)] = sha(path)
        cases.append(dict(case_id=case_id, start=start, annotation=str(path),
                          videos=list(map(str, videos)), masks=list(map(str, mask_paths)), timeline=mapping))
    seeds = [0, 1] if args.study == "short" else [0]
    return dict(kind="fresh_reproduction", study=args.study, cases=cases, seeds=seeds,
                chunks=chunks, methods=list(METHODS), guidance=SETTINGS, input_sha256=pins,
                scientific_pairs=len(cases)*len(seeds)*chunks*4,
                technical_pairs=2 + (2 if args.study == "long" else 0),
                limitations="Fresh encoding/noise, not replay of archived tensors; no claim of identical scores. "
                "User-supplied masks are fixed within the run; scores depend on their regions. "
                "Primary locality metrics only; no action accuracy, PSNR/SSIM, or timing reproduction claim.")


def frame_metrics(a, b, initial, masks):
    """FP64 per-camera metrics; slot zero excluded from all future averages."""
    if a.shape != b.shape or a.ndim != 5 or a.shape[0] != 3 or a.shape[2:] != initial.shape[1:]:
        raise ValueError("Expected matching [3,time,3,H,W] generated arrays")
    if a.shape[1] < 2 or initial.shape != (3, *a.shape[2:]): raise ValueError("Invalid initial image/horizon")
    if any(not np.isfinite(x).all() or x.min() < 0 or x.max() > 1 for x in (a, b, initial)):
        raise ValueError("Metrics require finite RGB values in [0,1]")
    rows = []
    for view in (0, 1):
        mask = np.asarray(masks[view], dtype=bool)
        if mask.shape != a.shape[-2:] or not mask.any(): raise ValueError("Invalid metric mask")
        aa, bb, target = a[view].astype(np.float64), b[view].astype(np.float64), initial[view].astype(np.float64)
        r0 = .5*(np.abs(aa[0]-target)[:,mask].mean()+np.abs(bb[0]-target)[:,mask].mean())
        for t in range(a.shape[1]):
            rows.append(dict(view_scope=str(view), frame=t, nominal_seconds=t/5,
                Dobs=float(.5*(np.abs(aa[t]-target)[:,mask].mean()+np.abs(bb[t]-target)[:,mask].mean())),
                pair_gap=float(np.abs(aa[t]-bb[t])[:,mask].mean()), R0=float(r0),
                Dself=float(.5*(np.abs(aa[t]-aa[0])[:,mask].mean()+np.abs(bb[t]-bb[0])[:,mask].mean()))))
    rows += [dict(view_scope="both_external_equal", frame=t, nominal_seconds=t/5,
                  **{k:float(np.mean([r[k] for r in rows if r["frame"] == t])) for k in METRICS})
             for t in range(a.shape[1])]
    return rows


def summarize_frames(rows):
    result = []
    last = max(r["frame"] for r in rows)
    intervals = {"all_future": (1, last)}
    if last > 4: intervals.update(first_four_future=(1, 4), later_twenty_future=(5, last))
    for view in ("0", "1", "both_external_equal"):
        for interval, (begin, end) in intervals.items():
            selected = [r for r in rows if r["view_scope"] == view and begin <= r["frame"] <= end]
            result.append(dict(view_scope=view, interval=interval, **{k:float(np.mean([r[k] for r in selected])) for k in METRICS}))
    return result


def assert_control(reference, current, active=False):
    for kind in ("native", "gradients"):
        first, second = reference[kind], current[kind]
        if first.keys() != second.keys() or any(first[k].dtype != second[k].dtype or not np.array_equal(first[k], second[k]) for k in first):
            raise RuntimeError(f"Control {kind} differ")
    normalize = lambda d: {k:v for k,v in d.items() if k not in ("method", "denoising_seconds")}
    if normalize(reference["diagnostics"]) != normalize(current["diagnostics"]):
        raise RuntimeError("Control diagnostics differ")
    if active:
        expected = {f"branch{b}_{k}" for b in (0,1) for k in ("step","latent_gradient","clean_gradient")}
        if set(current["gradients"]) != expected:
            raise RuntimeError("Active control lacks first-step gradient evidence")
        branches = [b for r in current["diagnostics"]["guidance_records"] for b in r["branches"]]
        if len(branches) != 6 or not all(b["status"] == "applied" and b["realized_delta_rms"] > 0 for b in branches):
            raise RuntimeError("Active zero-pair control did not exercise all six corrections")
    return {"passed": True, "exact_native_and_gradient_equality": True, "active_zero_pair": active}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def encode_initial(agent, initial, case_id, seed):
    import torch
    encoding_seed = int(digest_json([case_id, seed, "observed_encoding"])[:8], 16)
    noise_seed = int(digest_json([case_id, seed, "initial_noise"])[:16], 16) % 2**63
    generator = torch.Generator(device=agent.device).manual_seed(encoding_seed)
    with torch.no_grad():
        latents = [agent.model.pipeline.vae.encode(torch.from_numpy(view[None]).to(agent.device, agent.dtype)*2-1)
                   .latent_dist.sample(generator=generator)*agent.model.pipeline.vae.config.scaling_factor for view in initial]
    condition = torch.cat(latents, dim=2)
    noise = torch.randn((1,5,4,72,40), device=agent.device, dtype=agent.dtype,
                        generator=torch.Generator(device=agent.device).manual_seed(noise_seed))
    return condition.detach().float().cpu().numpy(), noise, encoding_seed, noise_seed


def execute_pair(agent, blocks, noise, initial, masks, method, folder, zero=False):
    import torch
    from causal_guidance.backbone.ctrl_world_adapter import decode_views
    from causal_guidance.sampling.guided import sample_guided_pair
    folder.mkdir(parents=True, exist_ok=False)
    tensor = lambda x: torch.from_numpy(x.copy()).to(agent.device, agent.dtype)
    sampling_method, weight = ("M2", 0.) if zero else METHODS[method]
    inputs = {f"{key}_{branch}":blocks[branch][key] for branch in ("a", "b")
              for key in ("condition_latents", "history_latents", "requested_poses")}
    inputs.update(raw_noise=noise.detach().float().cpu().numpy(), initial=initial, mask0=masks[0], mask1=masks[1])
    np.savez_compressed(folder/"inputs.npz", **inputs)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); started=time.perf_counter()
    result = sample_guided_pair(agent, blocks["a"]["requested_poses"], blocks["b"]["requested_poses"],
        tensor(blocks["a"]["condition_latents"]), tensor(blocks["a"]["history_latents"]), noise.clone(),
        torch.from_numpy(initial).to(agent.device), {v:torch.from_numpy(masks[v]).to(agent.device) for v in (0,1)},
        method=sampling_method, pair_weight=weight, condition_b=tensor(blocks["b"]["condition_latents"]),
        history_b=tensor(blocks["b"]["history_latents"]), **SETTINGS)
    native = {}
    for branch in ("a", "b"):
        latents = result["latents_"+branch]
        raw = decode_views(agent.model.pipeline.vae, latents, "sequence_safe", 5).float().cpu().numpy()
        if raw.shape != (3,5,3,192,320) or not np.isfinite(raw).all(): raise RuntimeError("Invalid decoded output")
        native.update({"latents_"+branch:latents.detach().float().cpu().numpy(), "raw_vae_"+branch:raw,
                       "generated_"+branch:np.clip(raw/2+.5, 0, 1)})
    gradients = {f"branch{b}_{k}":v.detach().float().cpu().numpy() if hasattr(v,"detach") else np.asarray(v)
                 for b, values in result["gradient_evidence"].items() for k,v in values.items()}
    diagnostics = result["diagnostics"]
    expected = set() if sampling_method == "M0" else {f"branch{b}_{k}" for b in (0,1) for k in ("step","latent_gradient","clean_gradient")}
    if set(gradients) != expected or any(not np.isfinite(v).all() for v in gradients.values()):
        raise RuntimeError("Missing or nonfinite first-step gradient evidence")
    if diagnostics["solver_advances"] != [50,50] or diagnostics["denoiser_evaluations"] != ([50,50] if method=="M0" else [56,56]):
        raise RuntimeError("Unexpected sampling counters")
    if not np.array_equal(noise.float().cpu().numpy(),inputs["raw_noise"]): raise RuntimeError("Noise changed")
    torch.cuda.synchronize()
    np.savez_compressed(folder/"arrays.npz", **native)
    if gradients: np.savez_compressed(folder/"gradient_evidence.npz", **gradients)
    atomic_json(folder/"diagnostics.json", diagnostics)
    atomic_json(folder/"pair.json", dict(status="completed", method=method, technical_control=zero or "controls" in folder.parts,
        settings={**SETTINGS,"pair_weight":weight}, elapsed_seconds=time.perf_counter()-started,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), artifacts={p.name:sha(p) for p in folder.iterdir()}))
    return dict(native=native, gradients=gradients, diagnostics=diagnostics)


def run(args, plan):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8": raise RuntimeError("Conflicting cuBLAS workspace")
    os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", WANDB_MODE="disabled", SWANLAB_MODE="disabled",
                      HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    from decord import VideoReader, cpu
    from causal_guidance.backbone.ctrl_world_adapter import load_native_agent, frozen_state_digest
    if not torch.cuda.is_available(): raise RuntimeError("--run requires a CUDA GPU; --plan needs no model")
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.allow_tf32=True; torch.backends.cuda.matmul.allow_tf32=False; torch.set_float32_matmul_precision("highest")
    random.seed(0); np.random.seed(0); torch.manual_seed(0); torch.cuda.manual_seed_all(0)
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(status="running", plan=plan, controls={}, completed_units=[], torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), numerical_mode="strict_deterministic")
    atomic_json(args.output/"run.json",record)
    agent=None; before=None; all_frames=[]; units=[]
    try:
        argv=sys.argv; sys.argv=[str(Path(__file__).resolve())]
        try:
            agent,_=load_native_agent(dict(upstream_path=str(args.upstream),
                svd_model_path=str(args.assets/"stabilityai--stable-video-diffusion-img2vid"),
                clip_model_path=str(args.assets/"openai--clip-vit-base-patch32"),
                checkpoint_path=str(args.assets/"yjguo--Ctrl-World/checkpoint-10000.pt"),steps=50))
        finally: sys.argv=argv
        if agent.dtype != torch.bfloat16: raise RuntimeError("Expected native bfloat16 computation")
        before=frozen_state_digest(agent.model); record["frozen_state_sha256"]=before
        for case in plan["cases"]:
            states=np.asarray(json.loads(Path(case["annotation"]).read_text())["states"],dtype=np.float64)
            poses=make_pose_sequences(states,case["start"],plan["chunks"])
            views=[]
            for path in case["videos"]:
                reader=VideoReader(path,ctx=cpu(0),num_threads=1)
                if len(reader)<=case["timeline"]["final_processed_frame_index"]: raise ValueError("Source video is too short")
                frame=reader.get_batch([case["start"]]).asnumpy()
                if frame.shape!=(1,192,320,3) or frame.dtype!=np.uint8: raise ValueError("Unexpected source image")
                views.append(frame[0].transpose(2,0,1).astype(np.float32)/255)
            initial=np.stack(views); masks={v:load_mask(Path(case["masks"][v])) for v in (0,1)}
            for seed in plan["seeds"]:
                name=f"{case['case_id']}_seed{seed}"; unit=args.output/name; unit.mkdir()
                condition,first_noise,encoding_seed,noise_seed=encode_initial(agent,initial,case["case_id"],seed)
                noises=[first_noise]+[torch.randn((1,5,4,72,40),device=agent.device,dtype=agent.dtype,
                    generator=torch.Generator(device=agent.device).manual_seed(2026113000+k)) for k in range(1,plan["chunks"])]
                np.savez_compressed(unit/"observed_inputs.npz",initial=initial,condition_latents=condition,
                    mask0=masks[0],mask1=masks[1],**{f"noise_{k}":n.float().cpu().numpy() for k,n in enumerate(noises)})
                atomic_json(unit/"input.json",dict(encoding_seed=encoding_seed,noise_seed=noise_seed,
                    later_noise_seeds=[2026113000+k for k in range(1,plan["chunks"])],observations_reencoded=True))
                branches={m:{b:initialize_branch(condition,poses[p][0],case["start"]) for b,p in (("a","replay"),("b","hold"))} for m in METHODS}
                chunks={m:{b:[] for b in ("a","b")} for m in METHODS}
                for k in range(plan["chunks"]):
                    for method in METHODS:
                        blocks={b:prepare_chunk(branches[method][b],poses[p],k) for b,p in (("a","replay"),("b","hold"))}
                        if k==0 and method=="M0":
                            aa=agent.normalize_bound(blocks["a"]["requested_poses"],agent.state_p01,agent.state_p99)
                            bb=agent.normalize_bound(blocks["b"]["requested_poses"],agent.state_p01,agent.state_p99)
                            if np.max(np.abs(aa[6:]-bb[6:]))<=1e-6: raise ValueError("Actions collapse after normalization")
                        result=execute_pair(agent,blocks,noises[k],initial,masks,method,unit/method/f"chunk_{k:02d}")
                        first=not record["completed_units"] and k==0
                        if first and method=="M0":
                            repeat=execute_pair(agent,blocks,noises[k],initial,masks,method,unit/"controls/native_repeat")
                            record["controls"]["native_repeat"]=assert_control(result,repeat)
                        if method=="B_anchor" and (first or (args.study=="long" and k==2)):
                            zero=execute_pair(agent,blocks,noises[k],initial,masks,method,unit/f"controls/active_zero_{k:02d}",zero=True)
                            record["controls"][name+f"_active_zero_{k}"]=assert_control(result,zero,active=True)
                        for b in ("a","b"):
                            chunks[method][b].append(result["native"]["generated_"+b])
                            branches[method][b]=append_endpoint(branches[method][b],pack_endpoint(result["native"]["latents_"+b]),blocks[b]["requested_poses"][-1],k)
                for method in METHODS:
                    a,sa=stitch_chunks(chunks[method]["a"]); b,sb=stitch_chunks(chunks[method]["b"])
                    np.savez_compressed(unit/method/"rollout.npz",generated_a=a,generated_b=b,initial=initial,mask0=masks[0],mask1=masks[1])
                    atomic_json(unit/method/"seams.json",dict(a=sa,b=sb))
                    identity=dict(case_id=case["case_id"],seed=seed,method=method)
                    frames=frame_metrics(a,b,initial,masks)
                    all_frames.extend({**identity,**r} for r in frames)
                    units.extend({**identity,**r} for r in summarize_frames(frames))
                record["completed_units"].append(name); atomic_json(args.output/"run.json",record)
        write_csv(args.output/"frame_metrics.csv",all_frames); write_csv(args.output/"unit_metrics.csv",units)
        means=[]
        for method in METHODS:
            for view,interval in dict.fromkeys((r["view_scope"],r["interval"]) for r in units):
                chosen=[r for r in units if (r["method"],r["view_scope"],r["interval"])==(method,view,interval)]
                means.append(dict(method=method,view_scope=view,interval=interval,**{k:float(np.mean([r[k] for r in chosen])) for k in METRICS}))
        write_csv(args.output/"method_means.csv",means); record["status"]="completed"
    except BaseException as error:
        record.update(status="failed",reason=repr(error)); raise
    finally:
        if agent is not None and before is not None:
            try:
                after=frozen_state_digest(agent.model); record.update(frozen_state_after_sha256=after,frozen_state_unchanged=before==after)
                if before!=after: record.update(status="failed",reason="Frozen model changed")
            except BaseException as error: record.update(status="failed",frozen_check_error=repr(error))
        try:
            record["inputs_unchanged"]=all(Path(p).is_file() and sha(p)==h for p,h in plan["input_sha256"].items())
            if not record["inputs_unchanged"]: record.update(status="failed",reason="Source/dependency input changed")
        except BaseException as error: record.update(status="failed",input_check_error=repr(error))
        atomic_json(args.output/"run.json",record)
    if record["status"]!="completed": raise RuntimeError(record.get("reason","Final integrity check failed"))
    print(json.dumps(dict(status="completed",output=str(args.output))))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",choices=tuple(CASES),required=True)
    for name in ("upstream","assets","masks","output"): parser.add_argument("--"+name,type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True); mode.add_argument("--plan",action="store_true"); mode.add_argument("--run",action="store_true")
    args=parser.parse_args(argv)
    for name in ("upstream","assets","masks","output"): setattr(args,name,getattr(args,name).absolute())
    plan=build_plan(args)
    if args.plan: print(json.dumps(plan,indent=2))
    else: run(args,plan)


if __name__=="__main__": main()
