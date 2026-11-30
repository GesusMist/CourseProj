"""Current-step locality guidance for the pinned Ctrl-World first-chunk sampler.

Upstream loop: Robert-gyj/Ctrl-World (MIT), revision
99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d, pipeline_ctrl_world.py:370-531.
The exact mode evaluates a staged VJP: decoder -> clean latent, then U-Net ->
current latent. This is the chain rule, with no graph through previous steps and
no simultaneous retained decoder/U-Net graphs. Model parameters remain frozen.
"""
from __future__ import annotations

import copy
import math
import time

from causal_guidance.measurements.losses import locality_terms
from causal_guidance.sampling.paired import NEUTRAL_INSTRUCTION, unpack_views
from causal_guidance.sampling.scheduler_adapter import euler_clean_coefficients, predict_clean_latent


def _rms(value):
    return value.float().square().mean().sqrt()


def bounded_correction(sample, gradient, step_size=0.001, trust_ratio=0.001, scale_floor=0.1):
    """RMS-normalized descent, capped in realized model-dtype latent space.

    step_size and trust_ratio are fractions of max(RMS(current sample),floor).
    Backoff accounts for BF16 quantization; zero or invalid gradients never force
    motion. Returns a detached sample and JSON-safe diagnostics.
    """
    import torch
    for name, value in (("step_size",step_size),("trust_ratio",trust_ratio),("scale_floor",scale_floor)):
        if not math.isfinite(value) or value < 0 or (name == "scale_floor" and value == 0):
            raise ValueError(f"Invalid {name}")
    if sample.shape != gradient.shape or sample.device != gradient.device:
        raise ValueError("Gradient and latent shapes/devices differ")
    if not torch.isfinite(sample).all():
        raise FloatingPointError("Nonfinite current latent")
    before = sample.detach()
    record = {"gradient_rms":None,"latent_rms":float(_rms(before)),"requested_delta_rms":0.0,
              "realized_delta_rms":0.0,"trust_bound":0.0,"backoffs":0,"status":"skipped",
              "fraction_latents_changed":0.0,"gradient_nonzero":False}
    if not torch.isfinite(gradient).all():
        record["reason"] = "nonfinite_gradient"
        return before,record
    norm = float(_rms(gradient)); record["gradient_rms"] = norm
    record["gradient_nonzero"] = norm>1e-12
    scale = max(record["latent_rms"],scale_floor); bound = trust_ratio*scale
    record["trust_bound"] = bound
    if norm <= 1e-12 or step_size == 0 or trust_ratio == 0:
        record["reason"] = "zero_gradient_or_strength"
        return before,record
    requested = min(step_size,trust_ratio)*scale
    delta = -gradient.float()*(requested/norm)
    record["requested_delta_rms"] = requested
    for backoffs in range(16):
        updated = (before.float()+delta).to(before.dtype)
        realized = float(_rms(updated.float()-before.float()))
        if torch.isfinite(updated).all() and realized <= bound*(1+1e-6):
            record.update(realized_delta_rms=realized,backoffs=backoffs,
                          fraction_latents_changed=float((updated!=before).float().mean()),
                          status="applied" if realized>0 else "skipped")
            if realized == 0: record["reason"] = "quantized_to_zero"
            return updated.detach(),record
        delta *= 0.5
    record["reason"] = "quantized_trust_region_failed"
    record["backoffs"] = 16
    return before,record


def _selected_video(vae, packed_clean, views):
    """Sequence-safe differentiable decode; unclamped float01 intensities."""
    import torch
    latents = unpack_views(packed_clean)
    decoded = {}
    for view in views:
        sequence = latents[view].to(vae.dtype)/vae.config.scaling_factor
        raw = vae.decode(sequence,num_frames=5).sample
        if not torch.isfinite(raw).all():
            raise FloatingPointError("Nonfinite guidance decode")
        decoded[view] = raw.float()/2.0+0.5
    return decoded


def _loss_terms(video_a, video_b, initial_images, masks, anchor_weight, pair_weight):
    terms = []
    for view,mask in masks.items():
        # Slot 0 is current time; never contributes to the future objective.
        terms.append(locality_terms(video_a[view][1:5],video_b[view][1:5],
            initial_images[view],mask,anchor_weight,pair_weight))
    return {key:sum(t[key] for t in terms)/len(terms) for key in terms[0]}


def _prepare_branch(agent, poses, condition, history, raw_noise, instruction, steps):
    import torch
    pipeline=agent.model.pipeline; args=agent.args
    effective=agent.normalize_bound(poses,agent.state_p01,agent.state_p99)
    action=torch.as_tensor(effective,device=condition.device,dtype=agent.dtype).unsqueeze(0)
    with torch.no_grad():
        text=agent.model.action_encoder(action,instruction,agent.model.tokenizer,agent.model.text_encoder)
    scheduler=copy.deepcopy(pipeline.scheduler)
    if scheduler.__class__.__name__ != "EulerDiscreteScheduler":
        raise ValueError("Guidance supports only the audited EulerDiscreteScheduler")
    if scheduler.config.prediction_type not in ("epsilon","v_prediction"):
        raise ValueError("Unsupported loaded scheduler prediction type")
    scheduler.set_timesteps(steps,device=condition.device)
    cfg=args.guidance_scale>1.0
    embeddings=torch.cat([torch.zeros_like(text),text]) if cfg else text
    image_latents=condition/pipeline.vae.config.scaling_factor
    image_latents=torch.cat([image_latents]*2) if cfg else image_latents
    image_latents=image_latents.to(embeddings.dtype).unsqueeze(1).repeat(1,11,1,1,1)
    history_input=torch.cat([history]*2) if cfg else history
    time_ids=pipeline._get_add_time_ids(args.fps,args.motion_bucket_id,0.02,
                                      embeddings.dtype,1,1,cfg).to(condition.device)
    sample=raw_noise.clone().to(device=condition.device)*scheduler.init_noise_sigma
    scale=torch.linspace(1.0,args.guidance_scale,5).unsqueeze(0).to(sample.device,sample.dtype)
    scale=scale.reshape(1,5,1,1,1)
    return {"scheduler":scheduler,"sample":sample,"embeddings":embeddings,
            "image_latents":image_latents,"history":history_input,"time_ids":time_ids,
            "cfg":cfg,"guidance_scale":scale,"denoiser_evaluations":0,
            "solver_trace":[],"effective_poses":effective}


def _model_output(agent, state, sample, timestep):
    import torch
    unet=agent.model.pipeline.unet
    latent_input=torch.cat([sample]*2) if state["cfg"] else sample
    latent_input=state["scheduler"].scale_model_input(latent_input,timestep)
    latent_input=torch.cat([state["history"],latent_input],dim=1)
    latent_input=torch.cat([latent_input,state["image_latents"]],dim=2).to(unet.dtype)
    output=unet(latent_input,timestep,encoder_hidden_states=state["embeddings"].to(unet.dtype),
                added_time_ids=state["time_ids"],return_dict=False,frame_level_cond=True)[0][:,6:]
    state["denoiser_evaluations"]+=1
    if state["cfg"]:
        unconditional,conditional=output.chunk(2)
        output=unconditional+state["guidance_scale"]*(conditional-unconditional)
    return output


def staged_latent_gradient(sample, clean, clean_gradient, model_forward, sigma,
                           prediction_type="v_prediction", gradient_mode="exact_current_step"):
    """Chain-rule VJP for a decoder-derived clean-latent gradient.

    The direct and model branches use the model sample dtype before addition,
    matching autograd accumulation at the original latent leaf. FP32 is used for
    loss reductions and trust-region arithmetic. The explicitly named fallback
    omits only the denoiser Jacobian; it is never reported as an exact gradient.
    """
    import torch
    del clean  # API records which clean estimate produced the supplied VJP.
    a,b=euler_clean_coefficients(sigma,prediction_type)
    direct=(a*clean_gradient).to(sample.dtype)
    if gradient_mode == "stop_gradient_denoiser":
        return direct.float()
    if gradient_mode != "exact_current_step":
        raise ValueError("Unknown gradient mode")
    with torch.enable_grad():
        current=sample.detach().clone().requires_grad_(True)
        output=model_forward(current)
        model_grad,=torch.autograd.grad(output.float(),current,grad_outputs=b*clean_gradient,
                                       retain_graph=False,create_graph=False)
    return (direct+model_grad).float()


def sample_guided_pair(agent, poses_a, poses_b, condition, history, raw_noise,
                       initial_images, masks, *, method="M0", guidance_steps=(30,40,45),
                       step_size=0.001, trust_ratio=0.001, scale_floor=0.1,
                       anchor_weight=1.0, pair_weight=1.0, raw_noise_b=None,
                       gradient_mode="exact_current_step", instruction=NEUTRAL_INSTRUCTION,
                       condition_b=None, history_b=None):
    """Sample one replay/hold pair with fixed inputs and three native output views.

    condition [1,4,72,40], history [1,6,4,72,40], raw_noise [1,5,4,72,40].
    initial_images [3,3,192,320] float01; masks {external_view_index: HxW tensor}.
    All inputs must be on the model device. Every selected mask is fixed across
    branches and methods. Returns unpacked latents plus serializable diagnostics.
    GPU allocation, provenance, masks' scientific review and final decoding are
    runner responsibilities. This core never changes annotations or model weights.
    Optional condition_b/history_b provide separate continuation inputs for the
    second branch; omitted values preserve the original shared-input behavior.
    """
    import torch
    from causal_guidance.measurements.masks import validate_mask
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Guidance cannot run under torch.inference_mode")
    if method not in ("M0","B_anchor","M2"):
        raise ValueError("Only locality pilot methods M0/B_anchor/M2 are implemented")
    if gradient_mode not in ("exact_current_step","stop_gradient_denoiser"):
        raise ValueError("Unsupported gradient mode")
    if instruction != NEUTRAL_INSTRUCTION:
        raise ValueError("Pilot fixes the neutral instruction across branches/methods")
    if tuple(condition.shape)!=(1,4,72,40) or tuple(history.shape)!=(1,6,4,72,40):
        raise ValueError("Unexpected native cached-conditioning shape")
    if condition_b is None: condition_b=condition
    if history_b is None: history_b=history
    if tuple(condition_b.shape)!=(1,4,72,40) or tuple(history_b.shape)!=(1,6,4,72,40):
        raise ValueError("Unexpected second-branch conditioning shape")
    if condition_b.dtype!=condition.dtype or history_b.dtype!=history.dtype:
        raise ValueError("Second-branch conditioning dtype differs")
    if tuple(raw_noise.shape)!=(1,5,4,72,40):
        raise ValueError("Unexpected raw noise shape")
    if tuple(initial_images.shape)!=(3,3,192,320) or not torch.isfinite(initial_images).all():
        raise ValueError("Initial RGB must be finite [3,3,192,320]")
    if initial_images.min()<0 or initial_images.max()>1:
        raise ValueError("Initial RGB must be in float01 range")
    if not masks or any(type(v) is not int or v not in (0,1) for v in masks):
        raise ValueError("Guidance requires selected static external view masks")
    for view,mask in masks.items():
        validate_mask(mask,(192,320))
        if mask.device!=condition.device:
            raise ValueError("Masks and condition must share the device")
    for value in (condition,history,condition_b,history_b,raw_noise,initial_images):
        if value.device!=condition.device or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError("Inputs must be finite floating tensors on the same device")
    if any(value.requires_grad for value in (condition,history,condition_b,history_b,initial_images)):
        raise ValueError("Observed conditioning and references must remain fixed")
    modules=[agent.model]
    modules.extend(v for v in agent.model.pipeline.components.values() if isinstance(v,torch.nn.Module))
    for module in modules:
        if module.training or any(p.requires_grad or p.grad is not None for p in module.parameters()):
            raise ValueError("All model components must be frozen in eval mode")
    if not all(math.isfinite(v) and v>=0 for v in (anchor_weight,pair_weight,step_size,trust_ratio)):
        raise ValueError("Weights/step sizes must be finite and nonnegative")
    if not math.isfinite(scale_floor) or scale_floor<=0:
        raise ValueError("scale_floor must be finite and positive")
    selected=tuple(guidance_steps)
    if len(set(selected))!=len(selected) or any(type(k) is not int or not 0<=k<50 for k in selected):
        raise ValueError("Guidance indices must be distinct integers in [0,49]")
    if int(agent.args.num_inference_steps)!=50:
        raise ValueError("Pilot preserves native 50 steps")
    if raw_noise_b is None: raw_noise_b=raw_noise
    if raw_noise_b.shape!=raw_noise.shape or raw_noise_b.dtype!=raw_noise.dtype or raw_noise_b.device!=raw_noise.device or not torch.isfinite(raw_noise_b).all():
        raise ValueError("Second raw noise must match first shape/dtype/device and be finite")
    if method=="M0": anchor_weight=pair_weight=0.0
    elif method=="B_anchor": pair_weight=0.0
    states=[_prepare_branch(agent,p,c,h,n,instruction,50)
            for p,c,h,n in ((poses_a,condition,history,raw_noise),
                            (poses_b,condition_b,history_b,raw_noise_b))]
    if not torch.equal(states[0]["scheduler"].timesteps,states[1]["scheduler"].timesteps):
        raise RuntimeError("Branch schedules diverged")
    active=step_size>0 and trust_ratio>0 and (anchor_weight>0 or pair_weight>0)
    records=[]; decoder_count=0; gradient_evidence={}
    if condition.is_cuda: torch.cuda.synchronize(condition.device)
    started=time.perf_counter()
    for index,timestep in enumerate(states[0]["scheduler"].timesteps):
        guided_step=index in selected and active
        if guided_step:
            sigma=float(states[0]["scheduler"].sigmas[index])
            prediction_type=states[0]["scheduler"].config.prediction_type
            old=[s["sample"].detach() for s in states]
            clean=[]; videos=[]
            with torch.no_grad():
                for state,sample in zip(states,old):
                    predicted=_model_output(agent,state,sample,timestep)
                    clean.append(predict_clean_latent(sample,predicted,sigma,prediction_type))
                    videos.append(_selected_video(agent.model.pipeline.vae,clean[-1],masks))
                    decoder_count+=len(masks)
                terms=_loss_terms(videos[0],videos[1],initial_images,masks,anchor_weight,pair_weight)
            record={"step":index,"sigma":sigma,"gradient_mode":gradient_mode,
                    "loss_before":{k:float(v) for k,v in terms.items()},"branches":[]}
            corrections=[]
            for branch,state in enumerate(states):
                with torch.enable_grad():
                    clean_leaf=clean[branch].detach().clone().requires_grad_(True)
                    own_video=_selected_video(agent.model.pipeline.vae,clean_leaf,masks)
                    decoder_count+=len(masks)
                    pair_videos=list(videos); pair_videos[branch]=own_video
                    objective=_loss_terms(pair_videos[0],pair_videos[1],initial_images,masks,anchor_weight,pair_weight)["total"]
                    gclean,=torch.autograd.grad(objective,clean_leaf,retain_graph=False,create_graph=False)
                del own_video,pair_videos,objective,clean_leaf
                # The decoder graph has been freed before creating the U-Net graph.
                try:
                    gradient=staged_latent_gradient(old[branch],clean[branch],gclean,
                        lambda z:_model_output(agent,state,z,timestep),sigma,prediction_type,gradient_mode)
                except torch.OutOfMemoryError as error:
                    raise torch.OutOfMemoryError(
                        f"Guidance OOM at step {index}, branch {branch}, U-Net VJP, mode={gradient_mode}") from error
                if branch not in gradient_evidence:
                    gradient_evidence[branch]={"step":index,"latent_gradient":gradient.detach().cpu(),
                        "clean_gradient":gclean.detach().cpu()}
                updated,diagnostic=bounded_correction(old[branch],gradient,step_size,trust_ratio,scale_floor)
                diagnostic["clean_gradient_rms"]=float(_rms(gclean)) if torch.isfinite(gclean).all() else None
                corrections.append(updated); record["branches"].append(diagnostic)
                del gradient,gclean
            # Apply both partial-gradient updates only after both used old states.
            for state,updated in zip(states,corrections): state["sample"]=updated
            records.append(record)
            del clean,videos,terms,corrections,old
        post_videos=[]
        for state in states:
            with torch.no_grad():
                predicted=_model_output(agent,state,state["sample"],timestep)
                if guided_step:
                    clean_after=predict_clean_latent(state["sample"],predicted,sigma,prediction_type)
                    post_videos.append(_selected_video(agent.model.pipeline.vae,clean_after,masks))
                    decoder_count+=len(masks)
                before=state["scheduler"].step_index
                state["sample"]=state["scheduler"].step(predicted,timestep,state["sample"],s_churn=0.0).prev_sample.detach()
                after=state["scheduler"].step_index
                state["solver_trace"].append({"before":before,"after":after})
                if before!=index or after!=index+1:
                    raise RuntimeError("Scheduler did not advance exactly once at the native timestep")
                if not torch.isfinite(state["sample"]).all():
                    raise FloatingPointError("Nonfinite denoised latent")
        if guided_step:
            after_terms=_loss_terms(post_videos[0],post_videos[1],initial_images,masks,anchor_weight,pair_weight)
            records[-1]["loss_after"]={k:float(v) for k,v in after_terms.items()}
            del after_terms,post_videos,clean_after
    if condition.is_cuda: torch.cuda.synchronize(condition.device)
    diagnostics={"method":method,"gradient_mode":gradient_mode,"staged_vjp":True,
        "guidance_steps":list(selected),"step_size":step_size,"trust_ratio":trust_ratio,
        "scale_floor":scale_floor,"anchor_weight":anchor_weight,"pair_weight":pair_weight,
        "correction_semantics":"per-branch RMS-normalized gradient; model-dtype realized update trust-capped",
        "guidance_records":records,"guidance_decoder_evaluations":decoder_count,
        "denoiser_evaluations":[s["denoiser_evaluations"] for s in states],
        "solver_advances":[len(s["solver_trace"]) for s in states],
        "scheduler_step_trace":[s["solver_trace"] for s in states],
        "sigmas":states[0]["scheduler"].sigmas.detach().float().cpu().tolist(),
        "denoising_seconds":time.perf_counter()-started,
        "future_slots":[1,2,3,4],"guidance_intensity_range":"unclamped VAE output mapped by x/2+0.5",
        "guidance_decode_policy":"sequence_safe_5_frames_per_view",
        "effective_poses_a":states[0]["effective_poses"].tolist(),
        "effective_poses_b":states[1]["effective_poses"].tolist()}
    return {"latents_a":unpack_views(states[0]["sample"]),
            "latents_b":unpack_views(states[1]["sample"]),"diagnostics":diagnostics,
            "gradient_evidence":gradient_evidence}
