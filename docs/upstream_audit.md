# Ctrl-World source audit

Audited October 31, 2026. This is source and real-asset metadata evidence, not a successful checkpoint run. Native execution evidence, when available, belongs to its separate run directory.

## Source provenance and acquisition

Official source: [Robert-gyj/Ctrl-World](https://github.com/Robert-gyj/Ctrl-World/tree/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d). Checked out unchanged at `third_party/Ctrl-World`, detached revision `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`. The MIT license and original copyright (2025 Tsinghua University) are preserved at `third_party/Ctrl-World/LICENSE.txt`.

Acquisition used `GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout --depth 1`, followed by the pinned checkout. The current upstream HEAD matched the requested revision. No submodules or policy repositories were fetched. The checkout includes ordinary Git blobs for example videos and latent files: 339 worktree files, 92,240,260 bytes at acquisition, approximately 164 MiB including Git objects. A scan found no LFS pointer files; `git-lfs` is not installed. This is a complete current source checkout, not a claim that the external model weights were included. File hashes are in `docs/environment/upstream_source_hashes.json`.

## Audited code and consequences

All line references below are in the pinned checkout.

| Source | Observed behavior | Experimental consequence |
|---|---|---|
| `config.py:54–69` | 50 steps, five prediction slots, six history slots, 320×192/view, seven pose coordinates, BF16, CFG maximum 1, decode chunks seven | Preserve native settings for G0; distinguish five slots from strictly future timestamps. |
| `config.py:86–108` | Global `dataset_meta_info/droid/stat.json`; native replay IDs 899/18599/199 with starts 8/14/8 | Do not recompute normalization from the small example subset. |
| `scripts/rollout_replay_traj.py:86–142` | Reads measured `states`, aligns state/video selection, repeats final available frame on exhaustion, samples VAE encoder posterior | Save effective frame IDs; share realized encodings for later paired comparisons. |
| `scripts/rollout_replay_traj.py:74–84,148–152` | `2*(state-p01)/(p99-p01+1e-8)-1`, clipped to [-1,1] | Save raw and normalized poses; reject interventions collapsed by clipping. |
| `scripts/rollout_replay_traj.py:155–181` | Uses no-grad action encoding and the original `CtrlWorldDiffusionPipeline.__call__` | Native adapter must retain this call. Guidance requires a future explicit autograd region. |
| `scripts/rollout_replay_traj.py:182–212` | Split packed view heights; flatten view/time; decode chunks of seven | Native decoding crosses cameras. Keep legacy reproduction, and isolate same-latent sequence-safe diagnostic. |
| `scripts/rollout_replay_traj.py:255–271` | Encodes 68 selected slots for native defaults, initializes every history slot with the first frame | First-chunk adapter retains these draws; it does not claim actual historical observations were used. |
| `scripts/rollout_replay_traj.py:274–318` | Chunks advance four frames; current state is first of each five-slot chunk; final slot overlaps next chunk | Only slots 1–4 are strictly future in a single-chunk metric. |
| `scripts/rollout_replay_traj.py:330` | Display video written at 4 FPS | Export FPS is distinct from source sampling and conditioning FPS. |
| `scripts/rollout_key_board.py:297–312`; `models/utils.py:39–111` | Interpolated absolute pose sequence; task-1799 hardcoded exceptions; xyz workspace clipping | Experimental constructor must be explicit, without demo exceptions. |
| `models/ctrl_world.py:117–142` | Builds base SVD, replaces U-Net, loads CLIP text encoder; U-Net and action encoder remain trainable | Adapter freezes every model parameter and pipeline module after loading; `.eval()` alone is insufficient. |
| `models/pipeline_ctrl_world.py:243–245` | Entire sampling call decorated `torch.no_grad()` | Not an exact gradient implementation. |
| `models/pipeline_ctrl_world.py:375–409` | Text/action embeddings; latent conditioning divides VAE scaling factor; CFG copies ordered unconditional then conditional | Keep batch ordering and scales when adapting later. |
| `models/pipeline_ctrl_world.py:434–450,469–531` | One scheduler initialization, precondition latent input, concatenate history/channel condition, remove history predictions, one scheduler step/timestep | Never advance one live scheduler twice for separate branches. |
| `models/pipeline_ctrl_world.py:533–539` | Callback is after the scheduler step | It is not a current-step pre-solver guidance hook. |
| `models/pipeline_stable_video_diffusion.py:338–370` | Passed `latents` are multiplied by `scheduler.init_noise_sigma` | A caller must pass unscaled initial noise, not scale twice. |
| `dataset_example/extract_latent.py:68–71,93–103,119–149` | View order external1/external2/wrist; bilinear resize to192×320; stride3; 5 FPS; measured states subsampled with matching indices | Camera semantic order has source support, but camera serials, static-camera review, and geometry remain missing. |
| `dataset/dataset_droid_exp33.py:147–194` | Training adds current slot before future slots and uses observed Cartesian state/gripper, not raw commands | Confirms current-slot semantics at source level. No training was run. |

The decoder layout is three sequences × five frames. Legacy flat chunks have lengths [7,7,1] and mix camera memberships [2,2,1]. This establishes an indexing issue only; image impact is measured solely by the actual saved decoder diagnostic after a native run.

## Public model metadata

Metadata fetched from the official Hugging Face API on October 31, 2026; sanitized responses retained under `docs/environment`. The web tool could not open the API URLs, so direct HTTPS retrieval was used. No authentication was needed for metadata; API `gated=false` does not waive model licenses or prove the active account can finish a download.

| Asset | Pinned revision | Verified metadata |
|---|---|---|
| `yjguo/Ctrl-World` | `8cf814693f411962dc866a2ddb5b785afd17a93a` | `checkpoint-10000.pt`: 9,281,040,326 bytes; publisher LFS SHA256 `ed17de48180d4e6f89fd33c53e9fb7a0196189c1a67d44c2c486a279a80ea8a8`; `config.json` is zero bytes. |
| `stabilityai/stable-video-diffusion-img2vid` | `9cf024d5bfa8f56622af86c884f26a52f6676f2e` | Full-precision component weights required by the unmodified default loader. Do not download duplicate monolithic/FP16 weights. |
| `openai/clip-vit-base-patch32` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` | `pytorch_model.bin`: 605,247,071 bytes; tokenizer/config assets required. |

Downloaded scheduler metadata is `EulerDiscreteScheduler`, `v_prediction`, continuous timestep type, Karras sigmas, sigma bounds .002–700. The runtime adapter logs the actually loaded configuration. VAE scaling factor in the pinned config is .18215. Metadata is not a runtime scheduler-equivalence test.

## Dependency and import boundary

`requirements.txt:1–13` pins torch 2.7.1, diffusers .34.0, transformers 4.48.1 and lists mediapy/wandb/swanlab/accelerate/tqdm/numpy/decord/einops/scipy/pandas without versions. The official README installation targets Python 3.11. A project environment must pin the remaining dependencies and retain its resolved lock.

The replay script's openpi imports are commented (`scripts/rollout_replay_traj.py:2–4`); no policy dependency is needed for this path. Replay and model files import `wandb` and `swanlab`, even without logging calls, so the initial isolated environment includes them. No source import patch was made. FFmpeg is needed for mediapy export; the adapter can use the project-local `imageio-ffmpeg` binary if the system executable is unavailable. It does not change global networking or device visibility.

`agent.__init__` uses the official strict checkpoint `load_state_dict(torch.load(...))`. Only the pinned official checkpoint may be supplied. PyTorch 2.7's default weights-only loader is retained; serialization safeguards are not disabled. No model loader was run as part of this source audit.

## Native adapter implementation

`src/causal_guidance/backbone/ctrl_world_adapter.py` and `sampling/native.py` wrap the unchanged official replay agent. They execute one chunk at episode899/start8, twice under one fixed seed; freeze all parameters; retain legacy decoding; capture exact prepared noise and conditioning; save original references separately from VAE references; save lossless arrays, latents, poses, indices, videos, scheduler/settings and synchronized runtime/VRAM. Model loading, encoding, denoising and extra decoder diagnostics are timed separately. First and second repetitions are both reported rather than discarding an unreported warmup.

Scoped wrappers capture the existing `prepare_latents` output and time the existing pipeline call; they return its outputs unchanged and are restored in `finally`. A nonaltering forward hook counts U-Net evaluations. Hashes of all parameters and buffers before/after detect unintended changes. Additional decoding of identical generated latents is explicitly named `decoder_diagnostic`; its results are not guidance gains. `validate_native_artifacts` checks checksums, required artifacts, finite arrays and shapes before resume. An exported video is decoded and its frame count checked on initial completion. The wrapper reports `unreviewed` even after numerical success; visual inspection and the remaining gates require separate evidence.

CPU adapter contract tests use toy tensors and are labeled as such. They do not establish pretrained numerical equivalence, model quality, memory fit or scientific improvement.
