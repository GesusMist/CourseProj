# codex.md — CSCE 689 action-conditioned video world-model project

**Project title:** Training-Free Causal Guidance for Action-Conditioned Video Diffusion Models  
**Author / team:** Shi Gu, Texas A&M University; individual project.  
**Course context:** CSCE 689, Generative AI for Computer Vision, Fall 2026.  
**Execution platform:** Texas A&M HPRC FASTER.  
**Current priority:** Phase 2 / Milestone 2 (midterm): reproducible preliminary investigations and an approximately four-page report.  
**Instruction-file preparation date:** October 31, 2026, America/Chicago.  
**Source/code audit revision:** October 31, 2026; see companion `codex_audit.md`.  
**Execution status:** This document specifies work to perform. Public sources and selected pinned source-code paths have been checked; the shell examples have been syntax-checked and the YAML examples parsed locally. No FASTER session, model/checkpoint execution, CUDA integration test, Slurm submission, or project experiment was performed during this document audit. A source-verified design is not a runtime-tested implementation.

---

## 0. Read this first: mission, authority, and execution behavior

You are the implementation and research assistant for this project. Implement, test, run, analyze, and document the project rather than stopping at another proposal. Prioritize a credible Milestone 2 package before expanding to the final study. Produce useful artifacts incrementally, including when a dependency is blocked.

The governing research source is the supplied two-page `projectproposal.pdf` [P]. The governing Milestone 2 structure is the user's requirement reproduced in Section 2 [M2]. The mathematical objectives, engineering choices, resource caps, and experimental counts below are **recommended implementation decisions**, not additional course rules or results established by the proposal. Keep those distinctions in all reports.

### 0.1 Source and scope precedence

1. Respect applicable system/tool instructions, the user's explicit current instructions, existing repository instructions, and the actual course rules.
2. Preserve the proposal's title, author, frozen Ctrl-World backbone, small DROID subset, paired-action setting, and evaluation categories.
3. Use this document to make the proposal executable. Record justified deviations in `docs/decisions.md`; do not silently change the research question.
4. Inspect the repository and available files before asking for information. Do not infer a repository from unrelated project history. Do not reuse or alter unrelated environments or experiments.
5. The deadline, HPRC billing account, repository path, and final-report formatting rules were **not supplied**. Discover them only from trustworthy local/project sources. Record unresolved values; do not invent dates, allocations, credentials, or professor requirements.
6. The supplied proposal names **Shi Gu** as the sole author. Do not substitute an account/profile name or invent teammates.
7. Verify the actual Fall 2026 course's AI-assistance policy before preparing submission prose, when that policy is available. Do not import rules from a different CSCE 689 section or semester. Record assistance accurately; never conceal required attribution.

### 0.2 Start and resume protocol

Read this file in full. On every resumed session, read `STATUS.md`, `docs/decisions.md`, `docs/blockers.md`, the active configuration, and the latest experiment ledger. Inspect `git status` without discarding changes. Determine which gates have actual evidence and continue at the earliest unmet dependency.

Default to `active_phase: 2`. Implement interfaces that support Phase 3, but do not spend the held-out evaluation set or launch a full final campaign before the Milestone 2 snapshot and final protocol are ready. Phase 3 is activated explicitly in the run configuration or by the user.

Use small, auditable edits. Preserve the official unguided path as a reference. Do not rewrite the upstream model or create a broad framework unrelated to the hypothesis. Do not commit, push, submit coursework, or contact third parties unless the user authorizes that action separately. Keep credentials out of Git, logs, screenshots, and reports.

Keep a concise progress log with: completed artifacts, exact tests run, measured results, submitted/running job IDs, unresolved blockers, and the next executable step. A Slurm job marked `PENDING` or `RUNNING` is not a finished experiment. Never promise an agent will keep working after its session ends; distinguish scheduler-managed jobs actually submitted from work not yet started.

### 0.3 Loading this instruction file

This file is deliberately named `codex.md` as requested. Do not assume that this filename is automatically loaded. The user can explicitly instruct Codex to read it. Where appropriate, add a short pointer to an existing repository `AGENTS.md` without overwriting its rules:

> For this course project, read `codex.md` in full and follow its phase priorities and evidence gates. Resume from `STATUS.md`.

Keep that pointer short; do not duplicate this entire long document into automatically loaded instructions. Codex's official documentation describes `AGENTS.md` discovery and instruction-size limits [O1]. Do not change global Codex configuration, permissions, or approval settings to make this project work.

### 0.4 Research-integrity rules

- No invented numerical results, successful runs, citations, hardware measurements, human ratings, calibration values, or completed milestones.
- Do not call synthetic unit-test output a model experiment. Store fixtures separately and label them `synthetic_test_only`.
- Do not optimize on the final evaluation cases or use their future frames to construct guidance targets or masks.
- Do not hide tracking failures, OOMs, failed generations, nonresponding actions, or negative results.
- Do not claim that shared noise proves physical causality, that sampling updates improve the model's weights, or that this study establishes better robot control.
- Do not train or fine-tune the generator, action encoder, VAE, reward model, tracker, or another learned compatibility model. Frozen pretrained auxiliary tools are permissible only when disclosed and necessary. A local geometric calibration fit is not generator training, but must be disclosed as calibration.
- Do not demand that the proposed paired method win. A well-supported negative result is an acceptable scientific outcome.

---

## 1. Research contract

### 1.1 Question and central comparison

Determine whether explicit inference-time feedback can improve predictions from a frozen action-conditioned video diffusion model, without additional model training.

From the same initial observation/history and matched random inputs, generate two short futures under different actions. Encourage appropriate action response and preserve confidently unaffected content. Apply feedback to the **current diffusion latent at selected denoising steps**, then continue ordinary sampling [P, pp. 1–2].

The central hypothesis is:

> At a fixed backbone and comparable inference budget, adding paired-action consistency feedback improves the tradeoff between action adherence and unaffected-region stability beyond independent single-branch guidance.

The decisive comparison is the full paired method versus a well-tuned independent-guidance baseline, **not merely the full method versus native inference**.

### 1.2 Why the controls matter

A repeated-initial-frame video can have perfect background stability while ignoring every action. Two branches can agree on the same incorrect background. Conversely, robot motion, occlusion, shadows, and camera movement can legitimately change pixels.

For a fixed background mask and L1 distance, the triangle inequality gives:

`d_B(Va, Vb) <= d_B(Va, I0) + d_B(Vb, I0)`.

Thus, if independently anchoring both videos already works, pairing may add little. This is a hypothesis to test. Do not present cross-branch agreement as automatically providing novel physical information.

### 1.3 Initial scope

- One released Ctrl-World checkpoint, all model weights frozen.
- A small DROID subset. Start with official example data; expand selectively.
- Approximately five development scenes and 15 evaluation cases, as proposed [P, p. 1]. Count unique physical scenes separately.
- One native prediction chunk initially; short noncontact translations, fixed gripper opening and orientation.
- Preserve native multi-view conditioning and outputs. Start guidance/evaluation on a verified static external camera. Never apply a fixed-image background constraint indiscriminately to the moving wrist view.
- Keep language conditioning fixed across action branches and methods. Use a neutral, consistently chosen instruction if task-specific language contradicts the intervention; document any change from the official baseline.
- No policy-in-the-loop execution, real-robot actuation, contact-rich manipulation, deformable-object study, new model training, or extra backbone before the core study is complete.

Use “improving generated predictions through sampling-time guidance,” not an unqualified claim that the world model has learned better physics. Preserve the submitted title but define “causal” as intervention-inspired, model-internal consistency under explicit assumptions.

---

## 2. Three project phases and the Milestone 2 boundary

### Phase 1 — Proposal and scope preservation

The user supplied the proposal. Archive it unchanged as `docs/proposal/projectproposal.pdf` when the file is available in this repository. Record its checksum. Do not regenerate the original proposal or claim its acceptance status.

Create a brief proposal-to-implementation mapping. Record unresolved assumptions, verify bibliography entries, and repair the visible unresolved `[1?]` citation in **new report sources**, not in the archived original. No prose-only restriction appears in the supplied proposal or Milestone 2 instructions. Equations may be used as an implementation/reporting choice, subject to any subsequently supplied course rules. The proposal's DROID bibliography also misnames its sixth author: the RSS record lists Siddharth Karamcheti, not S. Singh. Correct the new report's bibliography from the official record [D3], while preserving the archived proposal unchanged.

### Phase 2 — Milestone 2 / midterm: the current priority

The user's suggested report structure is:

| Required section | Approximate allocation | What it must contain |
|---|---:|---|
| Introduction and Project Overview | 0.5 page | Title, scope, author/team, and a clearly defined problem. |
| Literature Review | 0.5 page | Relevant literature, key findings, and how it informs this project. |
| Proposed Method | 1 page | A detailed account of the approach. |
| Preliminary Investigations | 2 pages | Actual preliminary findings/results, experiments that test the idea, and implications for future work. |

This is an **approximately four-page** report, not another two-page proposal. Preserve the approximately two-page investigations emphasis. The user did not specify a deadline, an official template, or whether references count. Reuse an available accepted course template; otherwise use the proposal's CVPR-style layout as a working default, not a claimed course requirement. Aim for about four pages including compact references when practical, and record the page-count assumption for human review.

#### 2.1 Planned Milestone 2 engineering checklist — not additional instructor requirements

Use these IDs in `STATUS.md` and `reports/milestone2/checklist.md`. They are this project's recommended readiness targets, not ten requirements quoted from the instructor. The only supplied course structure is the four-section guidance above. Adjust scope honestly if time/resources require it, and never check a box without an artifact or log path.

- [ ] **M2-01 — Scope and source audit.** Proposal archived or its absence recorded; original research commitments preserved; primary-source literature matrix and citation verification status created.
- [ ] **M2-02 — FASTER environment.** Isolated environment and storage layout; actual GPU/driver/library versions; valid Slurm script; quota/account/resource checks; reproducible asset manifest.
- [ ] **M2-03 — Native reproduction.** At least one real official recorded-action rollout runs successfully on FASTER. Save raw generated frames, original reference frames, video, configuration, runtime, peak GPU memory, and Slurm job ID.
- [ ] **M2-04 — Paired generation.** Matched observation/history/noise with distinct actions; same-action reproducibility and unguided equivalence tests pass within documented tolerances.
- [ ] **M2-05 — Measurement validation.** Verified frame/action alignment, conservative masks, basic stability metrics, repeated-frame diagnostic, and a gripper tracking/calibration assessment against checked landmarks. Document when action measurements are unreliable.
- [ ] **M2-06 — Baseline investigation.** A small multi-scene development study shows what native Ctrl-World actually does under replay/hold or opposite actions. Include shared-versus-independent-noise diagnostics. Do not assert a failure mode absent from the evidence.
- [ ] **M2-07 — Working guidance pilot.** At least one real, tested sampling-time guidance implementation, with nonzero finite input gradients, frozen weights, bounded updates, and correct scheduler behavior. Run a small comparison of native inference, independent anchoring, and paired locality guidance. A negative result still satisfies investigation; a crash or mocked output does not.
- [ ] **M2-08 — Independent checks and cost.** Inspect a predefined sample of results, validate at least some final outputs independently of the optimization score, report failures, and measure the actual FASTER overhead.
- [ ] **M2-09 — Evidence package.** Reproducible preliminary tables, visual comparisons, a stability/action tradeoff or other informative plot, failure examples, and experiment ledger. State the true sample sizes and development-only status.
- [ ] **M2-10 — Midterm report and review.** Approximately four pages following the four required sections; every empirical claim traceable to run IDs; methods marked implemented/planned; bibliography resolved or unsupported claims removed; PDF rendered and checked; source and rebuild instructions retained.

**Milestone 2 target, not an invented course rule:** five development scenes × two valid action-pair families × two seeds. Start smaller: three scenes × one pair × two seeds is a useful minimum pilot. Preserve the original final target of 15 evaluation cases; do not spend that set to make the midterm look larger.

**Desirable by Milestone 2, but not required for a credible locality-only interim result:** calibrated differentiable action loss; M1 and M3 runs; a short guidance-strength sweep; exact-versus-approximate gradient comparison if memory requires it.

**Not required by Milestone 2:** the complete 15-case final study, exhaustive ablations, several backbones, long rollouts, learned rewards, policy evaluation, publication-level novelty proof, or uniformly positive results.

#### 2.2 Milestone 2 fallback states

Record one of:

- `full_guidance_pilot`: action measurements are validated and the full pilot is implemented.
- `locality_only_pilot`: anchoring/locality guidance is implemented, action adherence is independently evaluated or explicitly uncertain. This is supported by the proposal's fallback [P, p. 2]. Do not claim demonstrated improvement in action responsiveness without evidence.
- `blocked`: environment/assets/GPU/calibration prevent required experiments. Produce the honest report draft, runnable scripts, diagnostics, and exact blockers, but do not label unfinished evidence gates complete.

Do not delay all useful work because a single component is unavailable. For example, build measurements and paired-baseline diagnostics while resolving gradients. Do not replace real preliminary investigations with a future-work list.

### Phase 3 — Final project

After Milestone 2 is captured and the protocol is frozen, complete the four main variants where feasible, execute the held-out evaluation, run focused ablations, perform independent quality checks, report uncertainty and cost, and assemble the final report/code/presentation assets. The final submission's length, presentation duration, and deadline remain unspecified; discover rather than invent them.

Final target: 15 evaluation cases × two pair families × three seeds × four methods, subject to feasibility gates. If the full action-loss path remains unreliable, finish a clearly labeled locality-focused study with scientifically valid controls and narrower conclusions.

---

## 3. FASTER operating rules and first-session preflight

### 3.1 Verified platform facts, with runtime re-verification

The official FASTER hardware guide lists A100 **40 GB**, A40 **48 GB**, T4 **16 GB**, and A10/A30 **24 GB** GPUs [F1]. Do not assume an H100 or an 80 GB A100. Start with one A100; an A40 can be evaluated as a documented memory-oriented alternative. GPU counts do not pool VRAM automatically.

FASTER uses Slurm; resource-intensive work belongs in an allocation, not on login nodes [F2]. The file-system guide lists constrained home-space/file quotas and describes scratch as **not backed up** [F3]. Use actual `showquota` output rather than treating published quotas as the current user's entitlement.

Old queue examples are not proof of current per-user limits or account permissions. Discover valid partitions, QOS/account access, and currently allocated resources. Never infer “maximum GPUs per job” means “maximum GPUs this user can use concurrently.”

### 3.2 Read-only preflight

Create `docs/environment/preflight.txt` using an allowlist of nonsecret information. Suggested commands:

```bash
hostname
whoami
pwd
printf 'HOME=%s\nSCRATCH=%s\n' "$HOME" "${SCRATCH:-UNSET}"
git status --short  # only if already in a repository
showquota
sinfo -o '%P %a %l %D %G'
squeue -u "$USER" -o '%.18i %.12P %.30j %.8T %.10M %.6D %R'
scontrol show partition gpu
module list
module spider Anaconda3
```

Where available, use `myproject` or the site's current account tool; inspect its help before relying on output. Read Slurm associations/QOS only through permitted commands. If account access is unresolved, do not guess an account number or charge an unrelated project. Record the missing permission and prepare an explicit submission command.

Do not dump the complete process environment: it may expose tokens. Do not run repeated recursive scans of the entire home/scratch tree. Preserve existing `.codex`, `.vscode-server`, symlinks, proxy settings, and other projects.

### 3.3 Resource defaults: conservative local choices, not site limits

Create a local configuration, excluded from Git if it contains account-specific details:

```yaml
active_phase: 2
cluster: faster
account: null                 # discover an authorized allocation; never invent one
partition: gpu               # verify at runtime
nodes: 1
ntasks: 1
cpus_per_task: 8
host_memory: 64G             # a starting request; profile and right-size
requested_gpu_type: a100
requested_gpus: 1
max_concurrent_project_gpus: 1
max_outstanding_project_jobs: 2
phase2_gpu_hours_cap: 8.0    # conservative project default, not a promised runtime
phase3_gpu_hours_cap: null  # set after pilot cost estimation and authorization
pilot_walltime: '01:00:00'
max_retries_per_case: 1
allow_full_dataset_download: false
allow_weight_updates: false
```

A GPU-hour cap means GPU count × allocated elapsed hours, not just kernel time. Before submitting a batch, estimate whether it fits the remaining cap and allocation balance. Include setup/wasted/retry time in usage accounting. Do not interpret `null` as unlimited compute. Continue offline code/report work when the cap or permissions block new runs. Report the measured cost and proposed next budget instead of silently overspending.

Do not cancel, kill, modify, or reprioritize the user's unrelated jobs. Do not launch large arrays simply because the cluster has capacity. Initial concurrency is one GPU across this project's submissions, not one GPU in each of many simultaneous arrays.

### 3.4 Storage and caches

Respect an existing project root. Otherwise propose/use a clearly scoped root such as `$SCRATCH/cs689_causal_guidance`; do not hardcode a username.

Separate `REPO_ROOT` (source checkout) from `PROJECT_STORAGE` (large ongoing working data, not archival storage). Put environments, downloaded models, data, package caches, generated videos, and large intermediates in scratch. Keep only small source/configuration/report assets in Git.

Example environment variables to implement in `scripts/env_paths.sh`:

```bash
: "${SCRATCH:?SCRATCH must be defined on FASTER}"
export PROJECT_STORAGE="${PROJECT_STORAGE:-$SCRATCH/cs689_causal_guidance}"
export HF_HOME="$PROJECT_STORAGE/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$PROJECT_STORAGE/cache/datasets"
export TORCH_HOME="$PROJECT_STORAGE/cache/torch"
export XDG_CACHE_HOME="$PROJECT_STORAGE/cache/xdg"
export PIP_CACHE_DIR="$PROJECT_STORAGE/cache/pip"
export CONDA_PKGS_DIRS="$PROJECT_STORAGE/cache/conda_pkgs"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
mkdir -p "$PROJECT_STORAGE" "$HF_HOME" "$HF_HUB_CACHE" \
  "$HF_DATASETS_CACHE" "$TORCH_HOME" "$XDG_CACHE_HOME" \
  "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS"
```

Do not change `HF_HOME` blindly if authentication already exists elsewhere. Use the user's existing authorized credential mechanism without printing or copying secret values into artifacts. Ask for license acceptance only when a gated asset actually requires user action; never bypass access controls.

Use Slurm's job-local temporary directory for transient work when available, copying needed outputs back before exit. Do not fabricate a job-local directory policy. Keep checkpoint/run metadata needed across jobs in project scratch, not only `/tmp`; scratch itself is not a durable backup.

Count files as well as bytes. Prefer per-clip arrays/archives and selected visualization frames over dumping every intermediate to thousands of PNGs. Do not download the full DROID dataset. Since scratch is not a backup, prepare a small source/report/manifests archive and document the need to copy final assets to user-approved durable storage; do not upload private data without permission.

### 3.5 Environment construction

Inspect the pinned upstream requirements before choosing versions. The official setup uses Python 3.11 [C1]; use that as the initial compatibility target unless the pinned checkout requires otherwise. Discover a supported module rather than copying an old module name from documentation. Create a project-specific environment by prefix in scratch; HPRC explicitly advises against home-directory Conda environments [F4].

Do not upgrade the user's other PyTorch installations. Do not install openpi/JAX policy dependencies for replay/keyboard experiments unless a real import dependency proves necessary. Remove or isolate genuinely unused imports only with a documented patch. Disable unnecessary cloud tracking in the project process.

Pin a working combination of PyTorch, CUDA-compatible wheels, Diffusers, Transformers, Accelerate, video decoding dependencies, and optional attention libraries. Run `pip check`, import checks, CUDA allocation tests, and the native smoke test. Do not “fix” xformers by repeatedly upgrading all packages. Establish a correct eager baseline first, with no `torch.compile` or fragile acceleration changes.

Save module list, Python version, resolved package lock, CUDA/driver/GPU information, upstream commit, local patch, model revision, and asset checksums. Build/install resource-heavy dependencies in an appropriate scheduled job.

HPRC documents that compute nodes have no direct Internet access; approved outbound web access uses the documented WebProxy mechanism [F5]. Inspect current instructions and existing settings; never hardcode a proxy from another cluster, disable TLS verification, or modify global networking. Stage assets before expensive GPU jobs where practical; then run inference with local paths and offline/local-files-only settings to avoid implicit downloads.

### 3.6 Slurm job template to implement and validate

The directives below are initial project choices. Validate account, partition, GPU type, walltime, and memory before use. Do not paste placeholder account IDs into a runnable job.

```bash
#!/bin/bash
#SBATCH --job-name=cs689-causal-pilot
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Run this through Slurm}"
: "${REPO_ROOT:?Export the actual repository root before submission}"
cd "$REPO_ROOT"
source scripts/env_paths.sh
source scripts/activate_env.sh  # implement with verified modules and environment

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg
# Do not override CUDA_VISIBLE_DEVICES; Slurm controls device assignment.
nvidia-smi
srun python -m causal_guidance.cli run \
  --config configs/milestone2/native_smoke.yaml \
  --resume
```

Before `sbatch`, create `logs/slurm` in the submission directory. Slurm opens log files before the script executes. Its `#SBATCH` lines do not perform ordinary shell-variable expansion. Use `sbatch --account="$HPRC_ACCOUNT" ...` with a discovered authorized account, or a validated default account. Run `sbatch --test-only` if supported; this checks scheduling requests, not application correctness.

Inside a one-GPU allocation use the visible CUDA device through PyTorch, typically `cuda:0`; do not assume physical GPU index zero. Record assigned visibility without changing it.

Implement idempotent job submission and a ledger of job IDs. Enforce the project-wide concurrency cap, for example with a single throttled array or dependency chaining (`afterany` when independent work should continue after a failure); multiple separate arrays each throttled to one do not enforce a global one-GPU cap. Inspect the actual predecessor status and artifacts rather than treating a satisfied dependency as proof of successful output. For finished jobs collect exit status and accounting through available `sacct`/`seff` commands. Validate the actual expected outputs before marking success. A zero exit from a wrapper that skipped work is not sufficient.

---

## 4. Repository deliverables and provenance

Adapt these paths to a preexisting repository rather than creating a competing parallel tree. The package name below is a suggested local name, not an upstream module.

```text
codex.md
AGENTS.md                         # short pointer only; preserve existing rules
README.md
STATUS.md                         # phase, gates, results, jobs, next step
configs/
  methods/{native,anchor_only,independent,paired_locality,full}.yaml
  milestone2/{native_smoke,baseline_probe,pilot,report}.yaml
  final/{main,ablations}.yaml
  local.example.yaml
src/causal_guidance/
  cli.py
  config.py
  data/{cases,actions,preprocess,calibration}.py
  backbone/{ctrl_world_adapter,assets}.py
  sampling/{native,paired,guidance,scheduler_adapter}.py
  measurements/{tracking,masks,losses,metrics}.py
  evaluation/{aggregate,manual_review,figures}.py
  utils/{rng,provenance,io,resources}.py
scripts/
  env_paths.sh
  activate_env.sh
  preflight.sh
  fetch_assets.py
  build_manifests.py
  submit_jobs.py
  make_milestone2.py
  make_final.py
slurm/{setup,native_smoke,pilot,final}.sbatch
manifests/{assets,dev_cases,test_cases,calibration,annotation_review}.jsonl
protocols/{milestone2,final}.yaml
annotations/                      # small reviewed masks/landmark metadata
third_party/Ctrl-World/           # pinned upstream; avoid blind recursive clones
patches/                          # narrow, documented upstream changes if needed
tests/{unit,integration,gpu}/
docs/
  proposal/
  environment/
  literature.md
  decisions.md
  blockers.md
  measurement_validation.md
  action_interface.md
  runbook.md
reports/
  milestone2/{main.tex,references.bib,figures,tables,checklist.md,claims.csv}
  final/
results/                          # configurable external root, normally ignored by Git
  milestone2/
  final/
```

Keep model weights, raw datasets, environments, caches, secrets, and large results out of Git. Preserve licenses and authorship of reused code. Prefer a thin adapter or small forked sampler with clear upstream attribution to broad modifications inside downloaded third-party code.

### 4.1 Every run must have

A deterministic run ID derived from the resolved configuration, method, case/pair, seed, and relevant version identifiers; plus:

- Resolved configuration, Git/upstream revisions, dirty patch checksum, environment lock identifier, asset revisions/checksums, command, Slurm job ID, host/GPU, timestamps.
- Scene/episode/case IDs; raw frame indices and timestamps; history indices; selected camera IDs and ordering; image transforms; action arrays before/after clipping and normalization; text condition.
- Initial-noise hash, condition-latent hash, RNG implementation/settings, sampler and CFG settings, guidance weights/steps/gradient mode, mask/calibration/tracker versions.
- Floating-point or lossless measurement inputs, view-separated decoded videos, and display MP4s. Compute quantitative metrics from the lossless/floating-point source, not a lossy presentation video.
- Per-step guidance diagnostics, per-frame measurements, final per-clip metrics, failure flags, runtime, CPU/GPU peak memory, and number of denoiser/decoder evaluations.
- A terminal status such as `completed`, `invalid_input`, `tracking_failed`, `oom`, `numerical_failure`, `interrupted`, or `blocked`, with a reason.

Write each run into its own directory, use atomic metadata writes, and append to a merged ledger only through a safe aggregation step. Do not let many jobs append unsafely to one JSONL/CSV. Use a lock/reservation file to prevent duplicate active runs. A partially written MP4 is not a completion marker.

Resume at case boundaries first. Checkpointing every diffusion step is unnecessary for the initial short rollout. On termination, preserve completed cases and mark the current case interrupted; never create a false success sentinel.

### 4.2 Implement a small command-line contract

Provide documented equivalents of:

```bash
python -m causal_guidance.cli preflight --config configs/local.yaml
python -m causal_guidance.cli prepare --manifest manifests/dev_cases.jsonl
python -m causal_guidance.cli validate --suite cpu
python -m causal_guidance.cli validate --suite gpu --config configs/milestone2/native_smoke.yaml
python -m causal_guidance.cli plan --config configs/milestone2/pilot.yaml
python -m causal_guidance.cli run --config configs/milestone2/pilot.yaml --resume
python -m causal_guidance.cli evaluate --runs results/milestone2 --split dev
python -m causal_guidance.cli report --milestone 2
```

These are interfaces to implement, not commands claimed to exist already. `plan` must show exact case/method/seed counts, assets required, estimated measured cost, split usage, and budget checks without consuming a GPU. `run` must refuse GPU inference outside an allocation unless an explicit user-approved alternate machine mode is configured.

---

## 5. Assets, upstream audit, and the native reproduction gate

### 5.1 Acquire only necessary assets

Start from the official Ctrl-World repository and its example subset [C1]. This audit inspected commit `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d` (April 8, 2026). Use that as an auditable starting reference; adopting a different commit requires rechecking the relevant behavior. Pin the experiment commit rather than treating `main` as a version. Check Git LFS pointers and actual asset sizes before declaring a clone complete. Do not recursively fetch unrelated policy repositories.

Required asset families, subject to the pinned upstream loader:

| Asset | Source / handling |
|---|---|
| Ctrl-World code | Official `Robert-gyj/Ctrl-World` repository; pin commit and preserve license. |
| Ctrl-World checkpoint | Official `yjguo/Ctrl-World` model repository; `checkpoint-10000.pt` is listed in the inspected repository [C2]. Verify current filename/revision and completeness. |
| Base SVD assets | `stabilityai/stable-video-diffusion-img2vid`; load the exact variant required by upstream, not XT by accident. |
| CLIP/tokenizer assets | The official setup references `openai/clip-vit-base-patch32`; retain what the loader actually needs. |
| Initial data | `dataset_example/droid_subset` and associated statistics/metadata from the official checkout. |
| Additional cases/calibration | Selective DROID downloads only, with documented source/episode identifiers [D1, D2]. |

Do not assume `Ctrl-World/config.json` is a complete Diffusers pipeline definition. Use the actual upstream construction/loading path. Do not treat dataset statistics as model-specific defaults that can be regenerated from a tiny subset without changing input normalization.

Use trusted official checkpoints only, pin revisions, and record local hashes. Follow the installed PyTorch loading guidance; do not disable serialization safeguards for arbitrary files. A locally computed checksum is a reproducibility identifier, not proof of publisher authenticity.

### 5.2 Inspect these code paths before editing

The following code paths were inspected at the audit's pinned commit [C3]. Re-confirm them against the actual checkout and record exact line references in `docs/upstream_audit.md`:

| Path | What to verify |
|---|---|
| `config.py` | Native size/horizon/history, precision, inference steps, CFG, paths, selected episodes, data statistics. |
| `scripts/rollout_replay_traj.py` | Frame indices, reading `states`, normalization, stochastic VAE encoding, history assembly, output decoding, raw-vs-reconstructed reference video. |
| `scripts/rollout_key_board.py` | Construction and alignment of future pose chunks with historical conditioning. |
| `models/utils.py` | Pose-axis conventions, workspace clipping, example-specific keyboard overrides. |
| `models/ctrl_world.py` | Component loading and which parameters default to trainable. |
| `models/pipeline_ctrl_world.py` | `no_grad` decorators, joint view layout, scheduler scaling/step state, conditioning, CFG ordering, and hooks. |
| `models/pipeline_stable_video_diffusion.py` | Latent preparation/scaling and VAE encode/decode conventions. |

Verified source-code defaults at the pinned commit: five generated frames, six history frames, 50 denoising steps, 320×192 per view, action dimension seven, bfloat16 inference, and `decode_chunk_size=7` [C3]. Frame labels here describe configuration, not proof that every emitted frame is a strictly future timestamp; audit actual alignment. The code stacks three camera latents spatially, normalizes poses using stored percentile statistics, samples VAE latents during encoding, and reconstructs the displayed reference through the VAE. Preserve an unmodified reference run before changes.

The pinned dependency file specifies `torch==2.7.1`, `diffusers==0.34.0`, and `transformers==4.48.1` [C6]. These are upstream requirements, not a combination validated on this user's FASTER allocation.

**Concrete decoder issue to resolve:** the replay script splits the packed views, flattens the view/batch and time axes, and decodes flat chunks of seven as seven-frame sequences. With five frames per view, a chunk can span two different cameras. Section 7.5 defines the baseline and test policy needed to prevent this implementation change from being mistaken for a guidance benefit [C3, C5].

A variable named `noise_pred` need not represent epsilon. Read the scheduler configuration. The published SVD configuration specifies `EulerDiscreteScheduler` and `v_prediction` [S1]. Log the **loaded** scheduler and verify it matches your adapter.

### 5.3 Native smoke test: mandatory before guidance

Use a known official replay example and the original default behavior. Save the conditioning frames/history, actual conditioning poses, generated views, original recorded future frames, and VAE-reconstructed references separately. Verify that all frames exist and are finite and that the video is a real decoded output, not a stale artifact.

Measure warm-start generation time and memory after a warm-up where feasible; measure model-loading time separately. Synchronize CUDA around timed work. Save CPU RSS and `torch.cuda.max_memory_allocated` / `max_memory_reserved`; report units consistently. GPU type, precision, frame count, and step count belong next to any runtime number.

Reproduce one case twice under controlled randomness. If native inference is already visibly poor, first rule out checkpoint mismatch, missing keys, wrong view ordering, normalization, image range, and frame alignment. Do not interpret a broken reproduction as evidence supporting the proposed research idea.

**Gate G0:** unmodified upstream inference works, assets/configuration are documented, and at least one visual inspection has been recorded. Retain this as `legacy_upstream` reproduction evidence. Before method comparisons, establish the common sequence-safe decoder described in Section 7.5 and retain the legacy-versus-safe diagnostic separately. Do not start a large guidance implementation before the reproduction gate.

---

## 6. Case construction, action semantics, and measurements

### 6.1 Case manifest

Each case must specify: unique case ID, physical scene/setup ID, episode ID, source dataset/version, observed-history indices/timestamps, future frame indices, native sampling interval, camera identities and view order, image transforms, initial state, instruction, action-pair definitions, calibration source/version, mask IDs, split, and eligibility/review status.

Keep `dev` and `test` manifests disjoint at the scene/setup level wherever possible. Multiple clips from one scene do not become independent scenes. Explicitly label the held-out set as held out from **our tuning**, not necessarily unseen in Ctrl-World pretraining.

Check availability of calibration/metadata before downloading large videos. DROID's official project page announces improved camera calibration for a subset of episodes [D1]; confirm whether selected episodes and processed example IDs can actually be matched to it. Do not assume every example includes usable calibration.

### 6.2 Eligibility and action-pair families

Start with visible grippers, fixed external cameras, sufficient observed history, and short motion in free space. Exclude cases with unknown camera identity, severe preexisting occlusion, necessary contact, or insufficient metadata using predefined criteria. Log exclusions, counts, and reasons.

Family A: **recorded short noncontact trajectory versus hold position**. This gives one factual branch with a recorded future. Family B: **opposite small translations** with fixed orientation and gripper state. Consider different magnitudes only after the primary pilot works.

Prefer camera-observable motion directions. If feasible actions are asymmetric because of workspace limits, label them accurately rather than calling them opposite equal-magnitude commands. A clipping operation can turn distinct requested actions into nearly identical inputs; reject that pair or redefine it before examining outputs.

Treat final magnitude ranges as development-tuned, recorded parameters. Do not automatically pick only native failures for the final set. An explicitly failure-enriched exploratory subset is allowed only if labeled separately from representative evaluation.

### 6.3 Action-interface audit

The official replay path uses recorded Cartesian state/pose sequences as model conditioning [C3]. Distinguish dataset raw commands, measured states, and model conditioning; do not interchange them without tracing preprocessing.

Verify coordinates, units, Euler/quaternion convention where relevant, pose origin, gripper convention, normalization statistics, clipping, history-vs-future indexing, and whether the first predicted slot represents the current instant. Do not count a duplicated conditioning frame as a future prediction. Native `fps` conditioning, video export FPS, and physical dataset sampling interval can differ; establish the mapping from code/timestamps.

Implement explicit action constructors. A hold command repeats the current pose in an absolute-pose interface; it is not an all-zero vector. Remove demo-specific keyboard overrides from the experimental constructor while preserving an unmodified native reference path. Save both requested and effective actions.

**Gate G1:** action traces and frame alignment are checked on real replay data; opposite/hold commands have the intended semantics after normalization and clipping.

### 6.4 Background masks

Start with conservative, manually checked masks on the initial observation/history. Each mask has a source, camera ID, review status, and pixel coverage. Exclude the potential swept region of the entire arm, relevant objects, occlusion/disocclusion regions, reflections, and moving shadows. Use the union of regions affected by either branch.

Masks are fixed across compared methods for a case/pair. Do not derive a test mask from a guided output or hidden future frame. Do not let a model reduce its loss by labeling more pixels as uncertain. Reject empty/negligible masks and report mask area.

A small HTML/image annotation interface is useful; it must display `unreviewed` until a human has actually reviewed it. Do not fabricate human confirmation. Automated masks may be used as exploratory proposals with explicit uncertainty, not relabeled as human-reviewed ground truth.

### 6.5 Geometric action targets

Preferred: project a well-defined gripper landmark using verified camera intrinsics/extrinsics, commanded pose, and tool-to-landmark offset:

`q[t,j] = project(K, T_camera_from_robot, p[t,j] + R[t,j] @ landmark_offset)`.

Validate transform direction, units, axis conventions, distortion, crop/resize mapping, timestamps, and consistency of the visual landmark. A robot tool origin is not necessarily the visible gripper center.

Fallback: a local mapping `delta_q ≈ J @ delta_p`, fitted from separate calibration observations or an allowed observed prefix. Record fit inputs, residuals, spatial validity region, and uncertainty. Never fit on evaluation future frames. A calibration fit is disclosed, and cannot be presented as completely data-free.

For replay, measured future poses as conditioning can support a reconstruction-style action visualization test. For synthetic commands, projected positions are **command-consistency targets under stated assumptions**, not observed counterfactual video ground truth and not proof the physical robot would execute that path exactly.

If projection uncertainty is comparable to the motion to be measured, disable endpoint guidance. Use reliable direction-only evaluation if justified, or the locality-only route. Do not make up a mapping just to activate the full method.

### 6.6 Gripper tracker: gradient provider versus evaluator

Implement a lightweight differentiable option first: a fixed initial gripper appearance template, spatial correlation/similarity within a broad image/history-defined ROI, and soft-argmax coordinates. For example:

`P[t,u] = softmax(similarity[t,u] / temperature)`  
`q_hat[t] = sum_u P[t,u] * pixel_coordinate[u]`.

This is a candidate, not an assumption of robustness. Keep the template detached and taken from an allowed observed frame. A frozen pretrained feature extractor is optional if the simple tracker fails and adds justified value; document its assets, cost, and lack of training.

Do not center a tiny search window on the target so that it returns the expected answer when no gripper is present. Do not allow a changing expected target to alter the measurement procedure differently across methods. Validate with real and generated frames, including artifact cases and predicted-clean intermediate frames at candidate guidance steps.

Create a small landmark validation set, ideally at least 20–30 checked frames spanning several development scenes. Report median/p90 localization error, visibility, ambiguous landmarks, missing-gripper cases, and failure rate. Compare measurement uncertainty against the intended motion magnitude; choose acceptance thresholds on development data and record them before final evaluation. Pixel thresholds must scale with image resolution and landmark definition.

Use fixed, documented confidence/visibility rules. If a guidance-step tracker is unreliable, skip its action term and log the event; do not treat low confidence as zero error or successful action following. Detach any confidence gating from gradient optimization and report the actual fraction of steps/cases receiving action guidance. Persistent skipping means the run is not a demonstrated full-action-guidance success.

For evaluation, obtain independently checked endpoints/trajectories on a prespecified subset. Manual annotations cannot be substituted with the guidance tracker and called independent. A second automated evaluator is also a model and needs validation.

**Gate G2:** metrics pass diagnostic controls; the mask is usable; action targets/tracker are either validated or explicitly disabled. The fallback can proceed without claiming calibrated endpoint correctness.

---

## 7. Paired sampler, losses, and gradient implementation

### 7.1 Reproducible pairing

Cache the observation/history encoding once. The official path can sample VAE encoding latents, so independently encoding the same observation twice is not necessarily identical [C3]. Preserve native encoding semantics for the native reference; use the same realized encoding for all paired variants.

Explicitly construct initial noise for one branch and clone it for the other. Audit whether `prepare_latents` expects unscaled noise and multiplies by the initial sigma; avoid double scaling. Give different case/seed units distinct noise, but match each method on its unit.

Hold observation/history, text, camera order, time IDs, latent scaling, solver settings, and any condition augmentation fixed. For stochastic samplers, match all corresponding later random draws as well. Record CUDA/backend determinism settings. A seeded run need not be bitwise portable across hardware; measure and document tolerance.

The branches share random inputs, not their evolving states. After different action conditioning, allow their current latents to differ. Never average their foregrounds or reset their whole latent tensors to equality after each step.

Provide an independent-noise diagnostic where only the noise coupling changes. Identical-action/same-noise branches should agree within a measured numerical floor.

### 7.2 Define normalized losses

Let `V_a`, `V_b` be floating-point **predicted-clean** decoded videos at the current denoising step, `I0` the fixed initial image, and `B` the shared fixed external-camera background mask. Let `d_B` be masked L1, averaged over selected frames, channels, and valid pixels. Empty masks are errors, not zero loss.

Use:

```text
L_anchor = 0.5 * (d_B(V_a, I0) + d_B(V_b, I0))
L_pair   = d_B(V_a, V_b)
L_action = 0.5 * (robust_path_error(V_a, target_a)
                 + robust_path_error(V_b, target_b))
L_total  = lambda_anchor * L_anchor
         + lambda_pair   * L_pair
         + lambda_action * L_action
```

Broadcast `I0` over future frames. Normalize action coordinates by a fixed length (e.g. image diagonal) and use a documented Huber/robust penalty. Log individual terms and their gradient norms. Branch averaging and loss normalization must stay consistent across methods; do not accidentally give paired runs a larger effective step merely by changing the reduction.

Include the whole useful path when it is reliably measured; endpoint-only guidance is an allowed explicitly named simplification. Background objectives apply only to the selected external view(s). No global temporal freezing loss, no whole-video branch similarity, no generic reward for “more motion,” and no unconditional diversity-maximization term.

Implement exact formula/unit tests with toy images and coordinates before loading the model. Preserve float tensors through the loss. Avoid `.numpy()`, `.item()` in the differentiable path, uint8 conversions, non-differentiable tracking calls, or saturating display clamps that sever useful gradients. Display conversion happens afterward.

### 7.3 Freezing and autograd

Call `.eval()` and set **all parameters** of the U-Net, VAE, action/text/image encoders, and any auxiliary model to `requires_grad_(False)`. Verify counts and hashes. `.eval()` alone does not freeze weights.

The inspected upstream pipeline and call site disable gradients. Create a narrow `torch.enable_grad()` region for current-step guidance; do not leave a surrounding `torch.inference_mode()` active. Obtain a fresh normal tensor with `z = z.detach().clone().requires_grad_(True)` as appropriate. Freezing parameters still allows derivatives with respect to the input latent [A1].

Use `torch.autograd.grad(loss, current_latents)` rather than accumulating parameter gradients. No optimizer with model parameters. No unrolled graph through earlier diffusion steps. Keep weights and observations fixed; detach current latents after each completed update/solver step.

### 7.4 Scheduler-correct clean-latent estimate

Implement a pure `predict_clean_latent(z, model_output, step_metadata)` helper validated against the **installed, loaded** scheduler. Do not call `scheduler.step` merely to obtain a clean estimate if that advances mutable state.

For the Euler sigma-space `v_prediction` convention with **zero stochastic churn** (`s_churn=0`), Diffusers v0.34.0 implements the following conversion [S2]:

`z0_hat = z / (1 + sigma**2) - sigma / sqrt(1 + sigma**2) * v_pred`.

For epsilon prediction under the same zero-churn convention, it is `z0_hat = z - sigma * epsilon_pred`. The inspected Ctrl-World call does not supply a nonzero churn argument. Confirm the loaded scheduler, precision conversions, and which tensor the scheduler calls `sample`; it is not necessarily the scaled U-Net input. For nonzero churn or another scheduler, derive and test the appropriate conversion rather than reusing these equations blindly. Unit-test against a disposable scheduler instance at each step without mutating the live sampler. Include model-input preconditioning, CFG, and latent scale factors in the audit.

### 7.5 Joint-view decode correctness and an upstream boundary-crossing diagnostic

Preserve the joint U-Net input and trace actual batch, branch, view, and time axes. At the audited commit, `scripts/rollout_replay_traj.py` first splits three spatially packed views and then flattens the view/batch and frame axes before decoding. With five frames per view and chunks of seven, the first chunk contains all five frames of view 0 and the first two of view 1. It passes `num_frames=7`, so the temporal VAE treats that mixed-camera chunk as one sequence [C3, C5]. The reference-video reconstruction follows the same pattern. This is a source-confirmed sequence-boundary issue; its numerical/visual impact has **not** been measured in this audit.

Implement two explicit policies:

- `legacy_upstream`: preserve the exact upstream reconstruction for reproduction/debugging only.
- `sequence_safe`: decode each branch/view/clip as its own temporal sequence. Five-frame clips may be decoded in full when memory permits; shorter chunks must never cross sequence boundaries. A batch of independent sequences is valid only when `num_frames` and reshaping preserve that independence.

Use **the same `sequence_safe` final decoding policy for M0, B_anchor, M1, M2, and M3**. M0 is native unguided denoising with this common decoder, not a claim of byte-for-byte reproduction of the legacy video path. Keep a small separate comparison that decodes identical unguided latents both ways, and attribute any difference to decoding rather than guidance.

Zero-guidance and paired/native equivalence tests must compare latent outputs and/or pixel outputs under identical decoder policies. Do not require pixel equality between legacy and corrected decoding. Report the patch explicitly in the midterm methods/limitations.

Test with labeled synthetic view/frame indices that no decoder sequence mixes cameras or branches; then run a real-latent diagnostic when the backbone is available. The synthetic test alone establishes indexing, not model quality. Decode only the external view(s) needed for guidance when sequence-safe processing allows it. Record any preview-versus-final chunk-size differences because temporal context may change outputs. Keep decoder gradients enabled inside the guidance block while its parameters stay frozen.

### 7.6 Update sequence

Implement the following semantics, adapting to the pinned code rather than treating pseudocode as drop-in:

```text
prepare cached conditioning; freeze all model parameters
initialize z_a and z_b from identical realized noise
initialize one batched scheduler or two synchronized scheduler instances

for each native denoising step k:
    if k is selected for guidance:
        take detached, gradient-enabled copies of current z_a and z_b
        run denoiser(s), honoring native conditioning and CFG order
        compute scheduler-correct clean estimates without advancing scheduler
        decode needed views as floating-point tensors
        compute validated losses and gradients at the same pre-update states
        apply finite, bounded corrections to each current latent
        detach corrected latents
        recompute the model output at corrected latents at the SAME step
    else:
        run the native denoiser at the current latents without retaining a graph
    advance scheduler exactly once per branch at this step
    release temporary tensors; record diagnostics

decode final videos with the common sequence_safe decoder used by every comparison
```

The recomputation matters: the solver should not use an old model prediction paired with a newly changed state without explicitly identifying that as an approximation. Evaluate the correction at the current noise level, not a mismatched post-step sigma.

Use one scheduler with a batch of two branches, or separate scheduler instances. Never call a mutable single-branch scheduler twice per timestep as if it were stateless. Verify CFG batch ordering: both action branches and unconditional/conditional copies must be associated correctly. Preserve history prefix and conditioning channels; do not optimize observed history by accident.

### 7.7 Initial guidance schedule and safeguards

Start with one correction at three development-selected middle/late denoising indices. This is a starting design, not an established optimum. Inspect whether predicted-clean grippers are trackable at those steps. Record actual sigma values, not just index percentages.

Bound correction magnitude using a per-branch RMS trust region. An example implementation scales `delta = -eta_k * grad` down when `rms(delta)` exceeds `rho_k * max(rms(z), scale_floor)`. Select a small `rho_k` on development scenes, log both requested and realized step sizes, and test a zero-strength setting. Avoid dividing by near-zero gradient norms or enforcing nonzero movement when gradients vanish.

Use floating-point precision appropriate for stable gradients. Keep sensitive loss/normalization calculations in FP32 even if model forwards use supported mixed precision. Check finite gradients, latent norms, and decoded ranges. If a step is invalid, record a failed/skipped update with a reason; do not conceal it or silently switch algorithms.

On a smooth, nondegenerate FP32 test fixture, a sufficiently small exact negative-gradient step should locally reduce the fixed-step objective. Do not impose unconditional monotonicity on nonsmooth L1 objectives, clipped updates, or mixed-precision model runs. Check directional derivatives and finite values, and log actual behavior. Final metrics need not improve monotonically because later denoising can change the result. Report both local loss behavior and final outcomes.

### 7.8 Memory strategy for a 40 GB A100

No available source establishes that this exact gradient-guidance implementation fits in 40 GB. Profile one branch, then two branches, before large runs. Try in this order:

1. One native chunk, native resolution, one correction at a time, only needed views decoded.
2. Compute gradients for the two branches sequentially at the **same old latent states**. Cache the other branch's detached prediction and recompute as needed. For a differentiable pair loss, each partial derivative can be computed with the other argument held fixed; applying both corrections only after both gradients are computed preserves that joint first-order update.
3. Use verified activation checkpointing and compatible attention kernels. Confirm checkpointing actually activates in the relevant mode and does not change evaluation behavior.
4. Try a verified available A40 48 GB allocation, recording hardware differences; compare method costs on matched hardware where possible.
5. If necessary, implement a separately named stop-gradient-denoiser approximation, with full disclosure and tests. It must not be called the exact latent gradient. Prefer simple locality guidance over expanding into a new inference-time optimization research project.

Do not automatically lower the backbone's native resolution/horizon, turn on incompatible inference offloading, or request multiple GPUs with the assumption that memory pools itself. A two-GPU implementation requires explicit graph/device design and justification; it is not the first solution.

**Gate G3:** native/paired/zero-strength equivalence under matched decoding, sequence-safe layout tests, current-step gradient correctness, frozen weights, and scheduler correctness pass. Preserve the legacy-versus-safe decode diagnostic separately. Only then run the pilot matrix.

---

## 8. Mandatory tests and diagnostic controls

Implement tests with explicit tolerances and checked artifacts. Separate CPU toy tests, model integration tests, and GPU experiments. Record skipped tests as skipped, not passed.

| Test | Required behavior |
|---|---|
| Manifest and split validation | No duplicated run keys; no unauthorized dev/test scene overlap; masks/calibration match camera and resolution. |
| Action semantics | Hold repeats current pose; future/history alignment valid; distinct commands survive clipping and normalization. |
| Loss units | Known masked pixel differences and known coordinate offsets give correct normalized values. |
| Repeated initial frame | Excellent background score, but poor action adherence for nonzero motions. |
| Identical action + noise | Branch outputs agree within measured numerical tolerance. |
| Native vs paired M0 | Batching/refactoring does not materially change matched latent outputs or pixels decoded with the same policy. |
| All guidance weights zero | Modified path matches unguided denoising under identical randomness and decoding; no hidden action/anchoring update. |
| Branch swap | Swapping actions/noise/targets swaps corresponding outputs under symmetric settings. |
| Pair term disabled | Full method reduces to independent guidance under identical settings and update normalization. |
| Frozen parameters | No parameter changes; no accumulated parameter gradients; buffers are not unexpectedly updated. |
| Gradient smoke | Finite nonzero latent gradient on a nondegenerate example; no graph break in tracking/decoding. |
| Directional derivative | Autograd agrees with central finite differences on a small FP32 fixture or suitable reduced check. |
| Scheduler purity | Clean estimate does not advance live step index; exactly one solver advance per timestep. |
| Multiview layout | Labeled toy indices establish that each temporal decoder sequence contains only one branch/view/clip; real outputs retain intended view order. |
| Decoder-only diagnostic | Decode identical unguided latents with legacy and sequence-safe policies; report any differences separately from guidance. |
| Frame alignment | Conditioning/current frames excluded from future metrics; original video timestamps preserved. |
| Tracker failure | Missing/duplicated/occluded gripper raises failure/uncertainty, not a convenient endpoint. |
| Mask validity | Empty masks fail; background coverage logged; no output-dependent mask shrinkage. |
| Resume/idempotency | Completed exact-config runs skipped, incomplete ones handled safely, changed configs get new IDs. |
| Artifact integrity | Missing/empty/truncated videos and stale metrics cannot satisfy a completion gate. |

Use analytic toy fixtures to test tracker/metric behavior, but keep them out of model-result tables. An informative adversarial diagnostic is a static image with an artificial patch moved to the commanded endpoint: a tracker may score it well, while visual review must identify that this is not a valid robot video.

---

## 9. Experiments: midterm first, final confirmation second

### 9.1 Fix the variant definitions

Use these stable names in configuration, logs, tables, and figures:

| ID | Name | Anchor | Action | Pair consistency | Interpretation |
|---|---|---:|---:|---:|---|
| M0 | Native unguided denoising | No | No | No | Native latent sampling with matched randomness and the common audited sequence-safe decoder; legacy upstream reproduction is separate. |
| B_anchor | Independent anchor-only diagnostic | Yes | No | No | Simple preservation baseline; especially important for a locality-only midterm. |
| M1 | Independent single-branch guidance | Yes | Yes | No | Both videos generated, each corrected without cross-branch feedback. |
| M2 | Paired locality guidance | Yes | No | Yes | Stability-oriented paired method. |
| M3 | Full paired guidance | Yes | Yes | Yes | Tests whether pairing adds value beyond M1. |
| D_freeze | Repeated initial frame | Not applicable | Not applicable | Not applicable | Metric diagnostic, not a competitive generative method. |

The proposal commits to four main methods: M0, M1, M2, M3. `B_anchor` is an added diagnostic, not a replacement for the independent full baseline. Be careful not to confuse **method M2** with **course Milestone 2** in prose; use the full method name in report captions.

Keep shared action/background weights and update semantics comparable in controlled ablations. For best-method comparisons, give M1 a reasonable development tuning opportunity rather than forcing weights tuned solely for M3. Report both controlled add-one-term effects and any separately tuned comparison when available.

### 9.2 Midterm experiment sequence

Run in this order. Produce useful tables after each stage instead of waiting for a complete matrix.

**P0 — Native reproduction and resource profile.** One official replay, repeated once for reproducibility; then a few development cases. Establish visual correctness, native latency/memory, and whether input processing needs repair.

**P1 — Metric validity and action/noise diagnostics.** Compare hold/replay and/or opposite motions under shared noise. On a small matching subset, use independent noise. Evaluate the repeated-initial-frame diagnostic. Measure action-target/tracker reliability and inspect background masks. This answers whether the proposed signals are informative before optimization.

**P2 — Locality pilot.** Run M0, B_anchor, and paired locality on at least three development scenes, one valid action-pair family, and two seeds when resources permit: `3 × 1 × 2 × 3 = 18 paired runs`, or 36 branch videos. This is a recommended minimum design, not an official rubric count.

**P3 — Midterm target expansion.** Five development scenes, two pair families, two seeds, the same three methods: `5 × 2 × 2 × 3 = 60 paired runs`, or 120 branch videos. Only expand after the preceding tests and measured budget permit. Reuse exact matching completed runs rather than regenerating them.

**P4 — Action guidance when validated.** Add M1 and M3 to a matching subset, preferably the same target cohort. For the full five-method development matrix this becomes 100 paired runs / 200 branch videos before extra diagnostics. Do not make the midterm depend on P4 if calibrated differentiable action feedback is not yet reliable.

**P5 — Focused sensitivity and independent review.** Use two or three strengths around a defensible initial setting on a small development subset. Include at least one failure/tradeoff example; examine a predefined set of final frames independently of the optimization score. Measure costs per method.

Counts above exclude independent-noise probes, tuning repetitions, failed attempts, and warm-up. Record all of those in the budget ledger. Never inflate the apparent number of independent scenes by counting branches, frames, or repeated runs.

### 9.3 Questions the preliminary investigations must answer

1. Does native Ctrl-World respond correctly to the selected actions, and is there measurable headroom in this restricted setting?
2. How much apparent action-dependent change is due to sampling randomness rather than conditioning?
3. Do the stability metrics reject the wrong claim that a frozen video is a good prediction?
4. Does independent anchoring already solve most observed background drift?
5. Does paired locality improve final outputs, simply improve its own loss, or suppress desired motion?
6. Are gripper/calibration errors small enough to support action-guidance claims?
7. What does the method actually cost on the allocated FASTER GPU?
8. Which observed limitation determines the next step before the final study?

A good midterm can conclude that pairing appears redundant, that action guidance is not yet reliable, or that motion/stability trade off. Report evidence and next decisions instead of writing a positive story by default.

### 9.4 Freeze final protocol before test generation

Create `protocols/final.yaml` recording case/scene manifest hashes, action families/magnitudes, seeds, eligibility criteria, masks, calibration, tracker thresholds, methods, gradient mode, guidance schedule/weights, quality checks, primary comparisons, aggregation, failure handling, and resource budget.

Document who/what reviewed the protocol and when it was frozen. Keep development cases out of final metrics. Do not inspect final outputs to choose weights, select guidance timesteps, tune tracker thresholds, or remove bad scenes. Objective input-validation failures can be handled through a prespecified rule; log any replacement before comparing results.

If an actual implementation bug invalidates test results, preserve the invalidated runs, document the bug, and rerun all affected methods consistently under a new experiment version. Do not call the same exposed cohort pristine holdout after repeated result-driven redesign.

### 9.5 Final confirmation and ablations

Planned main study: `15 cases × 2 pairs × 3 seeds = 90 case-pair-seed units`.

With the four proposed main methods: `90 × 4 = 360 paired runs = 720 branch videos`. Unique physical scene count may be lower and must be reported. Anchor-only and extra diagnostics are additional runs. A locality-only fallback should use valid corresponding controls and explicitly adjust counts/claims.

Prioritize ablations that answer the hypothesis:

- M3 versus M1: incremental contribution of paired feedback.
- M3 versus M2: contribution of action feedback.
- Paired locality versus B_anchor: incremental contribution of pairing without action loss.
- Shared versus independent randomness on a fixed subset.
- A small guidance-strength/step-placement study on development data, with only frozen settings used on test.
- Compute-matched independent guidance where practical, in addition to equal-step comparisons.
- Partner sensitivity on a small subset: hold one branch's action/noise fixed and change its paired action, then measure unwanted changes to the held branch.

Do not add a second model, an elaborate physics benchmark, or long-horizon rollouts until these are complete and interpretable. Any extension is labeled exploratory and separately budgeted.

---

## 10. Evaluation definitions, independent review, and statistics

### 10.1 Distinguish reference types

**Factual replay:** compare to original recorded future frames aligned to the replayed conditioning. Preserve original data, transformed raw references, and VAE reconstructions as distinct arrays. The inspected official visualization reconstructs “true” frames through the VAE [C3]; do not accidentally use that as the sole raw-data reference.

**Modified-action futures:** there is no recorded ground-truth video for that action from that state. Do not compare to the factual future and call the resulting PSNR/LPIPS counterfactual accuracy. Calibrated projected poses evaluate command consistency under assumptions, not complete physical correctness.

**Diagnostic controls:** repeated frames and synthetic tracker tests are labeled controls and never pooled with model samples.

### 10.2 Primary metrics

For image height `H`, width `W`, and `s = sqrt(H² + W²)`, define action metrics with explicit units:

- Endpoint error: `||q_hat_T - q_target_T|| / s`, also report pixels for readability.
- Average trajectory error: mean of `||q_hat_t - q_target_t|| / s` over prespecified visible timepoints.
- Direction alignment/correctness: use displacement from the observed initial landmark; require both a nontrivial target motion and a detectable generated displacement. Set the detectable-motion threshold from development validation. A nearly static output must not be counted correct from numerical noise.
- Hold drift: `||q_hat_T - q_hat_0|| / s` for hold-position targets; do not use direction cosine for zero target motion.
- Optional motion-magnitude ratio: generated displacement divided by target displacement, only for nonzero, sufficiently large target motion. Report suppression/overshoot rather than maximizing this value.

For a static binary background mask `B`, RGB videos in a stated intensity range, and selected future frames:

```text
background_drift(V, I0) = sum_{t,c,u} B[u] * abs(V[t,c,u] - I0[c,u])
                          / (T * C * sum_u B[u])

pair_background_difference(Va, Vb) = sum_{t,c,u} B[u] * abs(Va[t,c,u] - Vb[t,c,u])
                                     / (T * C * sum_u B[u])
```

Report background drift for each branch and their average, not only agreement between branches. Report coverage and confidence of the mask. Do not claim that a lower pair difference implies fidelity to the scene.

For factual replay, implement PSNR, SSIM, and LPIPS with explicit channel order, numeric range, resize/crop policy, reference source, and library versions. LPIPS preprocessing must match the chosen implementation. Compute metrics on future frames only. Keep full-image and fixed action-region/crop diagnostics distinct. Do not black out an arbitrary mask and describe the result as an equivalent standard LPIPS/SSIM computation.

For quality/reliability, report missing/duplicated/deformed grippers, flicker, impossible arm structure, tracking failures, numerical failures, and invalid generation rate. Preserve representative failures in the supplementary gallery.

### 10.3 Do not let the optimization score grade itself

Create an independently checked subset spanning scenes, methods, seeds, and confidence levels. Select it before examining method rankings; randomize/mask method identities in the review interface when practical. Display the initial condition and actual command so reviewers can judge adherence.

At minimum, validate final landmarks and a small set of artifact flags independently. Distinguish real human annotations, another frozen model's ratings, and the guidance tracker's outputs. Do not invent human scores. If no human review is available, state this limitation and avoid presenting the automatic evaluator as definitive.

A tracker can be exploited by a pasted-looking or duplicated gripper. Check the whole arm and surrounding scene, not only the endpoint. A visually appealing mosaic is not a substitute for measurement validation.

### 10.4 Failure accounting

Report the number of attempted, completed, validly tracked, and manually checked runs for every method. Never silently drop failures from the denominator. For continuous endpoint error, provide error on valid measurements alongside tracking/generation success rates. A common-valid subset can be a supplementary paired comparison, not the only result if it excludes method-specific failures.

Use explicit `null` plus a reason for unavailable metrics; do not fill missing measurements with zero. Handle exact-zero MSE in PSNR deliberately and document it rather than generating invalid JSON infinities. Do not assign arbitrary failure penalties without a prespecified rationale.

### 10.5 Scene-level analysis

Aggregate frames into clips, branches into appropriately reported pair outcomes, repeated seeds/pairs into scene summaries, and then compare methods at the scene level. Keep the hierarchy in saved data.

Primary contrast: scene-level `M3 - M1` for action error and background drift, interpreted together with quality/failure rate and cost. For the locality-only route, use paired locality versus B_anchor. Report means/medians, per-scene differences, and paired scene-bootstrap uncertainty intervals when sample size allows. With a tiny midterm cohort, emphasize descriptive results and individual cases rather than strong significance claims.

Bootstrap physical scenes as clusters, not frames or seeds as if they were independent scenes. Use a fixed analysis seed. Report the number of unique scenes. Avoid cherry-picking whichever metric improves or merging everything into an unexplained combined score.

The main conclusion should describe the action-versus-stability tradeoff. A stronger claim requires improvement beyond independent guidance without material quality or responsiveness degradation, and preferably at comparable cost. Avoid FID/FVD as headline metrics for this small, targeted study; they are not needed to answer the proposed question.

### 10.6 Runtime, memory, and compute matching

Measure generation-only latency with synchronized CUDA timing and end-to-end processing separately. Record warm-up policy, sample counts, GPU model, precision, guidance steps, decoder settings, and number of model evaluations. Include the cost of BOTH paired branches, intermediate decoding, gradient computation, and recomputation. Do not report only one branch while charging a baseline for both.

Record peak allocated/reserved GPU memory and process CPU memory. Slurm CPU memory statistics are not GPU VRAM measurements. Avoid using asynchronous wall-clock calls without synchronization as GPU timing.

Let `t_m` be measured seconds per paired run for method `m`. The main final compute estimate is `90 * sum_m(t_m)`, before setup, warm-ups, extra ablations, failed attempts, and evaluation. Derive a conservative budget from measured values, not a claimed generic A100 speed. GPUs have additional service-unit costs; verify current rates and account balance using HPRC documentation/tools [F6].

---

## 11. Literature verification and scientific positioning

Produce `docs/literature.md` and a clean `.bib` file. Each row must include title, authors, year/venue or preprint status, primary URL, source-access date, evidence location, relation to our method, and verification status. Do not turn a verified publication record into a claim that every experiment was reproduced.

**Audit status, October 31, 2026:** primary-source records support the existence of all ten named works in the proposal. Relevant method passages were checked where noted below. Several CVF landing pages rejected direct retrieval; indexed official proceedings metadata and accessible author/arXiv versions were used instead. This does not certify that every publisher PDF was read. Retain the verification level for each claim.

| Work | Supported role / verified distinction | Source and evidence boundary |
|---|---|---|
| IRASim | Fine-grained action-conditioned robot video generation; ICCV 2025. | Official authors' project and proceedings metadata [R7]; check exact action representation before transferring implementation details. |
| Ctrl-World | Action-conditioned multi-view robot prediction; ICLR 2026, following a 2025 preprint. | Primary paper/project [C4] and pinned code [C3]; do not infer model generalization on the selected cases. |
| CoCo / Overcoming Statistical Bias in Action-Controllable World Models | Identifies action-related statistical shortcuts and proposes counterfactual consistency during training. | arXiv:2608.04653v1, primary abstract and method text checked [R1]; motivation, not evidence of failure severity in our checkpoint. |
| TITAN-Guide | Inference-time video guidance using forward-gradient descent. | Primary method text and ICCV 2025 record [R4]; not the same algorithm as our initial reverse-mode current-step gradient, and not proof of its memory footprint. |
| WorldForge | Training-free intra-step camera-control refinement for video-based 3D/4D generation. | Primary method text and CVPR 2026 record [R5]; 2025 preprint and 2026 conference dates are different publication stages. |
| WMReward | Uses a pretrained VJEPA-2-derived reward to steer/search video sampling without additional training of that reward model. | Primary paper, especially Sections 2.3 and 5 [R6]. Do not claim no-new-reward-training alone distinguishes our project. |
| Twin Rollouts | Noise-coupled counterfactual branches and locality-oriented evaluation. | arXiv:2608.08982, v1 PDF inspected [R2]. Contains a minimal deterministic illustration; full-scale video/post-training experiments are deferred. Neither 'no experiments whatsoever' nor 'completed full-scale benchmark' is accurate. |
| OneWorld | Learns a physical-mechanism interpreter and uses shared-world evidence for flow training and sampling guidance. | arXiv:2609.30946v1, Sections 3.3–3.5 [R3]. Its inference formulation uses independent Gaussian branch noise; do not describe it as a same-noise algorithm. |
| DROID | Robot dataset; source of episodes and calibration conventions. | Official dataset docs [D1, D2] and RSS 2024 record [D3]. The proposal's sixth-author entry is wrong: use Siddharth Karamcheti, not S. Singh. |
| LPIPS | Learned perceptual distance for factual replay. | CVPR 2018 primary record [R8]. Separately verify the installed implementation and preprocessing. |

Fix the unresolved `[1?]` in the new report's IRASim/Ctrl-World sentence using the two verified bibliography keys. Export the DROID entry from RSS rather than reconstructing its long author list from memory. Preserve the original submitted PDF as an archival artifact.

A search snippet or third-party summary can locate a work, but is insufficient for a subtle novelty claim. Metadata may be confirmed by an indexed official proceedings entry even when direct loading fails; mark that boundary. Never invent an arXiv ID, page range, acceptance, or author. Keep unsupported new comparisons out of the report or explicitly qualify them.

**Positioning:** training-free guidance, avoiding newly trained reward models, and shared-noise branching are not independently new. The study tests the incremental value of explicit action-response/locality feedback for a frozen robot video model against independent guidance. It must not claim priority over related work merely because the implementation is simpler. No comparative advantage is established until our experiments are run.

---

## 12. Milestone 2 report: exact content and artifact specification

### 12.1 Required report structure

Use the user's four headings verbatim or with only formatting changes. Approximate page lengths include the relevant figures/tables, and should remain balanced after rendering.

**1. Introduction and Project Overview — approximately 0.5 page**

State the submitted title, Shi Gu as sole author, and scope. Define the problem: visually plausible predictions may fail to respond appropriately to changed actions or unnecessarily alter unrelated content. Present the precise frozen-model inference-time question and the independent-guidance comparison. Distinguish observed issues in our pilot from motivations reported in other work.

**2. Literature Review — approximately 0.5 page**

Summarize verified work in three compact groups: action-conditioned robot video models, inference-time guidance, and cross-action consistency/branching. Explain how each informs a design decision. Use a few high-relevance references rather than a long catalog. State that the incremental value of pairing is what we test. Resolve the proposal's broken citation in new sources. Do not assert novelty relative to unread work.

**3. Proposed Method — approximately 1 page**

Define observations/history, actions, matched noise, the fixed background region, and the three feedback terms. Describe current-step latent guidance, frozen weights, scheduler-consistent clean prediction, update schedule, and resource-aware implementation. Explain calibration/tracking assumptions and the locality-only fallback. Include a compact pipeline schematic or algorithm only if it improves clarity. Label which components are implemented and which remain planned; a planned action term is not a completed experiment.

**4. Preliminary Investigations — approximately 2 pages**

Organize around evidence rather than progress claims:

- **4.1 Setup and reproduction:** actual checkpoint/data/case count, native sample configuration, FASTER GPU/precision, and native reproduction sanity checks.
- **4.2 Action/noise and measurement diagnostics:** shared versus independent noise, action response/hold behavior, repeated-frame failure of a stability-only interpretation, tracker/mask/calibration validation.
- **4.3 Guidance pilot:** matched M0/B_anchor/paired-locality results, plus M1/M3 where implemented; actual final-output measurements; intermediate loss only as supporting evidence.
- **4.4 Limitations and next decisions:** one or more failure/tradeoff examples, inference overhead, what remains uncertain, and the specific final-phase experiment motivated by those observations.

Do not pad this section with two pages of intended experiments. If evidence is genuinely blocked, state that plainly and include only completed diagnostics; keep the blocked readiness status.

### 12.2 Minimum evidence to prepare for the report

Select a compact subset for the main four pages and retain the rest as supporting artifacts:

| Artifact | Content and provenance |
|---|---|
| Table A: setup/measurement validity | Cases/scenes/seeds; native settings; tracker validation or uncertainty; relevant mask coverage; hardware. Can be a short paragraph if space is tight. |
| Table B: preliminary method comparison | Methods, action error or justified direction metric, hold/background drift, pair background difference, failure rates, runtime, and peak VRAM. Show actual `n`; use unavailable markers, not invented numbers. |
| Figure A: paired qualitative comparison | Same initial scene, exact same actions/noise across methods, trajectory overlays where valid, visible static-region mask, and at least one failure/tradeoff. |
| Figure B: explanatory plot | Stability versus action error across strengths, or a validated baseline diagnostic when action targets are unavailable. Use legible labels and units. |
| Supporting loss traces | Selected correction steps and final outcomes, illustrating that optimizing the local loss need not improve the finished video. |

Choose examples by a reproducible rule (e.g. prespecified cases plus median/best/worst according to a stated metric), not only by appearance. Captions include case/seed/method, whether data are development-only, and what conclusions the figure does and does not support.

### 12.3 Automated report provenance and checks

Implement report assembly from saved metrics/figures. Do not rerun generation merely to change report formatting. Maintain `reports/milestone2/claims.csv` with columns:

`claim_id, report_location, claim_text, evidence_type, run_ids_or_source, analysis_version, verification_status`.

Every numerical claim must link to an actual completed run/aggregation artifact. Literature claims link to verified sources. Proposed behavior is marked hypothesis/planned. Include all pilot cases in aggregate tables; presentation figures may be a labeled subset.

Deliver:

```text
reports/milestone2/main.tex
reports/milestone2/references.bib
reports/milestone2/main.pdf                # only when actually compiled
reports/milestone2/figures/
reports/milestone2/tables/
reports/milestone2/claims.csv
reports/milestone2/checklist.md
reports/milestone2/findings.md
reports/milestone2/reproduce_report.sh
reports/milestone2/submission_notes.md
```

Use a valid available template rather than fabricating missing style files. Compile with available LaTeX tools or a reproducible allowed environment. Render every page and inspect page count, fonts, equation clipping, table overflow, image readability, unresolved references, and bibliography errors. The author must review the content before submission. Do not submit to a course portal automatically.

If the PDF cannot be compiled in the active environment, provide complete source and the exact build blocker. Do not claim a PDF exists. Ensure the report source compiles without relying on private absolute paths or files outside the declared bundle.

### 12.4 Milestone 2 handoff

At the end of the Phase 2 execution, report:

- Gate status with evidence paths, including `full_guidance_pilot`, `locality_only_pilot`, or `blocked`.
- What actually ran, on how many unique scenes/cases/seeds, with which GPU and cost.
- What the preliminary evidence supports and does not support.
- Report/artifact locations and remaining human review/calibration/annotation tasks.
- Exact command for the next step, plus currently submitted job IDs if any.

Never describe queued jobs, unvalidated code, or future plots as completed preliminary findings. Freeze a midterm snapshot of source/configuration/results before continuing to final work.

---

## 13. Phase 3 final deliverables and completion criteria

After the midterm snapshot, resolve the most consequential remaining measurement or optimization issue. Do not spend the entire remaining project on cosmetic demos or a second backbone.

Proposed final deliverables for this implementation plan, subject to the actual course's rubric and submission format:

1. A reproducible implementation with native, independent, paired-locality, and full variants where validated; explicitly labeled fallback/approximation where necessary.
2. Frozen development/test protocols, manifests, calibration/mask metadata, pinned assets/environment, and complete experiment ledger.
3. Final held-out comparison with action/stability/quality/failure/cost analysis, scene-level uncertainty, and controls for the value of pairing.
4. A small number of hypothesis-driven ablations and an honest failure/limitations analysis.
5. Report source/PDF, reproducible tables/figures, a presentation/demo asset bundle, and a README with exact run/evaluate/rebuild commands. Determine final page/presentation requirements from the actual course instructions.

**Minimum scientific completion:** native reproduction, reliable paired generation, trustworthy diagnostics, at least one genuine guidance method with appropriate controls, and evidence-backed conclusions. An unsupported action metric prevents strong action-adherence claims even if the sampler runs.

**Strong method result:** the full method improves action adherence and/or stability without material loss in the other or in visual validity, and improvement is corroborated independently.

**Strong evidence for the specific proposal:** full paired guidance improves beyond independent guidance on multiple held-out scenes at a defensible compute budget. This is a criterion, not a promised result.

**Valid negative result:** independent anchoring is sufficient; pairing adds little, partner dependence is harmful, or the guidance trades responsiveness for stability. Preserve and explain such results.

---

## 14. Failure handling and scope-control decisions

| Failure / risk | Required response |
|---|---|
| No valid HPRC account, allocation, or GPU access | Prepare code, CPU tests, download plan, and report skeleton; record the exact permission needed. No login-node GPU work or guessed account. |
| Gated/missing checkpoint | Verify source/revision/access and produce a specific asset request. Do not substitute a different backbone without documenting the change. |
| Environment incompatibility | Isolate and reproduce the error; pin compatible versions; patch only necessary imports/APIs; preserve the working native baseline. |
| Missing calibration | Select a calibrated eligible development scene, use legitimate local calibration, or take locality-only route. No fabricated projection. |
| Tracker unstable | Validate/improve it on development observations; constrain claims; do not optimize a bad score as proof of motion correctness. |
| No human review yet | Generate the annotation/review interface and a small concrete task; retain `unreviewed`. Continue independent work; do not impersonate a human reviewer. |
| A100 OOM | Profile; decode fewer guidance views; sequentialize current-step branch graphs; use supported checkpointing; consider documented A40 run or labeled approximation. |
| Local loss falls but final videos worsen | Inspect update magnitude/schedule and tracker exploitation on development cases; report this outcome. Do not claim improvement from the local trace alone. |
| Pairing loses to independent guidance | Preserve comparison; analyze redundancy and cost. Do not remove the stronger baseline. |
| M0 already follows actions well | Report limited headroom and measure stability/cost. Do not corrupt settings to manufacture a baseline failure. |
| Resource cap or deadline prevents full matrix | Preserve highest-value completed comparisons, reduce explicitly, report actual counts, prioritize the midterm report. Do not invent remaining runs. |
| Test leakage or late bug | Version protocol/results, document exposure/bug, rerun consistently as justified; do not hide exclusions. |
| Slurm timeout/preemption | Resume from completed case records; mark incomplete case interrupted; do not resubmit endlessly. |

Do not automatically add new learned metrics, large datasets, policy models, robot hardware, or reinforcement learning as fixes. The frozen model and small controlled study are deliberate constraints.

---

## 15. Immediate execution order for Codex

1. Read `codex.md`, repository instructions, the proposal, and any existing project status. Inspect current code/files and identify the actual repository and data location.
2. Create/update `STATUS.md` with the three phases, M2-01 through M2-10, evidence paths, and unresolved local configuration. All unverified gates remain incomplete.
3. Perform FASTER preflight, establish scratch paths/caches, inspect authorized accounts and active jobs, create the isolated environment plan, and stage only necessary assets.
4. Pin/audit upstream code and implement the native smoke run. Submit one small valid Slurm job only when credentials/account/resources are confirmed. Record job state honestly.
5. While a real job is queued, implement CPU loss/manifest tests, literature verification, case-selection tools, and report structure. Do not report unexecuted GPU results.
6. Validate native output, action/frame conventions, multiview layout, measurement fidelity, and resource requirements.
7. Implement paired sampling and equivalence tests, then background masks/metrics and the repeated-frame/action-noise diagnostics.
8. Implement independent anchoring first, then paired locality, then validated action guidance. Test current-step gradients and scheduler correctness before scaling runs.
9. Run the smallest useful midterm comparison. Expand to the target development cohort only if correctness and measured budget permit.
10. Aggregate real findings, collect independent review where available, produce figures/tables, compile/check the approximately four-page report, and save the milestone snapshot.
11. Stop the default Phase 2 execution with a concrete handoff. Enter Phase 3 only under the active phase setting/user direction, freeze the final protocol, and then run the held-out study.

When a missing field can be discovered from files/commands, discover it. When an irreversible action, unavailable credential, annotation, or authorization truly requires the user, identify the specific blocker and continue safe independent tasks. Do not repeatedly ask broad questions already answered in the proposal.

---

## 16. Source register and verification notes

Audit date: October 31, 2026. This register separates supplied requirements, externally checked facts, recommended design choices, and execution-dependent uncertainties. Source labels are local references, not BibTeX keys. Recheck changing HPC/software facts on FASTER. A pointer does not imply complete full-text review; access levels below are deliberate.

### Supplied sources

**[P]** Shi Gu, *Training-Free Causal Guidance for Action-Conditioned Video Diffusion Models*, supplied two-page `projectproposal.pdf`. Page 1: scope, literature, backbone, data, development/evaluation split. Page 2: paired sampling, feedback/fallback, comparisons, metrics, individual work, references. Preserve the original. The conversation path `/mnt/data/projectproposal.pdf` is **not** assumed to exist on FASTER.

**[M2]** User-supplied suggested four-page structure: Introduction and Project Overview (~0.5), Literature Review (~0.5), Proposed Method (~1), Preliminary Investigations (~2). No deadline, official template, or reference-page rule supplied. Experimental counts and M2-01 through M2-10 are recommendations from this implementation plan.

### Official HPRC documentation — content checked

**[F1] FASTER hardware:**
`https://hprc.tamu.edu/kb/User-Guides/FASTER/Hardware/`
Supports the listed GPU-memory specifications, not this user's availability or a model-fit guarantee.

**[F2] FASTER batch system:**
`https://hprc.tamu.edu/kb/User-Guides/FASTER/Batch/`
Supports Slurm/gpu-partition/GRES usage; actual account, QOS and concurrency require local discovery.

**[F3] FASTER file systems:**
`https://hprc.tamu.edu/kb/User-Guides/FASTER/Filesystems_and_Files/`
Scratch is working space, not backed up or intended for long-term storage.

**[F4] HPRC Anaconda:**
`https://hprc.tamu.edu/kb/Software/ANACONDA/`

**[F5] HPRC WebProxy:**
`https://hprc.tamu.edu/kb/Software/WebProxy/`
Documents compute-node outbound-access restrictions and the supported proxy mechanism.

**[F6] Account Management System:**
`https://hprc.tamu.edu/kb/User-Guides/AMS/`

**[F7] FASTER computing environment:**
`https://hprc.tamu.edu/kb/User-Guides/FASTER/Computing_Environment/`

### Backbone, implementation, and software — inspected source versions

**[C1] Official Ctrl-World repository:**
`https://github.com/Robert-gyj/Ctrl-World`
Inspected revision: `99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d`, commit dated April 8, 2026. Pin it or document/re-audit a different revision.

**[C2] Official released model files:**
`https://huggingface.co/yjguo/Ctrl-World/tree/main`
Listing inspected; checkpoint existence is verified, but weights were not downloaded or executed here.

**[C3] Ctrl-World code at the inspected revision:**
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/scripts/rollout_replay_traj.py`
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/models/pipeline_ctrl_world.py`
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/models/ctrl_world.py`
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/models/utils.py`
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/config.py`

**[C4] Ctrl-World publication/project:**
Guo, Shi, Chen, Finn, *Ctrl-World: A Controllable Generative World Model for Robot Manipulation*. ICLR 2026; arXiv:2510.10125 initially posted in 2025.
`https://arxiv.org/abs/2510.10125`
`https://ctrl-world.github.io/`
Project/paper metadata checked. Official conference entry: `https://openreview.net/forum?id=748bHL2BAv` (direct access challenged during audit; do not claim that full page was read).

**[C5] Diffusers v0.34.0 temporal VAE decoder:**
`https://github.com/huggingface/diffusers/blob/v0.34.0/src/diffusers/models/autoencoders/autoencoder_kl_temporal_decoder.py`
`decode()` interprets its flat tensor using the supplied `num_frames`. Read together with [C3] for the camera-boundary issue, not as a claim of measured image degradation.

**[C6] Pinned setup and dependencies:**
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/requirements.txt`
`https://github.com/Robert-gyj/Ctrl-World/blob/99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d/readme.md`
Python 3.11 setup; dependency pins torch 2.7.1, diffusers 0.34.0, transformers 4.48.1. Upstream declarations are not evidence of a successful local installation.

**[S1] Base-SVD scheduler configuration:**
`https://huggingface.co/stabilityai/stable-video-diffusion-img2vid/blob/main/scheduler/scheduler_config.json`
Checked: EulerDiscreteScheduler and v_prediction. Log the configuration actually loaded at execution.

**[S2] Diffusers v0.34.0 Euler scheduler implementation:**
`https://github.com/huggingface/diffusers/blob/v0.34.0/src/diffusers/schedulers/scheduling_euler_discrete.py`
Relevant: `step()` clean-sample equations, churn handling, and mutable step index.

**[A1] PyTorch 2.7 autograd mechanics:**
`https://docs.pytorch.org/docs/2.7/notes/autograd.html`
Checked version appropriate to the upstream major/minor pin; recheck against the installed version.

**[O1] Official Codex instruction-file documentation:**
`https://developers.openai.com/codex/agent-configuration/agents-md`
Documents AGENTS.md discovery, configurable fallback filenames, and instruction-size limits. This long `codex.md` should be explicitly read rather than assumed auto-loaded.

### Dataset and literature — verified identity with claim-level boundaries

**[D1] Official DROID project:**
`https://droid-dataset.github.io/`

**[D2] Official DROID schema:**
`https://droid-dataset.github.io/droid/the-droid-dataset`
Dataset statistics vary with release/definition; do not mix original-paper demonstrations with a later model repository's trajectory count.

**[D3] DROID official RSS 2024 proceedings and BibTeX:**
`https://www.roboticsproceedings.org/rss20/p120.html`
*DROID: A Large-Scale In-The-Wild Robot Manipulation Dataset*. First six authors: Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti. The supplied proposal incorrectly substitutes S. Singh for the sixth author. Use the publisher's complete BibTeX export rather than this abbreviated list when practical.

**[R1] CoCo:**
Shi et al., *Overcoming Statistical Bias in Action-Controllable World Models*. arXiv:2608.04653, 2026.
`https://arxiv.org/abs/2608.04653`
`https://arxiv.org/html/2608.04653v1`
Primary abstract and relevant training-method text checked.

**[R2] Twin Rollouts:**
Yu Ma, Hongli Shi, Xinran Xu, *Twin Rollouts: Noise-Coupled Counterfactual Branching in Interactive Video World Models*. arXiv:2608.08982, 2026.
`https://arxiv.org/abs/2608.08982`
`https://arxiv.org/pdf/2608.08982`
v1 PDF retrieved and selected pages visually inspected; Section 3 is a minimal illustration, while larger experiments are deferred. Earlier retrieval failure is no longer the current verification status.

**[R3] OneWorld:**
Ke He, Yichen Ding, Bin Yang, *OneWorld: Learning Consistent Physics Across Actions in World Models*. arXiv:2609.30946, 2026.
`https://arxiv.org/html/2609.30946v1`
Relevant Sections 3.3–3.5 checked: interpreter training, flow training/guidance, independent branch noise. Do not equate cross-action consistency with shared random noise.

**[R4] TITAN-Guide:**
Simon et al., *TITAN-Guide: Taming Inference-Time Alignment for Guided Text-to-Video Diffusion Models*. ICCV 2025, pp. 16662–16671.
`https://arxiv.org/abs/2508.00289`
`https://arxiv.org/html/2508.00289v1`
`https://openaccess.thecvf.com/content/ICCV2025/html/Simon_TITAN-Guide_Taming_Inference-Time_Alignment_for_Guided_Text-to-Video_Diffusion_Models_ICCV_2025_paper.html`
Primary method text checked; venue/pages verified through indexed official CVF metadata. Direct CVF access returned an error. Its forward-gradient method is distinct from the proposed initial implementation.

**[R5] WorldForge:**
Song et al., *Taming Video Models for 3D and 4D Generation via Zero-Shot Camera Control*. CVPR 2026, pp. 40352–40363; preprint arXiv:2509.15130 first posted in 2025.
`https://arxiv.org/abs/2509.15130`
`https://arxiv.org/html/2509.15130v3`
`https://worldforge-agi.github.io/`
`https://openaccess.thecvf.com/content/CVPR2026/html/Song_Taming_Video_Models_for_3D_and_4D_Generation_via_Zero-Shot_CVPR_2026_paper.html`
Primary method text and indexed official proceedings metadata checked; direct CVF access blocked.

**[R6] WMReward:**
Yuan et al., *Inference-time Physics Alignment of Video Generative Models with Latent World Models*. CVPR 2026, pp. 16118–16129; arXiv:2601.10553.
`https://arxiv.org/abs/2601.10553`
`https://arxiv.org/html/2601.10553v2`
`https://openaccess.thecvf.com/content/CVPR2026/html/Yuan_Inference-time_Physics_Alignment_of_Video_Generative_Models_with_Latent_World_CVPR_2026_paper.html`
Primary reward/method/conclusion passages checked; venue/pages from indexed official CVF record, direct CVF access blocked. 'Learned' must not be used to imply an additional reward-training phase that this method does not require.

**[R7] IRASim:**
Zhu et al., *IRASim: A Fine-Grained World Model for Robot Manipulation*. ICCV 2025, pp. 9834–9844.
`https://gen-irasim.github.io/`
`https://openaccess.thecvf.com/content/ICCV2025/html/Zhu_IRASim_A_Fine-Grained_World_Model_for_Robot_Manipulation_ICCV_2025_paper.html`
`https://doi.org/10.1109/ICCV51701.2025.00917`
Official authors' project and indexed proceedings/publisher metadata checked; detailed implementation not reproduced.

**[R8] LPIPS:**
Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, Oliver Wang, *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*. CVPR 2018, pp. 586–595.
`https://openaccess.thecvf.com/content_cvpr_2018/html/Zhang_The_Unreasonable_Effectiveness_CVPR_2018_paper.html`
`https://doi.org/10.1109/CVPR.2018.00068`
Indexed official proceedings/publisher metadata checked. This identifies the reference; exact runtime metric preprocessing must still be tested.

---

## 17. Final self-check before declaring a phase complete

- Does the implementation still answer the submitted research question, with no new training?
- Are the same observations, effective actions, noise, preprocessing, and sequence-safe decoding matched across comparisons?
- Is any legacy-versus-safe decoder difference reported separately from guidance?
- Can static or tracker-hacked videos appear successful under the reported metrics, and are those failure modes checked?
- Is the contribution of pairing tested against independent guidance/anchoring rather than assumed?
- Are references to final holdout, physical causality, human review, and completed experiments accurate?
- Were expensive operations run through valid FASTER allocations within the configured cap?
- Are all reported numbers traceable to real saved results, with failures and actual sample sizes included?
- Does Milestone 2 devote approximately two pages to completed preliminary investigations, not just plans?
- Do the report and plots distinguish implemented work, preliminary observations, hypotheses, and future work?
- Can another person reproduce the tables and figures from the saved assets/configurations without guessing missing steps?

If any answer is no, report the specific remaining issue. Do not turn an unfinished or negative experiment into a success claim.
