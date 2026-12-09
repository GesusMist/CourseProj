# CS689 project source code

Training-Free Causal Guidance for Action-Conditioned Video Diffusion Models

This archive contains source code, configuration files, dependency definitions,
and tests. Datasets, model weights, checkpoints, results, intermediate files,
reports, logs, and installed environments are excluded.

## Environment

Use Linux, Python 3.11, and an NVIDIA GPU for inference. The tested software stack
uses PyTorch 2.7.1 with CUDA 12.6, torchvision 0.22.1, Diffusers 0.34.0,
Transformers 4.48.1, and NumPy 1.26.4. A CUDA-compatible driver is required.
Inference uses bfloat16. CPU-only tests do not load model weights.

From the extracted archive, choose a working directory outside the submission:

```bash
export CS689_WORK=/absolute/path/to/workspace
mkdir -p "$CS689_WORK"
python3.11 -m venv "$CS689_WORK/env"
source "$CS689_WORK/env/bin/activate"
python -m pip install 'pip==25.1.1'
python -m pip install 'torch==2.7.1' 'torchvision==0.22.1' \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements-runtime.txt -c requirements-lock.txt
python -m pip install --no-deps -e .
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export WANDB_MODE=disabled SWANLAB_MODE=disabled
```

`requirements-runtime.txt` lists direct dependencies; `requirements-lock.txt`
records the tested Linux environment. Use an allocated GPU when running on a
cluster. Model downloads and substantial file verification should use a CPU
allocation rather than a login node.

## Data and model weights

Obtain the official [Ctrl-World source and example data](https://github.com/Robert-gyj/Ctrl-World):

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout \
  https://github.com/Robert-gyj/Ctrl-World.git "$CS689_WORK/Ctrl-World"
GIT_LFS_SKIP_SMUDGE=1 git -C "$CS689_WORK/Ctrl-World" checkout --detach \
  99fb20683fd79dfa6d0c6feb9d49c6c55eecd50d
```

Keep that checkout unmodified. The required example videos and pose annotations
are regular Git files under `dataset_example/droid_subset/`; normalization
statistics are under `dataset_meta_info/droid/`. Git LFS downloads and the full
DROID dataset are unnecessary for the supplied workflow. Dataset information is
available from the [DROID project](https://droid-dataset.github.io/) and the
[upstream-linked dataset](https://huggingface.co/datasets/cadene/droid_1.0.1).

The model depends on [Ctrl-World](https://huggingface.co/yjguo/Ctrl-World),
[CLIP](https://huggingface.co/openai/clip-vit-base-patch32), and
[Stable Video Diffusion](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid).
The dependency configuration pins the required files and their hashes. Review
the publishers' access and license terms; set `HF_TOKEN` if authentication is
required. Ctrl-World and CLIP use MIT licenses; SVD uses its own Stability AI
Community License. Model downloads require about 18.9 GB, plus working space.

```bash
# Show the download plan without downloading anything.
python submission/fetch_dependencies.py --storage "$CS689_WORK" --models
# Download and verify model files into the external workspace.
python submission/fetch_dependencies.py --storage "$CS689_WORK" --models --download
```

Decord's Linux wheel may contain an incorrect internal Python tag. This helper
checks decoding and repairs only that known metadata issue:

```bash
python submission/repair_decord.py \
  --video "$CS689_WORK/Ctrl-World/dataset_example/droid_subset/videos/val/899/0.mp4"
python -m pip check
```

## Input masks

Background masks specify where guidance and evaluation are applied. A value of
1 selects a pixel and 0 excludes it. The same user-defined regions are held fixed
across action branches and methods. Masks apply to external-camera views; the
wrist-camera view is generated without masked guidance. A selected region is not
a guarantee that its appearance cannot change.

The runner accepts externally supplied `.npy` files containing binary `uint8`
arrays of shape `(192, 320)`. Name them
`official_<episode>_start<index>__view0.npy` and
`official_<episode>_start<index>__view1.npy`, and pass their directory through
`--masks`. Masks must select at least 1% of the image. They are not included in
the archive; their hashes are recorded when running the code.

## Running and reproducing the main comparisons

Use `submission/reproduce.py` for a fresh run. It prepares model inputs, runs
native sampling and guided alternatives, and computes background error and branch
agreement. Its default configuration is defined in that script. It does not
require saved project outputs.

Validate the external inputs and inspect the execution plan:

```bash
python submission/reproduce.py --study short \
  --upstream "$CS689_WORK/Ctrl-World" --assets "$CS689_WORK/assets" \
  --masks "$CS689_WORK/masks" --output "$CS689_WORK/output/short" --plan
```

Generate predictions and measurements on a CUDA GPU:

```bash
python submission/reproduce.py --study short \
  --upstream "$CS689_WORK/Ctrl-World" --assets "$CS689_WORK/assets" \
  --masks "$CS689_WORK/masks" --output "$CS689_WORK/output/short" --run
```

For longer video continuations, use `--study long` and a new output directory:

```bash
python submission/reproduce.py --study long \
  --upstream "$CS689_WORK/Ctrl-World" --assets "$CS689_WORK/assets" \
  --masks "$CS689_WORK/masks" --output "$CS689_WORK/output/long" --run
```

`--plan` checks inputs without inference or creating outputs. `--run` verifies
model and control checks and refuses to overwrite an existing output directory.
It writes native arrays and `frame_metrics.csv`, `unit_metrics.csv`,
`method_means.csv`, and `run.json` to the selected directory.

`Dobs` measures error relative to the observed background; `pair_gap` measures
branch disagreement; `R0` measures initial-frame error; `Dself` measures change
from the generated initial frame. The standalone runner reproduces these primary
comparisons, not the supplementary PSNR/SSIM or historical timing tables. Results
depend on the supplied masks and numerical environment. Freshly generated inputs
do not guarantee bitwise equality with previously cached runs.

## Tests and source layout

```bash
python -B -m unittest discover -s tests/unit -v
python -B -m unittest discover -s submission -p 'test_*.py' -v
```

These tests use synthetic inputs and mock components; no datasets, downloads,
or real model weights are needed.

- `src/causal_guidance/`: model adapter, sampling, continuation, losses, metrics,
  and data utilities.
- `submission/`: standalone runner, model downloader, environment helper, and tests.
- `scripts/` and `configs/`: original research drivers and public configurations.
  Dated drivers reference execution files omitted from this archive; use the
  standalone entrypoint above for a fresh run.
- `tests/unit/`: selected data-free tests for the core implementation.

To inspect or rebuild the code-only package after editing:

```bash
python submission/package_code.py --list
python submission/package_code.py --output "$CS689_WORK/CS689Zhengzhong_code.zip"
python submission/package_code.py --verify "$CS689_WORK/CS689Zhengzhong_code.zip"
```

Submit the ZIP. Downloaded inputs and generated outputs are excluded by the
packager's source-file allowlist. No full GPU experiment was rerun to prepare
this source-only submission.
