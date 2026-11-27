# PixelRestore AI

**A 2× image super-resolution studio and a reproducible comparison of bicubic interpolation, SRCNN, and residual FSRCNN.**

Can a small network recover enough detail to justify its extra inference time? On 16 held-out DIV2K crops, residual FSRCNN gained **0.586 dB over bicubic** and ran in **12.12 ms per crop** on an RTX 3050 Laptop GPU. SRCNN gained **0.501 dB** and took **22.13 ms**. The studio lets you inspect where those differences appear in an image.

[Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Model design](#model-design) · [Reproduce the experiment](#reproduce-the-experiment) · [Research report](RESEARCH_REPORT.md)

![Restoration Studio displaying a held-out photograph with a draggable before-and-after divider](docs/studio.png)

## Quick start

The trained weights and a sample image ship with the project. You only need the source datasets to train or rerun the benchmarks.

**On the configured laptop**, run this from the project root in PowerShell.

```powershell
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open the studio, keep the preloaded DIV2K sample, and select **Restore image**. Drag the divider across an edge or textured region to inspect the reconstruction. [Open the local studio](http://127.0.0.1:8000) · [Interactive API docs](http://127.0.0.1:8000/docs)

<details>
<summary><strong>Install from a fresh checkout on Windows</strong></summary>

Tested with Python 3.13.3 and Node.js 22.17.1. The following commands install the CUDA 12.8 PyTorch build, build the React frontend, and serve it through FastAPI. For a CPU-only install, change the PyTorch index suffix from `cu128` to `cpu`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python -m pip install -r requirements.txt
Push-Location frontend
npm.cmd ci
npm.cmd run build
Pop-Location
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

The submission ZIP already includes the built frontend. For frontend development, run `npm.cmd run dev` inside `frontend/` while the API is listening on port 8000.

</details>

## Benchmarks

Mean per-image luminance PSNR in dB. The epoch-9 column preserves the original checkpoint so the effect of continued training is visible alongside the interpolation baseline.

| Held-out images | Bicubic | SRCNN · epoch 9 | SRCNN · epoch 45 | Residual FSRCNN · epoch 30 |
|:---|---:|---:|---:|---:|
| DIV2K · 16 center crops | 31.019 | 31.179 | 31.520 | **31.606** |
| Set5 · 5 images | 33.107 | 33.427 | 34.112 | **34.115** |
| Set14 · 14 images | 29.499 | 29.733 | 30.109 | **30.129** |

**Quality and speed on DIV2K.** The two trained models finished within 0.09 dB of each other. Moving feature extraction to the low-resolution grid made residual FSRCNN the faster learned method in this experiment.

| Method | Parameters | SSIM ↑ | MSE ↓ | Latency per crop ↓ |
|:---|---:|---:|---:|---:|
| Bicubic | — | 0.92275 | 0.001060 | **0.60 ms** |
| SRCNN | 8,129 | 0.92622 | 0.000932 | 22.13 ms |
| Residual FSRCNN | 5,233 | **0.92727** | **0.000923** | 12.12 ms |

Every method received the same OpenCV bicubic-downsampled input. Evaluation used full-range luminance, a two-pixel border shave, and normalized MSE. Latency includes resizing, model execution, and transfers, with one warm-up and three timed calls per image. The synthetic degradation differs from the MATLAB protocol used by many published benchmarks. [Per-image CSV](results/benchmarks.csv) · [Benchmark metadata](results/benchmarks.json) · [Evaluation protocol](RESEARCH_REPORT.md#evaluation-protocol)

## Inspect the reconstructions

| Workspace | What to look for |
|:---|:---|
| **Restoration Studio** | Upload a PNG or JPEG, select a method, drag the input/output divider, and download the 2× PNG. |
| **Comparison Lab** | Compare input, bicubic, and SRCNN at the same magnification. Look at thin edges and repeated textures. |
| **Research Dashboard** | Choose a benchmark, pan and zoom against ground truth, then toggle absolute luminance-error heatmaps. All methods share the same error scale. |

![Matched detail crops showing the input, bicubic interpolation, SRCNN reconstruction, and reference](results/detail.png)

[Comparison Lab screenshot](docs/comparison.png) · [Research Dashboard screenshot](docs/research.png)

## Model design

Both networks predict luminance and reuse bicubic chroma. Their main architectural difference is where the convolutional work happens.

| | SRCNN | Residual FSRCNN |
|:---|:---|:---|
| Input to learned layers | Bicubic-upscaled luminance | Original low-resolution luminance |
| Feature extraction | 9×9 convolution with 64 channels | 5×5 convolution with 32 channels |
| Feature mapping | 1×1 convolution with 32 channels and ReLU | Shrink to 8 channels, apply two 3×3 mappings, expand to 32 channels with PReLU |
| Reconstruction | 5×5 convolution directly predicts output luminance | Stride-2 transposed convolution predicts a correction added to bicubic luminance |

**Large images on 4 GB VRAM.** Inference runs on overlapping 256×256 output tiles. Each tile reads neighboring pixels, then writes its center into the output image. In the large-image API test, SRCNN restored a 6000×4000 JPEG to a 12000×8000 PNG in **5.25 seconds of inference**, with **37 MiB peak PyTorch CUDA allocation**. The combined test client, server, and decoder peaked at 1,547 MiB of system RAM. [Measured memory and timing by image size](results/resolution_checks.json)

## Reproduce the experiment

SRCNN trained for ten epochs on 64 DIV2K photographs, then resumed for 40 epochs with a 256-image pool. Each continuation epoch drew 2,048 fresh patches with a mix of uniform and high-error crops, paired rotations, and flips. The fixed validation set contained 128 patches from eight separate images. Validation MSE selected epoch 45 for SRCNN and epoch 30 for residual FSRCNN. [Image split](results/split.json) · [SRCNN loss curve](results/loss.png) · [Residual FSRCNN loss curve](results/fsrcnn-loss.png)

**Evaluate the shipped weights.** Extract the DIV2K validation HR images under `DIV2K_valid_HR/` using the directory layout in the split manifest. Fetch the Set5 and Set14 references, then run the evaluation from the repository root. [DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) · [Set5 and Set14 reference images](https://github.com/jbhuang0604/SelfExSR/tree/master/data)

```powershell
.\.venv\Scripts\python fetch_benchmarks.py
.\.venv\Scripts\python evaluate.py
```

<details>
<summary><strong>Train from scratch or resume a checkpoint</strong></summary>

For a fresh run, use a separate project copy with an empty `results/` directory. Extract the DIV2K training HR images under `DIV2K_train_HR/` alongside the validation set. The commands below recreate the two training schedules with the default seed 42 and batch size 8.

```powershell
.\.venv\Scripts\python train.py --epochs 10
.\.venv\Scripts\python train.py --resume --epochs 50 --fresh-patches --train-images 256 --learning-rate 0.0003 --decay-every 16
.\.venv\Scripts\python train.py --model fsrcnn --epochs 30 --fresh-patches --train-images 256 --learning-rate 0.001 --decay-every 12
```

Each model saves its validation-selected weights in `best.pt` and its latest optimizer state in `last.pt`. To extend either shipped run, use a larger **total** epoch count.

```powershell
.\.venv\Scripts\python train.py --resume --epochs 55
.\.venv\Scripts\python train.py --model fsrcnn --resume --epochs 35
```

</details>

<details>
<summary><strong>Verify the API, tile boundaries, and large-image handling</strong></summary>

```powershell
.\.venv\Scripts\python -m pip install httpx==0.28.1
.\.venv\Scripts\python verify.py
.\.venv\Scripts\python verify_resolution.py
```

The focused suite checks checkpoint identity, benchmark aggregation, heatmaps, upload handling, tile seams, and CUDA memory recovery. The resolution test sends 2, 5, 12, and 24 MP inputs through the API and decodes each output PNG.

Default upload limits are 25 MiB, 24 million pixels, and 8,192 pixels per side. Set `PIXELRESTORE_TILE_SIZE` to `256` or `512` and `PIXELRESTORE_MAX_PIXELS` before starting the server to configure inference. The API reports the device and final tile size in the response headers.

</details>

## Scope and limitations

The models learned a single synthetic 2× degradation with one training seed. The experiment measures agreement with known references. Real photographs can also contain lens blur, sensor noise, JPEG artifacts, and unknown resampling. The studio reports inference time and dimensions for user uploads. Ground-truth fidelity scores are available for the held-out benchmark images.

[Full research report](RESEARCH_REPORT.md) · [Original SRCNN paper and project](https://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html) · [Models and inference implementation](core.py)

