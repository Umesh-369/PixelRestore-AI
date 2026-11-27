# PixelRestore AI · Matched 2× super-resolution experiments

We tested whether additional supervised training improves SRCNN over its original checkpoint and bicubic interpolation, and whether a smaller network operating on the LR grid offers a useful quality–latency tradeoff.

## Data and training

The initial run used 64 DIV2K images, 32 fixed 64×64 HR patches per image and ten epochs at an Adam learning rate of 0.0001. Continuation resumed the epoch-10 optimizer and weights. The pool grew to 256 of the 800 available training images. Each subsequent epoch sampled 64 images without replacement and drew 32 fresh patches per image. Half were uniform. For the other half, the sampler chose the largest bicubic-to-reference L2 error among four candidate locations. Batch size was eight, with paired rotations and horizontal reflections. Each epoch made 256 optimizer updates.

SRCNN maps bicubic full-range Y through 9×9, 1×1 and 5×5 convolutions with 64, 32 and 1 output channels. A trainable identity initialization provides the bicubic starting point. In epochs 11–50, the crop loss excluded the outer six pixels, where patch padding lacks real neighbors. The learning rate was 0.0003, halved after 16 and 32 continuation epochs. The fixed 128 validation patches from eight separate images retained the original full-patch scoring rule throughout. The change to sampling and loss support at epoch 11 explains the discontinuity in training MSE. Several factors changed together, so this experiment cannot attribute gains to one individual change.

The residual FSRCNN variant used a 5×5 feature extractor, 1×1 shrinking, two 3×3 mapping layers and 1×1 expansion (32/8/32 channels with PReLU). A 9×9 stride-two transposed convolution learns a correction added to bicubic interpolation of LR luminance. Chroma is interpolated from the LR color image for both models. This variant trained from scratch on the same pool for 30 epochs, using phase-aligned 32×32 LR patches and 64×64 targets, a 14-pixel training border exclusion and initial LR 0.001 halved every 12 epochs. Its validation crops have even-aligned origins. Compare the models on the common held-out images. We selected each checkpoint using its own minimum validation MSE.

Training used CUDA on the RTX 3050 Laptop GPU. All runs used seed 42. The eight validation images are DIV2K 0801–0808. Held-out DIV2K scenes are 0809–0824. Set5 and Set14 were used only for evaluation. [Manifest](results/split.json) · [SRCNN history](results/history.json) · [FSRCNN history](results/fsrcnn/history.json)

## Checkpoint audit

Training, evaluation and the API agree on the 2× pixel grid, OpenCV BGR color convention and full-range Y normalization. The application loads the strict state dictionary from the validation-selected checkpoint. The original epoch-9 checkpoint reproduced its recorded validation MSE of 0.001218342 on CPU at 0.001218254. Inference quantizes and clips luminance before conversion to BGR. The tile halo covers each network’s receptive field. The training correction removed boundary-only gradients from fresh crops.

**SRCNN** selected epoch 45 of 50, validation MSE 0.001152235, 8,129 trainable parameters. Checkpoint SHA-256 `19c358b7d89d57f5a46f4d4b1a2dbdc031bf7d89d4dfdaecd35e19f2b0a272e1`.

**FSRCNN** selected epoch 30 of 30, validation MSE 0.001228507, 5,233 trainable parameters. Checkpoint SHA-256 `38b9d9c9def5b89d953958372dbd4353a4c60fb730b1e6b47f6c8b1eadf74a61`.

## Evaluation protocol

DIV2K contributes one 768×512 HR center crop per scene. Set5 and Set14 use the supplied x2 HR references across their full even-sized extent. Each method receives identical synthesized LR pixels. We score the final 8-bit color reconstruction converted back to Y, shave two HR pixels on each border and normalize to [0,1]. PSNR uses peak one. SSIM uses scikit-image's default uniform 7×7 window and sample covariance. Dataset summaries are arithmetic means of per-image measurements.

Latency includes CPU resizing, tiled prediction and transfers as applicable. For each method and image, we warm up once, synchronize CUDA around three timed calls and retain the median. Disk reads, decoding, metric computation and PNG encoding are excluded. The following latency column averages image-level medians.

| Dataset | Method | PSNR (dB) | SSIM | MSE | Latency (ms) |
|---|---|---:|---:|---:|---:|
| DIV2K | Nearest | 28.172 | 0.88985 | 0.001831 | 0.42 |
| DIV2K | Bilinear | 30.086 | 0.90440 | 0.001254 | 0.45 |
| DIV2K | Bicubic | 31.019 | 0.92275 | 0.001060 | 0.60 |
| DIV2K | SRCNN | 31.520 | 0.92622 | 0.000932 | 22.13 |
| DIV2K | FSRCNN | 31.606 | 0.92727 | 0.000923 | 12.12 |
| Set5 | Nearest | 29.264 | 0.90618 | 0.001725 | 0.12 |
| Set5 | Bilinear | 31.934 | 0.92698 | 0.000933 | 0.13 |
| Set5 | Bicubic | 33.107 | 0.93823 | 0.000706 | 0.23 |
| Set5 | SRCNN | 34.112 | 0.94480 | 0.000492 | 7.75 |
| Set5 | FSRCNN | 34.115 | 0.94493 | 0.000505 | 5.20 |
| Set14 | Nearest | 27.015 | 0.86235 | 0.002440 | 0.22 |
| Set14 | Bilinear | 28.714 | 0.86780 | 0.001756 | 0.23 |
| Set14 | Bicubic | 29.499 | 0.88876 | 0.001506 | 0.29 |
| Set14 | SRCNN | 30.109 | 0.89149 | 0.001352 | 16.07 |
| Set14 | FSRCNN | 30.129 | 0.89351 | 0.001351 | 8.58 |

## Interpretation

- **DIV2K**. SRCNN gained +0.501 dB over bicubic (15/16 image wins) and +0.341 dB over epoch 9. Its mean SSIM change from bicubic was +0.00346. Residual FSRCNN scored +0.086 dB relative to final SRCNN.
- **Set5**. SRCNN gained +1.006 dB over bicubic (5/5 image wins) and +0.685 dB over epoch 9. Its mean SSIM change from bicubic was +0.00658. Residual FSRCNN scored +0.002 dB relative to final SRCNN.
- **Set14**. SRCNN gained +0.611 dB over bicubic (14/14 image wins) and +0.376 dB over epoch 9. Its mean SSIM change from bicubic was +0.00273. Residual FSRCNN scored +0.019 dB relative to final SRCNN.

The improvement is measured on reference luminance. A sub-decibel gain can leave smooth regions visually very similar. The dashboard shows the first held-out example in each dataset with matched pan, zoom and a common absolute-error scale (0–16 luminance levels).

![Matched center detail from DIV2K 0809](results/detail.png)

These are preliminary, single-seed measurements. Center cropping changes the distribution of content and reduces workload. OpenCV cubic downsampling differs from the official DIV2K MATLAB antialiased degradation. Direct leaderboard comparison requires reproducing the leaderboard's preprocessing and metric definitions. Full-frame evaluation, additional random seeds and testing on real camera inputs would clarify generalization.

[Per-image measurements](results/benchmarks.csv) · [Full visual comparison](results/reconstruction.png) · [Original SRCNN publication](https://mmlab.ie.cuhk.edu.hk/projects/SRCNN.html) · [DIV2K dataset study](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

