# PixelRestore AI · Interview preparation

**What question did you test?** Can a small network trained on a 256-image DIV2K pool after an initial 64-image run improve upon bicubic 2× enlargement under a known degradation? Quote the per-dataset numbers in RESEARCH_REPORT.md. Distinguish benchmark reconstruction fidelity from perceived realism.

**Walk through a prediction.** OpenCV enlarges a color image with bicubic interpolation. SRCNN maps its normalized luminance through 64 feature maps, 32 nonlinear mixtures and a one-channel reconstruction. We quantize predicted luminance, reuse bicubic chroma and convert back to color.

**Why initialize an identity path?** One filter path initially copies positive luminance at the central pixel. The final convolution starts at zero elsewhere. Optimization can learn changes around a useful starting output while preserving the three-layer architecture. There is no separate residual branch. An initialization ablation would be needed to quantify the benefit.

**Why do image-level splits matter?** Two patches of the same scene can share edges, textures and even pixels. We choose source-image IDs before extracting patches. Model selection uses eight validation photographs. Sixteen other DIV2K scenes are held back until benchmarking.

**Explain the metrics.** MSE is mean squared pixel error. With a peak of one, PSNR equals −10 log10(MSE). SSIM compares local luminance, contrast and structure. The reported PSNR is the mean of image PSNRs, which differs from computing PSNR from a pooled MSE. Uploads lack a reference, so the app reports dimensions and latency.

**What does timing include?** Restoration from a decoded BGR array through the final BGR output, including transfers. The harness warms each method, synchronizes CUDA and takes the median of three repetitions per image. Upload, decode, PNG encoding and browser rendering fall outside this interval. Compare latency within a dataset because image sizes vary.

**How did you fit the GPU?** Training uses groups of eight 64×64 patches. During inference, processing 256×256 output tiles bounds feature memory. Each tile includes six output pixels of context on each side. The 9×9 and 5×5 filters add radii four and two, making a 13×13 receptive field.

**What could fail outside this benchmark?** The learned mapping sees one synthetic degradation. JPEG artifacts, camera sharpening and unknown resampling change the task. Predicted high frequencies may deviate from the real scene. The two interpolation stages and YCrCb conversion also affect the metrics.

**What would you test next?** Repeat across seeds, increase the training set, evaluate complete DIV2K images, and ablate identity initialization and degradation choice. Keep the same reference images, metrics and hardware for each comparison.


