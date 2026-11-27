import csv
import hashlib
import json
from time import perf_counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import mean_squared_error, peak_signal_noise_ratio, structural_similarity
import torch

from core import DEVICE, METHODS, OUT, ROOT, load_model, luminance, pair, restore


def center(image, height, width):
    h, w = image.shape[:2]
    a, b = max(0, (h-height)//2), max(0, (w-width)//2)
    return image[a:a+height, b:b+width]


def metrics(hr, result):
    ref, pred = [luminance(t)[2:-2, 2:-2].astype(np.float64)/255 for t in (hr, result)]
    return dict(psnr=peak_signal_noise_ratio(ref, pred, data_range=1),
                ssim=structural_similarity(ref, pred, data_range=1),
                mse=mean_squared_error(ref, pred))


def montage(images, filename, crop=False):
    fig, axes = plt.subplots(1, len(images), figsize=(12, 3.5))
    for ax, (label, image) in zip(axes, images.items()):
        if crop:
            image = center(image, 80, 80)
        ax.imshow(image[:, :, ::-1], interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=140)
    plt.close(fig)


def figures(history, means, fs_history):
    plt.style.use("dark_background")
    plt.rcParams.update({"axes.facecolor":"#11191c", "figure.facecolor":"#11191c"})
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for key, color in [("train", "#50e7d6"), ("validation", "#f2b473")]:
        ax.plot([r["epoch"] for r in history], [r[key] for r in history], ".-", label=key, color=color)
    fresh = next((r["epoch"] for r in history if r.get("sampling") == "fresh-mixed"), None)
    if fresh and fresh > 1:
        ax.axvline(fresh-.5, color="#a5acaf", linestyle=":", label="fresh detail crops")
    ax.set(xlabel="Epoch", ylabel="Normalized luminance MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss.png")
    plt.close(fig)
    if fs_history:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        for key in ("train", "validation"):
            ax.plot([r["epoch"] for r in fs_history], [r[key] for r in fs_history], label=key)
        ax.set(xlabel="Epoch", ylabel="Normalized luminance MSE")
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / "fsrcnn-loss.png")
        plt.close(fig)
    for metric, unit in [("psnr", "PSNR (dB)"), ("ssim", "SSIM")]:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        colors = {"srcnn":"#50e7d6", "fsrcnn":"#f2b473"}
        bars = ax.bar(list(means), [v[metric] for v in means.values()],
                      color=[colors.get(method, "#657678") for method in means])
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.margins(y=.18)
        ax.set_ylabel(unit)
        ax.set_title("DIV2K held-out center crops")
        fig.tight_layout()
        fig.savefig(OUT / f"{metric}.png")
        plt.close(fig)


def main():
    torch.set_num_threads(4)
    models = {"srcnn": load_model()}
    if (OUT / "fsrcnn/best.pt").exists():
        models["fsrcnn"] = load_model(method="fsrcnn")
    history = json.loads((OUT / "history.json").read_text())
    paths = json.loads((OUT / "split.json").read_text())["test"]
    sets = {"DIV2K": [ROOT / p for p in paths]}
    for name, count in [("Set5", 5), ("Set14", 14)]:
        paths = sorted((ROOT / ".cache" / name).glob("*.png"))
        if len(paths) == count:
            sets[name] = paths
    rows, summary, examples = [], {}, {}
    methods = [*METHODS, *models]
    for dataset, paths in sets.items():
        for idx, path in enumerate(paths):
            hr = cv2.imread(str(path))
            if dataset == "DIV2K":
                hr = center(hr, 512, 768)
            lr, hr = pair(hr)
            images = {}
            for method in methods:
                model = models.get(method)
                stats = {}
                restore(lr, method, model, stats=stats)
                times = []
                for _ in range(3):
                    if DEVICE.type == "cuda":
                        torch.cuda.synchronize()
                    start = perf_counter()
                    pred = restore(lr, method, model, stats=stats)
                    if DEVICE.type == "cuda":
                        torch.cuda.synchronize()
                    times.append((perf_counter()-start)*1000)
                rows.append(dict(dataset=dataset, image=path.name, method=method, width=hr.shape[1],
                                 height=hr.shape[0], device=stats.get("device", "cpu"),
                                 ms=float(np.median(times)), **metrics(hr, pred)))
                images[method] = pred
            if idx == 0:
                examples[dataset] = path.name
                cv2.imwrite(str(OUT / f"{dataset}-reference.png"), hr)
                for method in ["bicubic", *models]:
                    cv2.imwrite(str(OUT / f"{dataset}-{method}.png"), images[method])
                    error = cv2.absdiff(luminance(hr), luminance(images[method]))
                    intensity = np.minimum(error.astype(np.uint16)*16, 255).astype(np.uint8)
                    heat = cv2.applyColorMap(intensity, cv2.COLORMAP_INFERNO)
                    cv2.imwrite(str(OUT / f"{dataset}-{method}-error.png"), heat)
            if dataset == "DIV2K" and idx == 0:
                cv2.imwrite(str(OUT / "sample.png"), lr)
                montage({"LR (nearest display)":images["nearest"], "Bicubic":images["bicubic"],
                         "SRCNN":images["srcnn"], "Reference":hr}, "reconstruction.png")
                montage({"LR (nearest display)":images["nearest"], "Bicubic":images["bicubic"],
                         "SRCNN":images["srcnn"], "Reference":hr}, "detail.png", True)
        summary[dataset] = {}
        for method in methods:
            subset = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
            summary[dataset][method] = {k: float(np.mean([r[k] for r in subset])) for k in ("psnr","ssim","mse","ms")}
    with (OUT/"benchmarks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    fs_history = json.loads((OUT/"fsrcnn/history.json").read_text()) if "fsrcnn" in models else []
    figures(history, summary["DIV2K"], fs_history)
    metadata = {}
    for name, model in models.items():
        folder = OUT / "fsrcnn" if name == "fsrcnn" else OUT
        curve = fs_history if name == "fsrcnn" else history
        metadata[name] = dict(params=sum(p.numel() for p in model.parameters()), epochs=len(curve),
                              train_images=len(json.loads((folder/"split.json").read_text())["train"]),
                              best_epoch=min(curve,key=lambda r:r["validation"])["epoch"],
                              sha256=hashlib.sha256((folder/"best.pt").read_bytes()).hexdigest())
    result = dict(summary=summary, counts={k:len(v) for k,v in sets.items()}, history=history,
                  params=metadata["srcnn"]["params"], best_epoch=metadata["srcnn"]["best_epoch"],
                  models=metadata, examples=examples, torch_version=str(torch.__version__),
                  device=torch.cuda.get_device_name() if DEVICE.type=="cuda" else "CPU")
    (OUT/"benchmarks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

