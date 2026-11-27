import argparse
import json
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from core import DEVICE, OUT, ROOT, FSRCNN, SRCNN, luminance, pair, upscale


def patches(paths, count, rng, mixed=False, low_grid=False):
    inputs, targets = [], []
    for path in paths:
        image = cv2.imread(str(path))
        lr, hr = pair(image)
        x, y = luminance(upscale(lr, "bicubic")), luminance(hr)
        low = luminance(lr) if low_grid else None
        for index in range(count):
            # Keep uniform patches for smooth regions. For half the batch pool,
            # prefer a crop where interpolation has more detail to recover.
            candidates = [tuple(rng.integers(0, n - 63) for n in y.shape)
                          for _ in range(4 if mixed and index % 2 else 1)]
            def error(pos):
                i, j = pos
                return cv2.norm(x[i:i+64, j:j+64], y[i:i+64, j:j+64], cv2.NORM_L2)
            i, j = max(candidates, key=error) if len(candidates) > 1 else candidates[0]
            if low_grid:
                i, j = i//2*2, j//2*2
                inputs.append(low[i//2:i//2+32, j//2:j//2+32].copy())
            else:
                inputs.append(x[i:i+64, j:j+64].copy())
            targets.append(y[i:i+64, j:j+64].copy())
    return TensorDataset(*(torch.from_numpy(np.stack(a))[:, None] for a in (inputs, targets)))


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("srcnn", "fsrcnn"), default="srcnn")
    parser.add_argument("--epochs", type=int, default=10, help="Total target epoch")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh-patches", action="store_true", help="Resample mixed uniform/detail crops each epoch")
    parser.add_argument("--learning-rate", type=float, help="Override Adam learning rate for this run")
    parser.add_argument("--train-images", type=int, help="Training pool size (64 images sampled per epoch)")
    parser.add_argument("--decay-every", type=int, help="Halve LR after this many continuation epochs")
    args = parser.parse_args()
    low_grid = args.model == "fsrcnn"
    folder = OUT / "fsrcnn" if low_grid else OUT
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "last.pt").exists() and not args.resume:
        parser.error("Existing run found. Use --resume or move the results directory.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    rng = np.random.default_rng(args.seed)
    pool = sorted((ROOT / "DIV2K_train_HR").rglob("*.png"))
    valid = sorted((ROOT / "DIV2K_valid_HR").rglob("*.png"))
    if len(pool) < 64 or len(valid) < 24:
        parser.error("Expected at least 64 training and 24 validation PNG files")
    train = sorted(rng.choice(pool, 64, replace=False))
    manifest = {k: [p.relative_to(ROOT).as_posix() for p in paths] for k, paths in
                [("train", train), ("validation", valid[:8]), ("test", valid[8:24])]}
    model = (FSRCNN() if low_grid else SRCNN()).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    history, best = [], float("inf")
    config = {}
    if args.resume:
        state = torch.load(folder / "last.pt", map_location=DEVICE, weights_only=True)
        previous = state["manifest"]
        if ((state["seed"], state["batch_size"]) != (args.seed, args.batch_size)
                or any(previous[k] != manifest[k] for k in ("validation", "test"))
                or previous["train"][:64] != manifest["train"]):
            parser.error("Resume requires the original seed, batch size and source images")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best = state["history"], state["best"]
        config = state.get("continuation", {})
    size = args.train_images or config.get("images", 64)
    if not 64 <= size <= len(pool):
        parser.error("--train-images exceeds available data or is below 64")
    extra = sorted(set(pool) - set(train))
    expanded = train + list(np.random.default_rng(args.seed).permutation(extra)[:size-64])
    manifest["train"] = [p.relative_to(ROOT).as_posix() for p in expanded]
    if args.resume and manifest["train"][:len(previous["train"])] != previous["train"]:
        parser.error("The resumed training pool must retain its original images")
    fresh = args.fresh_patches or config.get("fresh", False)
    decay = args.decay_every if args.decay_every is not None else config.get("decay", 0)
    if decay < 0:
        parser.error("--decay-every must be nonnegative")
    origin = config.get("origin", len(history)) if args.decay_every is None else len(history)
    if args.learning_rate is not None:
        for group in opt.param_groups:
            group["lr"] = args.learning_rate
    (folder / "split.json").write_text(json.dumps(manifest, indent=2))
    tr = patches(train, 32, rng, low_grid=low_grid)
    va = patches(valid[:8], 16, rng, low_grid=low_grid)
    for epoch in range(len(history) + 1, args.epochs + 1):
        if fresh or size > 64:
            sampler = np.random.default_rng(args.seed + epoch)
            selected = sampler.choice(expanded, 64, replace=False)
            tr = patches(selected, 32, sampler, mixed=fresh, low_grid=low_grid)
        if decay and epoch > origin + 1 and (epoch-origin-1) % decay == 0:
            for group in opt.param_groups:
                group["lr"] *= .5
        gen = torch.Generator().manual_seed(args.seed + epoch)
        aug = random.Random(args.seed + epoch)
        model.train()
        total = 0.
        for x, y in DataLoader(tr, args.batch_size, shuffle=True, generator=gen):
            k = aug.randrange(4)
            x, y = [t.rot90(k, (-2, -1)) for t in (x, y)]
            if aug.randrange(2):
                x, y = x.flip([-1]), y.flip([-1])
            x, y = [t.to(DEVICE).float() / 255 for t in (x, y)]
            opt.zero_grad()
            error = model(x) - y
            # Exclude predictions whose receptive field crosses this training crop.
            if fresh:
                margin = 14 if low_grid else 6
                error = error[:, :, margin:-margin, margin:-margin]
            loss = error.square().mean()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        model.eval()
        val = 0.
        with torch.no_grad():
            for x, y in DataLoader(va, args.batch_size):
                error = model(x.to(DEVICE).float()/255) - y.to(DEVICE).float()/255
                val += error.square().mean().item() * len(x)
        val /= len(va)
        row = dict(epoch=epoch, train=total/len(tr), validation=val,
                   sampling="fresh-mixed" if fresh else ("fresh-uniform" if size > 64 else "fixed-uniform"),
                   lr=opt.param_groups[0]["lr"])
        history.append(row)
        if val < best:
            best = val
            save(model.state_dict(), folder / "best.pt")
        save(dict(model=model.state_dict(), optimizer=opt.state_dict(), history=history, best=best,
                  seed=args.seed, batch_size=args.batch_size, manifest=manifest,
                  continuation=dict(images=size, fresh=fresh, decay=decay, origin=origin)), folder / "last.pt")
        (folder / "history.json").write_text(json.dumps(history, indent=2))
        print(DEVICE, row, flush=True)


if __name__ == "__main__":
    main()

