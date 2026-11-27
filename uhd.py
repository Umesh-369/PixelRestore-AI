"""Aspect-aware full-resolution inference. Only halo-padded tiles visit the GPU."""
import math

import cv2
import numpy as np
import psutil
import torch

from core import DEVICE
from real_models import network

PRESETS = {"natural": 0.60, "balanced": 0.82, "high-detail": 1.0}
HALO = {2: 96, 4: 36}


def dimensions(w, h, width, height, mode):
    scale = min(width/w, height/h)
    fit = max(1, round(w*scale)), max(1, round(h*scale))
    return (width, height) if mode == "crop" else fit


def passes(ratio):
    power = max(1, math.ceil(math.log2(ratio)))
    return ([2] if power % 2 else []) + [4] * (power//2)


@torch.inference_mode()
def predict(model, patch, factor, device):
    rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(rgb).to(device).permute(2, 0, 1).unsqueeze(0).float().div_(255)
    with torch.autocast(device.type, enabled=device.type == "cuda", dtype=torch.float16):
        y = model(x)
    rgb = y[0].permute(1, 2, 0).float().clamp_(0, 1).mul_(255).round_().byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def tiled(image, factor, device, tile, update):
    h, w = image.shape[:2]
    padded = image
    if factor == 2 and (h % 2 or w % 2):
        padded = cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_REPLICATE)
    result = np.empty((h*factor, w*factor, 3), np.uint8)
    model = network(factor).to(device)
    halo = HALO[factor]
    count = math.ceil(h/tile)*math.ceil(w/tile)
    done = 0
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            left, top = max(0, x-halo), max(0, y-halo)
            patch = padded[top:y+tile+halo, left:x+tile+halo]
            restored = predict(model, patch, factor, device)
            sy, sx = (y-top)*factor, (x-left)*factor
            ch, cw = min(tile, h-y)*factor, min(tile, w-x)*factor
            result[y*factor:y*factor+ch, x*factor:x*factor+cw] = restored[sy:sy+ch, sx:sx+cw]
            done += 1
            update(done/count)
    return result


def enhance(image, width, height, mode, preset, update):
    h, w = image.shape[:2]
    ow, oh = dimensions(w, h, width, height, mode)
    if mode == "crop":
        # Crop early so a panoramic or very tall upload cannot inflate working memory.
        cw, ch = min(w, math.ceil(h*ow/oh)), min(h, math.ceil(w*oh/ow))
        x, y = (w-cw)//2, (h-ch)//2
        image = image[y:y+ch, x:x+cw]
    h, w = image.shape[:2]
    ratio = max(ow/w, oh/h)
    factors = passes(ratio)
    # For downscales avoid reconstructing a large intermediate just to discard it.
    if ratio < 1:
        image = cv2.resize(image, (max(1, round(w*ratio)), max(1, round(h*ratio))), interpolation=cv2.INTER_AREA)
    h, w = image.shape[:2]
    native_pixels = w*h*math.prod(factors)**2
    if 8*native_pixels + 16*width*height + 200*1024**2 > psutil.virtual_memory().available*.85:
        raise MemoryError
    device = DEVICE
    tile = 192 if device.type == "cuda" and torch.cuda.mem_get_info()[0] >= 1024**3 else 96
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    initial = image
    for index, factor in enumerate(factors):
        def progress(fraction):
            update((index + fraction)/len(factors))
        while True:
            try:
                image = tiled(image, factor, device, tile, progress)
                break
            except torch.cuda.OutOfMemoryError:
                if device.type != "cuda":
                    raise
            torch.cuda.empty_cache()
            if tile > 48:
                tile //= 2
            else:
                network(factor).cpu()
                device = torch.device("cpu")
                tile = 96
    def finish(frame):
        # Fractional center crop keeps thin and odd-sized inputs undistorted.
        if mode == "crop":
            from PIL import Image, ImageOps
            return np.asarray(ImageOps.fit(Image.fromarray(frame), (ow, oh), method=Image.Resampling.LANCZOS))
        if frame.shape[:2] == (oh, ow):
            return frame
        interp = cv2.INTER_AREA if frame.shape[1] >= ow else cv2.INTER_CUBIC
        return cv2.resize(frame, (ow, oh), interpolation=interp)

    image = finish(image)
    strength = PRESETS[preset]
    if strength < 1:
        image = cv2.addWeighted(image, strength, finish(initial), 1-strength, 0)
    if mode == "pad":
        x, y = (width-ow)//2, (height-oh)//2
        image = cv2.copyMakeBorder(image, y, height-oh-y, x, width-ow-x, cv2.BORDER_CONSTANT)
    return image, dict(device=device.type, tile=tile, factors=factors,
                       peak_bytes=torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else 0)
