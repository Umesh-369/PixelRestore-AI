import logging
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METHODS = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC}


class SRCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(1, 64, 9, padding=4, padding_mode="replicate"), nn.ReLU(),
            nn.Conv2d(64, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 1, 5, padding=2, padding_mode="replicate"),
        )
        # Seed a luminance identity path. All three layers are fully trainable.
        with torch.no_grad():
            self[0].weight[0].zero_()
            self[0].weight[0, 0, 4, 4] = 1
            self[0].bias[0] = 0
            self[2].weight[0].zero_()
            self[2].weight[0, 0, 0, 0] = 1
            self[2].bias[0] = 0
            self[4].weight.zero_()
            self[4].weight[0, 0, 2, 2] = 1
            self[4].bias.zero_()


class FSRCNN(nn.Module):
    """Lightweight LR-grid FSRCNN with a fixed bicubic luminance skip."""
    def __init__(self):
        super().__init__()
        layers = []
        for cin, cout, kernel in [(1,32,5), (32,8,1), (8,8,3), (8,8,3), (8,32,1)]:
            layers.extend([nn.Conv2d(cin, cout, kernel, padding=kernel//2), nn.PReLU(cout)])
        self.features = nn.Sequential(*layers)
        self.up = nn.ConvTranspose2d(32, 1, 9, stride=2, padding=4, output_padding=1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        base = nn.functional.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
        return base + self.up(self.features(x))


def luminance(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)[:, :, 0]


def pair(hr):
    h, w = hr.shape[:2]
    hr = hr[:h // 2 * 2, :w // 2 * 2]
    return cv2.resize(hr, (w // 2, h // 2), interpolation=cv2.INTER_CUBIC), hr


def upscale(image, method):
    return cv2.resize(image, None, fx=2, fy=2, interpolation=METHODS[method])


def load_model(device=DEVICE, method="srcnn"):
    # Keep luminance quantization stable across cuDNN's tile-shape-dependent kernels.
    torch.backends.cudnn.allow_tf32 = False
    model = {"srcnn": SRCNN, "fsrcnn": FSRCNN}[method]()
    path = OUT / ("fsrcnn/best.pt" if method == "fsrcnn" else "best.pt")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device).eval()


TILE_SIZE = int(os.environ.get("PIXELRESTORE_TILE_SIZE", "256"))
if TILE_SIZE not in (256, 512):
    raise ValueError("PIXELRESTORE_TILE_SIZE must be 256 or 512")
HALO = 6  # The 9x9 and 5x5 spatial convolutions have radii four and two.


def _reconstruct(image, output, model, tile):
    device = next(model.parameters()).device
    height, width = output.shape[:2]
    for top in range(0, height, tile):
        bottom = min(height, top + tile)
        low_grid = isinstance(model, FSRCNN)
        halo = 16 if low_grid else HALO
        a, end = max(0, top-halo), min(height, bottom+halo)
        # Resize on the original 2x grid. Two extra source rows on either
        # side cover the cubic kernel even at a strip boundary.
        first = max(0, a//2 - 2)
        last = min(len(image), (end+1)//2 + 2)
        strip = upscale(image[first:last], "bicubic")[a-2*first:end-2*first]
        color = cv2.cvtColor(strip, cv2.COLOR_BGR2YCrCb)
        for left in range(0, width, tile):
            right = min(width, left+tile)
            b, stop = max(0, left-halo), min(width, right+halo)
            if low_grid:
                patch = luminance(image[a//2:end//2, b//2:stop//2])
            else:
                patch = color[:, b:stop, 0]
            patch = np.ascontiguousarray(patch)
            x = torch.from_numpy(patch).to(device, torch.float32).div_(255)
            pred = model(x[None, None])[0, 0, top-a:bottom-a, left-b:right-b]
            center = color[top-a:bottom-a, left:right].copy()
            center[:, :, 0] = pred.clamp(0, 1).mul_(255).round_().byte().cpu().numpy()
            cv2.cvtColor(center, cv2.COLOR_YCrCb2BGR, dst=output[top:bottom, left:right])


@torch.inference_mode()
def restore(image, method, model=None, tile_size=TILE_SIZE, stats=None):
    if method in METHODS:
        return upscale(image, method)
    if method not in ("srcnn", "fsrcnn") or model is None:
        raise ValueError("Learned reconstruction requires a trained checkpoint")
    if tile_size not in (256, 512):
        raise ValueError("Select a 256 or 512 pixel tile")
    h, w = image.shape[:2]
    result = np.empty((2*h, 2*w, 3), dtype=np.uint8)
    while True:
        device = next(model.parameters()).device
        try:
            _reconstruct(image, result, model, tile_size)
            if stats is not None:
                stats.update(device=device.type, tile=tile_size)
            return result
        except torch.cuda.OutOfMemoryError:
            if device.type != "cuda":
                raise
        # Release the failed call's traceback and its tensors before retrying.
        torch.cuda.empty_cache()
        if tile_size > 64:
            tile_size //= 2
            logging.warning("CUDA memory exhausted. Retrying %s with %d px tiles.", method.upper(), tile_size)
        else:
            logging.warning("CUDA memory exhausted at 64 px. Running %s on CPU.", method.upper())
            cpu_model = type(model)().eval()
            cpu_model.load_state_dict(model.state_dict())
            model, tile_size = cpu_model, 128
