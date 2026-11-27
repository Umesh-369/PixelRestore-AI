"""Inference-only PyTorch architectures compatible with the official Real-ESRGAN weights."""
import hashlib
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from core import OUT

WEIGHTS = {
    2: ("RealESRGAN_x2plus.pth", "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"),
    4: ("realesr-general-x4v3.pth", "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"),
}


def conv(inputs, outputs):
    return nn.Conv2d(inputs, outputs, 3, padding=1)


class Compact4x(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for index in range(33):
            layers.extend([conv(64 if index else 3, 64), nn.PReLU(64)])
        self.body = nn.Sequential(*layers, conv(64, 48))

    def forward(self, x):
        return F.pixel_shuffle(self.body(x), 4) + F.interpolate(x, scale_factor=4)


class DenseBlock(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            setattr(self, f"conv{i+1}", conv(64 + 32*i, 32 if i < 4 else 64))

    def forward(self, x):
        features = x
        for i in range(1, 5):
            new = F.leaky_relu(getattr(self, f"conv{i}")(features), 0.2)
            features = torch.cat((features, new), dim=1)
        return x + 0.2 * self.conv5(features)


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class RRDB2x(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = conv(12, 64)
        self.body = nn.Sequential(*(RRDB() for _ in range(23)))
        self.conv_body = conv(64, 64)
        self.conv_up1, self.conv_up2 = conv(64, 64), conv(64, 64)
        self.conv_hr, self.conv_last = conv(64, 64), conv(64, 3)

    def forward(self, x):
        x = self.conv_first(F.pixel_unshuffle(x, 2))
        x = x + self.conv_body(self.body(x))
        for layer in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(layer(F.interpolate(x, scale_factor=2)), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), 0.2))


@lru_cache(maxsize=2)
def network(scale):
    name, digest = WEIGHTS[scale]
    path = OUT / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing pretrained checkpoint: {name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Checkpoint checksum failed: {name}")
        stream.seek(0)
        weights = torch.load(stream, map_location="cpu", weights_only=True)
    model = RRDB2x() if scale == 2 else Compact4x()
    model.load_state_dict(weights.get("params_ema", weights.get("params")), strict=True)
    return model.eval()
