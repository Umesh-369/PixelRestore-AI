"""Validate actual encoded downloads and tile seams against single-tile inference."""
import io
import json
import tempfile
from pathlib import Path
from unittest.mock import patch as mock_patch

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from app import app
from core import DEVICE, OUT, ROOT
from uhd import enhance, passes, tiled


def check_download(client, source, width, height, mode, preset, fmt, expected):
    response = client.post("/api/uhd", params=dict(width=width, height=height, mode=mode,
                           preset=preset, format=fmt), files={"file": ("photo.jpg", source)})
    response.raise_for_status()
    headers = response.headers
    assert headers["content-disposition"].startswith("attachment;")
    assert len(response.content) == int(headers["content-length"])
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/f"download.{fmt}"
        path.write_bytes(response.content)
        with Image.open(path) as download:
            download.load()
            assert download.size == expected and download.format == fmt.upper()
            assert (int(headers["x-width"]), int(headers["x-height"])) == expected
            if mode == "pad":
                assert np.asarray(download)[0, 0].max() <= 2
    return dict(dimensions=expected, format=fmt, mode=mode, preset=preset, bytes=len(response.content),
                seconds=float(headers["x-inference-ms"])/1000, device=headers["x-inference-device"],
                tile=int(headers["x-tile-size"]), passes=headers["x-neural-passes"],
                peak_allocated_mib=round(int(headers["x-gpu-peak-bytes"])/1024**2, 2))


def main():
    with Image.open(OUT/"sample.png") as sample:
        patch = np.ascontiguousarray(np.asarray(sample.convert("RGB").resize((273,241)))[:,:,::-1])
    rows = []
    for factor in (2, 4):
        whole = tiled(patch, factor, DEVICE, 512, lambda _: None)
        tiles = tiled(patch, factor, DEVICE, 96, lambda _: None)
        delta = np.abs(whole.astype(np.int16)-tiles)
        # Inspect narrow strips on both sides of every interior seam.
        mask = np.zeros(delta.shape[:2], dtype=bool)
        for k in range(96*factor, mask.shape[0], 96*factor):
            mask[k-3:k+3] = True
        for k in range(96*factor, mask.shape[1], 96*factor):
            mask[:, k-3:k+3] = True
        seam = delta[mask]
        print("Seams", factor, seam.mean(), np.percentile(seam,99), seam.max(), flush=True)
        assert seam.mean() < 1 and np.percentile(seam, 99) <= 4
        rows.append(dict(factor=factor, seam_mae=float(seam.mean()), seam_p99=float(np.percentile(seam,99)),
                         seam_max=int(seam.max())))
    assert passes(1.5)==[2] and passes(4)==[4] and passes(8)==[2,4]
    small = patch[:19, :25]
    versions = [enhance(small, 100, 76, "fit", p, lambda _: None)[0].astype(float)
                for p in ("natural", "balanced", "high-detail")]
    base = cv2.resize(small, (100, 76), interpolation=cv2.INTER_CUBIC)
    errors = [np.abs(version-base).mean() for version in versions]
    assert 0 < errors[0] < errors[1] < errors[2]
    if DEVICE.type == "cuda":
        attempts = []
        def exhaust_gpu(image, factor, device, tile, update):
            attempts.append((device.type, tile))
            if device.type == "cuda":
                raise torch.cuda.OutOfMemoryError("simulated allocation failure")
            return tiled(image, factor, device, tile, update)
        with mock_patch("uhd.tiled", side_effect=exhaust_gpu):
            cpu, stats = enhance(small, 100, 76, "fit", "high-detail", lambda _: None)
        assert stats["device"] == "cpu" and cpu.shape == (76, 100, 3)
        assert attempts[-2] == ("cuda", 48) and len(attempts) >= 3
        rows.append(dict(simulated_oom_attempts=attempts))
    fixture = next(iter(sorted((ROOT/"DIV2K_valid_HR").rglob("*.png"))), OUT/"sample.png")
    with Image.open(fixture) as source, TestClient(app) as client:
        for w,h,tw,th,mode,preset,fmt,expected in [
            (960,540,3840,2160,"fit","natural","png",(3840,2160)),
            (1920,1080,7680,4320,"fit","balanced","jpeg",(7680,4320)),
            (101,79,170,100,"pad","natural","webp",(170,100)),
            (101,79,170,100,"crop","high-detail","png",(170,100)),
            (101,79,170,100,"fit","balanced","png",(128,100)),
            (101,79,808,632,"fit","balanced","png",(808,632)),
        ]:
            data = io.BytesIO()
            ImageOps.fit(source.convert("RGB"),(w,h)).save(data,"JPEG",quality=88)
            row = check_download(client,data.getvalue(),tw,th,mode,preset,fmt,expected)
            rows.append(dict(input=[w,h], **row))
            print(row, flush=True)
    (OUT/"uhd_checks.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
