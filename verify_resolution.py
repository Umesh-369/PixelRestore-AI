"""Exercise full-size uploads and decode every returned PNG. Run on an idle GPU."""
import gc
import io
import json
import threading
import time

import cv2
import numpy as np
import psutil
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import app
from core import DEVICE, OUT, ROOT


def check(w, h):
    sample = cv2.imread(str(OUT / "sample.png"))
    image = np.tile(sample, (1+h//len(sample), 1+w//sample.shape[1], 1))[:h,:w]
    data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()
    del image
    gc.collect()
    process = psutil.Process()
    rss = [process.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(.02):
            rss.append(process.memory_info().rss)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        with TestClient(app) as client:
            response = client.post("/api/restore?method=srcnn", files={"file":("photo.jpg",data)})
            response.raise_for_status()
            expected = (2*w, 2*h)
            assert tuple(int(response.headers[k]) for k in ("x-width","x-height")) == expected
            with Image.open(io.BytesIO(response.content)) as png:
                assert png.size == expected and png.format == "PNG"
                png.load()
        if w == 6000:
            fixture = ROOT/".cache/24mp.jpg"
            fixture.parent.mkdir(exist_ok=True)
            fixture.write_bytes(data)
    finally:
        stop.set()
        thread.join()
    mib = 1024**2
    return dict(input=[w,h], output=list(expected), inference_seconds=round(float(response.headers["x-inference-ms"])/1000,3),
                device=response.headers["x-inference-device"], tile=int(response.headers["x-tile-size"]),
                rss_peak_mib=round(max(rss)/mib), rss_increase_mib=round((max(rss)-rss[0])/mib),
                torch_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/mib) if DEVICE.type=="cuda" else 0,
                torch_peak_reserved_mib=round(torch.cuda.max_memory_reserved()/mib) if DEVICE.type=="cuda" else 0)


if __name__ == "__main__":
    rows = []
    for size in [(2000,1000),(2500,2000),(4000,3000),(6000,4000)]:
        row = check(*size)
        rows.append(row)
        print(row, flush=True)
    (OUT/"resolution_checks.json").write_text(json.dumps(rows, indent=2))
