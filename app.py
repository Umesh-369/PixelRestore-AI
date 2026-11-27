import base64
import io
import json
import os
import logging

import psutil
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
import torch

from core import DEVICE, METHODS, OUT, ROOT, TILE_SIZE, load_model, restore

app = FastAPI(title="PixelRestore AI", version="1.0")
lock = Lock()
networks = {}
model_times = {}
CHECKPOINTS = {"srcnn": "best.pt", "fsrcnn": "fsrcnn/best.pt"}
PUBLIC_FILES = {"sample.png", "loss.png", "psnr.png", "ssim.png", "reconstruction.png", "detail.png", "benchmarks.csv"}
PUBLIC_FILES.add("fsrcnn-loss.png")
for dataset in ("DIV2K", "Set5", "Set14"):
    PUBLIC_FILES.add(f"{dataset}-reference.png")
    for method in ("bicubic", *CHECKPOINTS):
        PUBLIC_FILES.update((f"{dataset}-{method}.png", f"{dataset}-{method}-error.png"))


MIB = 1024**2
MAX_PIXELS = int(os.getenv("PIXELRESTORE_MAX_PIXELS", "24000000"))
MAX_SIDE = 8192
MAX_BYTES = 25 * MIB
if not 1 <= MAX_PIXELS <= MAX_SIDE**2:
    raise ValueError("PIXELRESTORE_MAX_PIXELS must be between 1 and 8192 squared")


@app.exception_handler(MemoryError)
async def memory_error(request, exc):
    return JSONResponse({"detail": "System RAM ran out during reconstruction. Close other applications and retry."},
                        status_code=503)


@app.exception_handler(cv2.error)
async def opencv_error(request, exc):
    if exc.code == cv2.Error.StsNoMem:
        return await memory_error(request, exc)
    logging.error("OpenCV image processing failed", exc_info=exc)
    return JSONResponse({"detail":"OpenCV could not process this image."}, status_code=500)


@app.get("/api/limits")
def limits():
    return dict(max_pixels=MAX_PIXELS, max_side=MAX_SIDE, max_bytes=MAX_BYTES,
                scale=2, tile_size=TILE_SIZE)


def preflight(w, h, compare):
    if max(w, h) > MAX_SIDE:
        raise HTTPException(413, f"Input is {w} × {h}. Maximum length per side is {MAX_SIDE} px.")
    if w*h > MAX_PIXELS:
        raise HTTPException(413, f"Input has {w*h:,} pixels. Maximum is {MAX_PIXELS:,} pixels.")
    ow, oh = 2*w, 2*h
    if ow*oh > 4*MAX_PIXELS or max(ow, oh) > 2*MAX_SIDE:
        raise HTTPException(413, f"Requested output {ow} × {oh} exceeds the output limit.")
    # Allow for decode, final BGR, PNG encoder growth and band scratch.
    # Legacy comparison additionally holds two base64 images and JSON copies.
    estimate = (MAX_BYTES + 6*w*h + ow*oh*(26 if compare else 11)
                + 12*max(ow, oh)*(TILE_SIZE+16) + 160*MIB)
    available = psutil.virtual_memory().available
    if estimate > available * 0.85:
        raise HTTPException(503, f"Output {ow} × {oh} needs an estimated {estimate//MIB} MiB "
                            f"of working RAM. {available//MIB} MiB available. Close other applications and retry.")


def decode(file, compare=False):
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds 25 MiB.")
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Upload exceeds 25 MiB.")
    try:
        with Image.open(io.BytesIO(raw)) as src:
            if src.format not in {"PNG", "JPEG"}:
                raise HTTPException(415, "Choose a PNG or JPEG image.")
            preflight(*src.size, compare)
            src.verify()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, f"Image exceeds the {MAX_PIXELS:,}-pixel input limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(422, "Unreadable or damaged image.") from exc
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(422, "Image decoding failed.")
    return image


def run(image, method):
    if method not in [*METHODS, *CHECKPOINTS]:
        raise HTTPException(422, "Unknown restoration method.")
    if method in CHECKPOINTS:
        path = OUT / CHECKPOINTS[method]
        if not path.exists():
            raise HTTPException(503, f"Missing trained {method.upper()} checkpoint.")
        stamp = path.stat().st_mtime_ns
        if stamp != model_times.get(method):
            try:
                networks[method] = load_model(method=method)
            except torch.cuda.OutOfMemoryError:
                logging.warning("Loading %s on CPU after CUDA allocation failure.", method.upper())
                networks[method] = load_model("cpu", method)
            except (RuntimeError, ValueError, OSError, EOFError) as exc:
                raise HTTPException(503, f"{method.upper()} checkpoint could not be loaded.") from exc
            model_times[method] = stamp
    start = perf_counter()
    stats = {"device":"cpu"}
    result = restore(image, method, networks.get(method), stats=stats)
    ms = (perf_counter() - start) * 1000
    h, w = image.shape[:2]
    if result.shape != (2*h, 2*w, 3):
        raise RuntimeError("Unexpected reconstruction dimensions")
    ok, data = cv2.imencode(".png", result)
    if not ok:
        raise HTTPException(500, "PNG encoding failed.")
    return memoryview(data), ms, stats


@app.get("/api/health")
def health():
    return {"status": "online", "device": torch.cuda.get_device_name() if DEVICE.type == "cuda" else "CPU",
            "cuda": DEVICE.type == "cuda"}


@app.get("/api/models")
def models():
    return {**dict.fromkeys(METHODS, True), **{k:(OUT/v).is_file() for k,v in CHECKPOINTS.items()}}


@app.post("/api/restore")
def restoration(method: str = "srcnn", file: UploadFile = File(...)):
    with lock:
        image = decode(file)
        data, ms, stats = run(image, method)
        h, w = image.shape[:2]
    return Response(data, media_type="image/png", headers={"X-Inference-Ms": f"{ms:.3f}",
                    "X-Inference-Device":stats["device"], "X-Tile-Size":str(stats.get("tile", 0)),
                    "X-Width":str(w*2), "X-Height":str(h*2),
                    "Content-Disposition":f'attachment; filename="pixelrestore-{method}-2x.png"'})


@app.post("/api/compare")
def comparison(file: UploadFile = File(...)):
    with lock:
        image = decode(file, compare=True)
        outputs = {}
        for method in ["bicubic", "srcnn"]:
            data, ms, _ = run(image, method)
            outputs[method] = {"url":"data:image/png;base64,"+base64.b64encode(data).decode(), "ms": ms}
        del data
    return outputs


@app.get("/api/benchmarks")
def benchmarks():
    if not (OUT/"benchmarks.json").is_file():
        raise HTTPException(503, "Run evaluate.py to generate benchmarks.")
    return json.loads((OUT/"benchmarks.json").read_text())


@app.get("/api/figures/{name}")
def figure(name: str):
    if name not in PUBLIC_FILES or not (OUT/name).exists():
        raise HTTPException(404, "Artifact unavailable.")
    return FileResponse(OUT/name)


if (ROOT / "frontend/dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True), name="studio")

