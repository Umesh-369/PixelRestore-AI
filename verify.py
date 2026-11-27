"""Check the submitted experiment and API without opening a network socket."""
import csv
import hashlib
import io
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
import core
from fastapi.testclient import TestClient
from PIL import Image

import app
from core import OUT

client = TestClient(app.app)


class Verification(unittest.TestCase):
    def test_experiment(self):
        split = json.loads((OUT / "split.json").read_text())
        ids = [set(map(lambda p:p.split("/")[-1], group)) for group in split.values()]
        self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))
        report = client.get("/api/benchmarks").json()
        with (OUT / "benchmarks.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), sum(report["counts"][d]*len(methods)
                                       for d, methods in report["summary"].items()))
        for dataset, scores in report["summary"].items():
            for method, metrics in scores.items():
                group = [r for r in rows if r["dataset"] == dataset and r["method"] == method]
                self.assertEqual(len(group), report["counts"][dataset])
                for name, value in metrics.items():
                    self.assertAlmostEqual(value, np.mean([float(r[name]) for r in group]))
        self.assertEqual(report["best_epoch"], min(report["history"], key=lambda r:r["validation"])["epoch"])
        for method, info in report.get("models", {}).items():
            path = OUT / app.CHECKPOINTS[method]
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), info["sha256"])
        for dataset in report.get("examples", {}):
            ref = cv2.imread(str(OUT/f"{dataset}-reference.png"))
            for method in ("bicubic", *report.get("models", {})):
                pred = cv2.imread(str(OUT/f"{dataset}-{method}.png"))
                error = cv2.absdiff(core.luminance(ref), core.luminance(pred)).astype(np.uint16)
                expected = cv2.applyColorMap(np.minimum(error*16,255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                url = f"/api/figures/{dataset}-{method}-error.png"
                heat = cv2.imdecode(np.frombuffer(client.get(url).content,np.uint8), cv2.IMREAD_COLOR)
                np.testing.assert_array_equal(heat, expected)

    def test_restoration(self):
        image = cv2.imread(str(OUT / "sample.png"))[:95, :153]
        file = {"file": ("source.jpg", cv2.imencode(".jpg", image)[1].tobytes(), "image/jpeg")}
        self.assertEqual(client.get("/api/health").status_code, 200)
        outputs = {}
        for method, available in client.get("/api/models").json().items():
            if method == "fsrcnn" and not available:
                continue
            self.assertTrue(available)
            response = client.post("/api/restore", params={"method":method}, files=file)
            self.assertEqual(response.status_code, 200)
            self.assertGreater(float(response.headers["X-Inference-Ms"]), 0)
            self.assertEqual(Image.open(io.BytesIO(response.content)).size, (306, 190))
            outputs[method] = response.content
        self.assertNotEqual(outputs["bicubic"], outputs["srcnn"])
        self.assertEqual(set(client.post("/api/compare", files=file).json()), {"bicubic", "srcnn"})
        self.assertEqual(client.post("/api/restore?method=unknown", files=file).status_code, 422)
        with patch.object(app, "OUT", OUT / "missing"):
            self.assertEqual(client.post("/api/restore", files=file).status_code, 503)

    def test_limits(self):
        limits = client.get("/api/limits").json()
        self.assertEqual(limits["max_bytes"], 25*1024**2)
        self.assertEqual(limits["max_side"], 8192)
        jpeg = cv2.imencode(".jpg", np.zeros((1,8192,3),np.uint8))[1].tobytes()
        for extra, status in [(0,200),(1,413)]:
            upload = jpeg.ljust(limits["max_bytes"]+extra, b"\0")
            response = client.post("/api/restore?method=nearest",files={"file":("wide.jpg", upload)})
            self.assertEqual(response.status_code, status)
            if status == 200:
                self.assertEqual(Image.open(io.BytesIO(response.content)).size, (16384,2))
        with patch.object(app, "MAX_PIXELS", 24_000_000):
            app.preflight(6000, 4000, False)
            with self.assertRaisesRegex(app.HTTPException, "24,004,000 pixels"):
                app.preflight(6001, 4000, False)
        with patch.object(app.psutil, "virtual_memory") as memory:
            memory.return_value.available = 16*1024**2
            with self.assertRaisesRegex(app.HTTPException, "working RAM"):
                app.preflight(6000, 4000, False)

    @torch.inference_mode()
    def test_tile_boundaries(self):
        # Nonperiodic texture, odd dimensions, partial tiles, real image borders.
        lr = np.random.default_rng(7).integers(0, 256, (307, 389, 3), np.uint8)
        for device in dict.fromkeys(["cpu", core.DEVICE.type]):
            model = core.load_model(device)
            color = cv2.cvtColor(core.upscale(lr, "bicubic"), cv2.COLOR_BGR2YCrCb)
            y = torch.tensor(color[:,:,0].copy(), device=device).float()/255
            pred = model(y[None,None])[0,0].clamp(0,1).mul(255).round().byte()
            color[:,:,0] = pred.cpu().numpy()
            ref = cv2.cvtColor(color, cv2.COLOR_YCrCb2BGR)
            for size in (256,512):
                tiled = core.restore(lr, "srcnn", model, tile_size=size)
                diff = cv2.absdiff(tiled, ref)
                seam = np.zeros(diff.shape[:2], dtype=bool)
                for i in range(size, len(diff), size):
                    seam[i-2:i+2] = True
                for i in range(size, diff.shape[1], size):
                    seam[:,i-2:i+2] = True
                print(f"{device} {size}px max error {diff.max()}, seam max {diff[seam].max()}, "
                      f"seam mean {diff[seam].mean():.6f}")
                self.assertLessEqual(diff.max(), 2)
                self.assertLess(diff[seam].mean(), .005)

    @torch.inference_mode()
    def test_fsrcnn_tiles(self):
        if not (OUT/"fsrcnn/best.pt").is_file():
            self.skipTest("Optional FSRCNN checkpoint unavailable")
        model = core.load_model(method="fsrcnn")
        lr = cv2.imread(str(OUT/"sample.png"))[:233,:321]
        y = torch.from_numpy(core.luminance(lr).copy()).to(core.DEVICE).float()/255
        pred = model(y[None,None])[0,0].clamp(0,1).mul(255).round().byte().cpu().numpy()
        color = cv2.cvtColor(core.upscale(lr,"bicubic"),cv2.COLOR_BGR2YCrCb)
        color[:,:,0] = pred
        ref = cv2.cvtColor(color,cv2.COLOR_YCrCb2BGR)
        for size in (256,512):
            diff = cv2.absdiff(ref,core.restore(lr,"fsrcnn",model,size))
            self.assertLessEqual(diff.max(),2)
            self.assertLess(diff.mean(),.005)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_oom_recovery(self):
        model = core.load_model()
        lr = cv2.imread(str(OUT/"sample.png"))[:63,:73]
        original = core._reconstruct
        for recover in (256,0):
            calls = []
            def simulate(image, output, network, size):
                device = next(network.parameters()).device.type
                calls.append((device,size))
                if device == "cuda" and size > recover:
                    raise torch.cuda.OutOfMemoryError("simulated allocation failure")
                return original(image,output,network,size)
            with patch.object(core,"_reconstruct",side_effect=simulate):
                stats = {}
                output = core.restore(lr,"srcnn",model,512,stats)
            self.assertEqual(stats["device"], "cuda" if recover else "cpu")
            expected_calls = [("cuda",512),("cuda",256)]
            if not recover:
                expected_calls += [("cuda",128),("cuda",64),("cpu",128)]
            self.assertEqual(calls,expected_calls)
            same_model = core.load_model(stats["device"])
            np.testing.assert_array_equal(output,core.restore(lr,"srcnn",same_model))

    def test_invalid_images(self):
        self.assertEqual(client.post("/api/restore", files={"file":("bad.png", b"invalid")}).status_code, 422)
        for fmt, size, status in [("GIF",(20,20),415), ("PNG",(8193,1),413)]:
            stream = io.BytesIO()
            Image.new("RGB",size).save(stream, fmt)
            self.assertEqual(client.post("/api/restore",files={"file":("upload",stream.getvalue())}).status_code, status)


if __name__ == "__main__":
    unittest.main()

