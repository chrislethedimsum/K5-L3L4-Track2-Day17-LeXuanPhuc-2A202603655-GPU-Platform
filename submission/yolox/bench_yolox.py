"""Bonus S1: YOLOX-tiny reproducible setup, optimisation, bottleneck breakdown & ONNX Runtime GPU."""
from __future__ import annotations

import os
import platform
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lab.common import DATA, RESULTS, fingerprint, write_json

YOLOX_REPO = "https://github.com/Megvii-BaseDetection/YOLOX.git"
YOLOX_TAG = "0.3.0"
WEIGHTS_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth"
INPUT_SIZE = (416, 416)


def ensure_assets() -> tuple[Path, Path, Path]:
    ydir = DATA / "yolox"
    ydir.mkdir(parents=True, exist_ok=True)
    repo_dir = ydir / "YOLOX"
    if not repo_dir.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", YOLOX_TAG, YOLOX_REPO, str(repo_dir)],
            check=True,
        )
    weights = ydir / "yolox_tiny.pth"
    if not weights.exists():
        urllib.request.urlretrieve(WEIGHTS_URL, weights)
    img_path = repo_dir / "assets" / "dog.jpg"
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    return repo_dir, weights, img_path


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _bench_pytorch(model, x: torch.Tensor, device: torch.device, warmup: int = 10, iters: int = 50) -> dict:
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        _sync(device)
        lat_ms = []
        for _ in range(iters):
            _sync(device)
            t0 = time.perf_counter()
            _ = model(x)
            _sync(device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_ms.sort()
    bs = x.shape[0]
    med_ms = statistics.median(lat_ms)
    p95_ms = lat_ms[int(0.95 * (len(lat_ms) - 1))]
    return {
        "batch": bs,
        "median_ms": med_ms,
        "p95_ms": p95_ms,
        "img_s": bs / (med_ms / 1000.0),
    }


def main() -> None:
    repo_dir, weights_path, img_path = ensure_assets()

    from yolox.data.data_augment import ValTransform
    from yolox.data.datasets import COCO_CLASSES
    from yolox.exp import get_exp
    from yolox.utils import postprocess

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp = get_exp(None, "yolox-tiny")
    exp.test_conf = 0.25
    exp.nmsthre = 0.45
    exp.test_size = INPUT_SIZE

    def load_fresh():
        m = get_exp(None, "yolox-tiny").get_model()
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model"])
        return m.eval()

    raw_img = cv2.imread(str(img_path))
    preproc = ValTransform(legacy=False)

    # Verify detection on dog.jpg
    img_chw, ratio = preproc(raw_img, None, INPUT_SIZE)
    x_verify = torch.from_numpy(img_chw).unsqueeze(0).float().to(device)
    model = load_fresh().to(device)
    with torch.no_grad():
        out_pt_b1 = model(x_verify)
        det = postprocess(out_pt_b1, exp.num_classes, exp.test_conf, exp.nmsthre, class_agnostic=True)[0]
    detections = []
    if det is not None:
        for row in det.cpu().numpy():
            x1, y1, x2, y2, obj_conf, cls_conf, cls_id = row
            detections.append({
                "class": COCO_CLASSES[int(cls_id)],
                "score": round(float(obj_conf * cls_conf), 4),
                "bbox_416": [round(float(v), 1) for v in (x1, y1, x2, y2)],
            })
    print("Verified detections on dog.jpg:", detections)

    # Warmed PyTorch benchmarks (matching bench.py sync + warmup + median/p95 style)
    variants = {}
    variants["pytorch_fp32_b1"] = _bench_pytorch(model, x_verify, device)

    x_b16_fp32 = torch.from_numpy(np.repeat(img_chw[None, ...], 16, axis=0)).float().to(device)
    variants["pytorch_fp32_b16"] = _bench_pytorch(model, x_b16_fp32, device)

    if device.type == "cuda":
        model_fp16 = load_fresh().to(device).half()
        x_b16_fp16 = x_b16_fp32.half()
        variants["pytorch_fp16_b16"] = _bench_pytorch(model_fp16, x_b16_fp16, device)

        torch.backends.cudnn.benchmark = True
        model_cl = load_fresh().to(device=device, dtype=torch.float16, memory_format=torch.channels_last)
        x_b16_cl = x_b16_fp16.to(memory_format=torch.channels_last)
        variants["pytorch_fp16_cl_b16"] = _bench_pytorch(model_cl, x_b16_cl, device)

        # Stage breakdown (CPU preproc vs H2D vs GPU forward vs CPU NMS) for batch=16
        model_cl_ref = model_cl
        pre_ms, h2d_ms, fwd_ms, nms_ms = [], [], [], []
        raw_batch = [raw_img] * 16
        with torch.no_grad():
            for i in range(35):
                t0 = time.perf_counter()
                arr = np.stack([preproc(im, None, INPUT_SIZE)[0] for im in raw_batch], axis=0)
                t1 = time.perf_counter()
                xt = torch.from_numpy(arr).to(device=device, dtype=torch.float16).to(memory_format=torch.channels_last)
                _sync(device)
                t2 = time.perf_counter()
                outs = model_cl_ref(xt)
                _sync(device)
                t3 = time.perf_counter()
                _ = postprocess(outs.float().cpu(), exp.num_classes, exp.test_conf, exp.nmsthre, class_agnostic=True)
                t4 = time.perf_counter()
                if i >= 5:
                    pre_ms.append((t1 - t0) * 1000.0)
                    h2d_ms.append((t2 - t1) * 1000.0)
                    fwd_ms.append((t3 - t2) * 1000.0)
                    nms_ms.append((t4 - t3) * 1000.0)
        breakdown_b16 = {
            "cpu_preproc_ms": statistics.median(pre_ms),
            "h2d_ms": statistics.median(h2d_ms),
            "gpu_forward_ms": statistics.median(fwd_ms),
            "cpu_postproc_nms_ms": statistics.median(nms_ms),
        }
    else:
        breakdown_b16 = {}

    # Export ONNX (use dynamo=False so legacy YOLOX ops export cleanly on PyTorch 2.14)
    import onnx
    import onnxruntime as ort

    onnx_path = DATA / "yolox" / "yolox_tiny.onnx"
    model_cpu = load_fresh().cpu()
    model_cpu.head.decode_in_inference = True
    dummy = torch.from_numpy(img_chw).unsqueeze(0).float()
    export_kwargs = dict(
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
        opset_version=17,
    )
    try:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active_providers = sess.get_providers()

    with torch.no_grad():
        pt_cpu_ref = model_cpu(dummy).numpy()
    inp_b1 = img_chw[None, ...].astype(np.float32)
    ort_out_b1 = sess.run(["output"], {"images": inp_b1})[0]
    diff = np.abs(pt_cpu_ref - ort_out_b1)

    det_ort = postprocess(torch.from_numpy(ort_out_b1), exp.num_classes, exp.test_conf, exp.nmsthre, class_agnostic=True)[0]
    ort_detections = []
    if det_ort is not None:
        for row in det_ort.numpy():
            x1, y1, x2, y2, obj_conf, cls_conf, cls_id = row
            ort_detections.append({
                "class": COCO_CLASSES[int(cls_id)],
                "score": round(float(obj_conf * cls_conf), 4),
                "bbox_416": [round(float(v), 1) for v in (x1, y1, x2, y2)],
            })

    def _bench_ort(inp: np.ndarray, warmup: int = 10, iters: int = 50) -> dict:
        for _ in range(warmup):
            sess.run(["output"], {"images": inp})
        lat_ms = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sess.run(["output"], {"images": inp})
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        lat_ms.sort()
        med_ms = statistics.median(lat_ms)
        return {
            "batch": int(inp.shape[0]),
            "median_ms": med_ms,
            "p95_ms": lat_ms[int(0.95 * (len(lat_ms) - 1))],
            "img_s": int(inp.shape[0]) / (med_ms / 1000.0),
        }

    ort_bench = {
        "ort_fp32_b1": _bench_ort(inp_b1),
        "ort_fp32_b16": _bench_ort(np.repeat(inp_b1, 16, axis=0)),
    }

    out = {
        "fingerprint": fingerprint(),
        "packages": {
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "cv2": cv2.__version__,
        },
        "yolox_tag": YOLOX_TAG,
        "weights_url": WEIGHTS_URL,
        "detections_pytorch": detections,
        "detections_ort": ort_detections,
        "pytorch_variants": variants,
        "breakdown_fp16_cl_b16": breakdown_b16,
        "onnx": {
            "providers_requested": providers,
            "providers_active": active_providers,
            "onnx_mb": round(onnx_path.stat().st_size / 1e6, 2),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "bench": ort_bench,
        },
    }
    write_json(RESULTS / "bonus" / "yolox.json", out)
    print("Saved results/bonus/yolox.json")
    for k, v in variants.items():
        print(f"  {k:20s}: {v['img_s']:7.1f} img/s  median={v['median_ms']:6.2f} ms  p95={v['p95_ms']:6.2f} ms")
    print("  breakdown b16 (ms):", {k: round(v, 2) for k, v in breakdown_b16.items()})
    print("  ORT active providers:", active_providers, f"max_abs_diff={diff.max():.2e}")
    for k, v in ort_bench.items():
        print(f"  {k:20s}: {v['img_s']:7.1f} img/s  median={v['median_ms']:6.2f} ms  p95={v['p95_ms']:6.2f} ms")


if __name__ == "__main__":
    main()
