from __future__ import annotations

import json
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .inference import predict_image
from .model_loader import load_model
from .quality import assess_image_quality
from .xai_advanced import generate_gradcam, generate_gradcam_pp


def _make_synthetic_image(size: int = 512) -> Image.Image:
    """Create a synthetic mucosal-like gradient image for benchmarking without patient data."""
    axis_y = np.linspace(45, 200, size, dtype=np.float32)[:, None]
    axis_x = np.linspace(25, 180, size, dtype=np.float32)[None, :]
    r = np.clip(axis_y + 0.15 * axis_x, 0, 255).astype(np.uint8)
    g = np.clip(0.45 * axis_y + 0.10 * axis_x, 0, 255).astype(np.uint8)
    b = np.clip(0.35 * axis_y + 0.08 * axis_x, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack((r, g, b)), mode="RGB")


def run_benchmark(runs: int = 10, output_json: Path | None = None) -> dict[str, Any]:
    """Benchmark startup, model load, preprocessing, inference, quality, XAI, and ONNX parity."""
    image = _make_synthetic_image(512)
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_path = repo_root / "Models" / "Final_Model" / "resnet18_best.pth"
    onnx_path = repo_root / "Models" / "Final_Model" / "resnet18.onnx"

    tracemalloc.start()
    t0 = time.perf_counter()
    bundle = load_model(device="cpu")
    model_load_ms = (time.perf_counter() - t0) * 1000.0

    # Warm-up
    _ = predict_image(image, bundle, include_diagnostics=True)
    _ = generate_gradcam(image, bundle)

    t_pre, t_inf, t_qual, t_cam, t_campp = [], [], [], [], []
    for _ in range(runs):
        s = time.perf_counter()
        tensor = bundle.transform(image).unsqueeze(0)
        t_pre.append((time.perf_counter() - s) * 1000.0)

        s = time.perf_counter()
        with torch.inference_mode():
            pt_logits = bundle.model(tensor)[0].numpy()
        t_inf.append((time.perf_counter() - s) * 1000.0)

        s = time.perf_counter()
        _ = assess_image_quality(image)
        t_qual.append((time.perf_counter() - s) * 1000.0)

        s = time.perf_counter()
        _ = generate_gradcam(image, bundle)
        t_cam.append((time.perf_counter() - s) * 1000.0)

        s = time.perf_counter()
        _ = generate_gradcam_pp(image, bundle)
        t_campp.append((time.perf_counter() - s) * 1000.0)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    rss_mb = None
    try:
        import psutil

        rss_mb = round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        rss_mb = None

    report: dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "checkpoint": {
            "file": ckpt_path.name,
            "size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 2),
            "sha256": bundle.checkpoint_sha256,
        },
        "pytorch_cpu": {
            "runs": runs,
            "model_load_ms": round(model_load_ms, 2),
            "preprocess_ms_median": round(float(np.median(t_pre)), 2),
            "inference_ms_median": round(float(np.median(t_inf)), 2),
            "quality_gate_ms_median": round(float(np.median(t_qual)), 2),
            "gradcam_ms_median": round(float(np.median(t_cam)), 2),
            "gradcam_pp_ms_median": round(float(np.median(t_campp)), 2),
            "total_pipeline_ms_median": round(
                float(np.median(t_pre) + np.median(t_inf) + np.median(t_qual) + np.median(t_cam)), 2
            ),
            "tracemalloc_peak_mb": round(peak_bytes / (1024 * 1024), 2),
            "process_rss_mb": rss_mb,
            "memory_note": "tracemalloc captures Python allocations only; process_rss_mb captures native PyTorch/ONNX allocations.",
        },
    }

    if onnx_path.exists():
        import onnxruntime as ort

        t0 = time.perf_counter()
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_load_ms = (time.perf_counter() - t0) * 1000.0
        inp_name = session.get_inputs()[0].name
        arr = tensor.numpy().astype(np.float32)
        _ = session.run(None, {inp_name: arr})
        t_ort = []
        for _ in range(runs):
            s = time.perf_counter()
            ort_logits = session.run(None, {inp_name: arr})[0][0]
            t_ort.append((time.perf_counter() - s) * 1000.0)
        max_abs_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        report["onnx_cpu"] = {
            "file": onnx_path.name,
            "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
            "model_load_ms": round(ort_load_ms, 2),
            "inference_ms_median": round(float(np.median(t_ort)), 2),
            "max_logit_abs_diff_vs_pytorch": float(max_abs_diff),
            "speedup_vs_pytorch_inference": round(float(np.median(t_inf) / np.median(t_ort)), 2),
        }

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "Outputs" / "Test_Results" / "benchmark_v2.json"
    print(json.dumps(run_benchmark(runs=10, output_json=out), indent=2))
