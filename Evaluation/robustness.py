from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from .inference import predict_image
from .model_loader import ModelBundle


def apply_synthetic_corruptions(image: Image.Image) -> dict[str, Image.Image]:
    """Generate controlled synthetic image corruptions for robustness stress-testing.

    NOTE: Synthetic corruptions test numerical/visual sensitivity only and are NOT
    a substitute for real-world clinical robustness or multi-device validation.
    """
    rgb = image.convert("RGB")
    corruptions: dict[str, Image.Image] = {
        "clean": rgb,
        "gaussian_blur_r2": rgb.filter(ImageFilter.GaussianBlur(radius=2.0)),
        "gaussian_blur_r4": rgb.filter(ImageFilter.GaussianBlur(radius=4.0)),
        "darken_50pct": ImageEnhance.Brightness(rgb).enhance(0.5),
        "brighten_140pct": ImageEnhance.Brightness(rgb).enhance(1.4),
        "low_contrast_50pct": ImageEnhance.Contrast(rgb).enhance(0.5),
    }

    # JPEG compression artifact (quality=15)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=15)
    buf.seek(0)
    corruptions["jpeg_q15"] = Image.open(buf).convert("RGB")

    # Additive Gaussian noise (deterministic seed)
    rng = np.random.default_rng(42)
    arr = np.asarray(rgb, dtype=np.float32)
    noisy = np.clip(arr + rng.normal(0.0, 12.0, size=arr.shape), 0, 255).astype(np.uint8)
    corruptions["gaussian_noise_s12"] = Image.fromarray(noisy, mode="RGB")

    # Center occlusion (15% square)
    occ = arr.astype(np.uint8).copy()
    h, w, _ = occ.shape
    dy, dx = int(h * 0.075), int(w * 0.075)
    cy, cx = h // 2, w // 2
    occ[cy - dy : cy + dy, cx - dx : cx + dx, :] = 0
    corruptions["center_occlusion"] = Image.fromarray(occ, mode="RGB")

    return corruptions


def evaluate_robustness_single(
    image: Image.Image, bundle: ModelBundle, temperature: float = 1.0
) -> dict[str, Any]:
    """Run prediction & quality gating across synthetic corruptions of one image."""
    variants = apply_synthetic_corruptions(image)
    clean_pred = predict_image(variants["clean"], bundle, temperature=temperature, include_diagnostics=True)
    base_class = clean_pred["predicted_class"]
    base_conf = clean_pred["confidence"]
    base_ent = clean_pred["uncertainty"]["normalized_entropy"]

    rows = []
    consistent_count = 0
    for name, img in variants.items():
        pred = predict_image(img, bundle, temperature=temperature, include_diagnostics=True)
        matches = pred["predicted_class"] == base_class
        if matches:
            consistent_count += 1
        rows.append({
            "corruption": name,
            "predicted_class": pred["predicted_class"],
            "matches_clean": matches,
            "confidence": round(pred["confidence"], 4),
            "confidence_delta": round(pred["confidence"] - base_conf, 4),
            "normalized_entropy": pred["uncertainty"]["normalized_entropy"],
            "entropy_delta": round(pred["uncertainty"]["normalized_entropy"] - base_ent, 4),
            "quality_status": pred["quality"]["status"],
            "quality_score": pred["quality"]["overall_score"],
            "decision_status": pred["uncertainty"]["decision_status"],
        })

    return {
        "clean_class": base_class,
        "consistency_rate": round(consistent_count / len(variants), 4),
        "variants": rows,
        "disclaimer": (
            "Synthetic perturbation stress-test only; does not represent validated "
            "clinical or multi-device robustness."
        ),
    }
