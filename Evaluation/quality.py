from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute Laplacian variance using a vectorized 3x3 finite-difference kernel (no OpenCV required)."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _mucosal_color_ratio(rgb: np.ndarray) -> float:
    """Estimate fraction of non-dark pixels in warm mucosal endoscopy hues (heuristic, not clinical OOD)."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    sat = np.where(maxc > 1e-6, (maxc - minc) / (maxc + 1e-6), 0.0)
    # Exclude very dark endoscope borders and pure specular white highlights
    valid = (maxc > 0.12) & (maxc < 0.98)
    if not np.any(valid):
        return 0.0
    # Warm red/pink/orange/amber endoscopy palette: R dominates G and B with moderate saturation
    warm = valid & (r >= g * 0.95) & (r >= b * 1.05) & (sat > 0.12)
    return float(np.sum(warm) / np.sum(valid))


def assess_image_quality(image: Image.Image) -> dict[str, Any]:
    """Run lightweight, deterministic image-quality checks for GI endoscopy inputs.

    Returns a structured assessment with status in {'pass', 'warning', 'reject'},
    an overall score in [0, 100], individual metrics, and plain-English flags.

    NOTE: The color-domain check is a simple heuristic for obvious non-endoscopy
    inputs (e.g., grayscale scans, solid frames, neon UI screenshots) and is NOT
    a clinically validated out-of-distribution detector.
    """
    rgb_img = image.convert("RGB")
    width, height = rgb_img.size
    # Resize to a standard analysis resolution so blur/laplacian scores are comparable
    analysis = rgb_img.resize((256, 256), Image.Resampling.BILINEAR)
    rgb = np.asarray(analysis, dtype=np.float32)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    mean_luminance = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    dark_fraction = float(np.mean(gray < 15.0))
    bright_fraction = float(np.mean(gray > 245.0))
    blur_score = _laplacian_variance(gray)
    saturation_mean = float(
        np.mean(
            (np.max(rgb, axis=2) - np.min(rgb, axis=2))
            / (np.max(rgb, axis=2) + 1e-6)
        )
    )
    mucosal_ratio = _mucosal_color_ratio(rgb)

    flags: list[str] = []
    penalties = 0.0
    reject = False

    if min(width, height) < 32:
        flags.append(f"Resolution too low ({width}×{height} px; minimum 32×32 px).")
        reject = True
        penalties += 60.0
    elif min(width, height) < 128:
        flags.append(f"Low resolution ({width}×{height} px); upsampling may degrade visual detail.")
        penalties += 20.0

    # Near-uniform / blank / completely dark or saturated frames
    if contrast_std < 6.0:
        flags.append("Image is nearly uniform or blank (extremely low contrast).")
        reject = True
        penalties += 55.0
    elif contrast_std < 18.0:
        flags.append("Low contrast detected; subtle mucosal patterns may be obscured.")
        penalties += 18.0

    if dark_fraction > 0.90 or mean_luminance < 18.0:
        flags.append("Image is excessively dark or mostly black frame.")
        reject = True
        penalties += 50.0
    elif dark_fraction > 0.65 or mean_luminance < 45.0:
        flags.append("Underexposed image (large dark region).")
        penalties += 16.0

    if bright_fraction > 0.85 or mean_luminance > 235.0:
        flags.append("Image is excessively bright / washed out.")
        reject = True
        penalties += 50.0
    elif bright_fraction > 0.35 or mean_luminance > 205.0:
        flags.append("Overexposed highlights detected.")
        penalties += 14.0

    if blur_score < 20.0:
        flags.append("Severe blur or motion degradation detected.")
        penalties += 28.0
    elif blur_score < 60.0:
        flags.append("Moderate softness/blur detected.")
        penalties += 12.0

    if saturation_mean < 0.06:
        flags.append("Image appears grayscale or desaturated; possible non-endoscopy input.")
        penalties += 22.0
    elif mucosal_ratio < 0.12:
        flags.append(
            "Low warm mucosal color ratio; verify that the input is a valid GI endoscopy image."
        )
        penalties += 18.0

    overall_score = float(np.clip(100.0 - penalties, 0.0, 100.0))
    if reject or overall_score < 35.0:
        status = "reject"
    elif flags or overall_score < 75.0:
        status = "warning"
    else:
        status = "pass"

    return {
        "status": status,
        "overall_score": round(overall_score, 1),
        "flags": flags,
        "metrics": {
            "width": int(width),
            "height": int(height),
            "mean_luminance": round(mean_luminance, 2),
            "contrast_std": round(contrast_std, 2),
            "dark_fraction": round(dark_fraction, 4),
            "bright_fraction": round(bright_fraction, 4),
            "blur_laplacian_var": round(blur_score, 2),
            "mean_saturation": round(saturation_mean, 4),
            "mucosal_color_ratio": round(mucosal_ratio, 4),
        },
        "disclaimer": (
            "Heuristic image-quality gate only; not a clinically validated "
            "out-of-distribution detector."
        ),
    }
