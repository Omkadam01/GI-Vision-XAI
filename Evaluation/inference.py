from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .model_loader import ModelBundle
from .preprocessing import validate_image
from .quality import assess_image_quality
from .uncertainty import analyze_uncertainty, softmax_np


def _open_image(image: str | Path | Image.Image) -> Image.Image:
    try:
        opened = image.copy() if isinstance(image, Image.Image) else Image.open(image)
        opened.load()
        opened = opened.convert("RGB")
        validate_image(opened)
        return opened
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Please upload a valid gastrointestinal endoscopy image.") from exc


def predict_image(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    temperature: float = 1.0,
    include_diagnostics: bool = True,
) -> dict[str, Any]:
    opened = _open_image(image)
    tensor = bundle.transform(opened).unsqueeze(0).to(bundle.device)
    with torch.inference_mode():
        logits = bundle.model(tensor)[0].cpu().numpy()

    probabilities = softmax_np(logits, temperature=temperature)
    index = int(np.argmax(probabilities))
    names = bundle.config["class_names"]
    calibrated = abs(float(temperature) - 1.0) > 1e-6

    result: dict[str, Any] = {
        "predicted_class": names[index],
        "predicted_index": index,
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(value) for name, value in zip(names, probabilities)},
        "logits": [float(v) for v in logits],
        "model_name": bundle.config["model_name"],
        "model_version": bundle.config["version"],
        "confidence_type": "temperature_scaled" if calibrated else "raw_softmax",
        "image": opened,
    }

    if include_diagnostics:
        quality = assess_image_quality(opened)
        uncertainty = analyze_uncertainty(
            probabilities,
            quality_status=quality["status"],
            temperature=temperature,
        )
        result["quality"] = quality
        result["uncertainty"] = uncertainty

    return result
