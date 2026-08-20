from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .model_loader import ModelBundle
from .preprocessing import validate_image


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


def predict_image(image: str | Path | Image.Image, bundle: ModelBundle) -> dict[str, Any]:
    opened = _open_image(image)
    tensor = bundle.transform(opened).unsqueeze(0).to(bundle.device)
    with torch.inference_mode():
        probabilities = torch.softmax(bundle.model(tensor), dim=1)[0].cpu().numpy()
    index = int(probabilities.argmax())
    names = bundle.config["class_names"]
    return {
        "predicted_class": names[index],
        "predicted_index": index,
        "confidence": float(probabilities[index]),
        "probabilities": {name: float(value) for name, value in zip(names, probabilities)},
        "model_name": bundle.config["model_name"],
        "model_version": bundle.config["version"],
        "confidence_type": "raw_softmax",
        "image": opened,
    }
