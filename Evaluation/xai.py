from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image

from .model_loader import ModelBundle
from .xai_advanced import generate_gradcam as _generate_gradcam


def generate_gradcam(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    target_class: int | None = None,
    alpha: float = 0.42,
    colormap: str = "jet",
) -> dict[str, Any]:
    """Generate Grad-CAM at model.layer4[-1].conv2 without altering model weights."""
    return _generate_gradcam(image, bundle, target_class=target_class, alpha=alpha, colormap=colormap)
