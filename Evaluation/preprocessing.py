from __future__ import annotations

import numpy as np
import torch
from PIL import Image


def build_inference_transform(image_size: int, mean: list[float], std: list[float]):
    """Return the exact deterministic preprocessing used for evaluation."""
    mean_tensor = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_tensor = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def transform(image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
        array = np.asarray(rgb, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return (tensor - mean_tensor) / std_tensor

    return transform


def validate_image(image: Image.Image, minimum_size: int = 32) -> None:
    if image is None or image.width <= 0 or image.height <= 0:
        raise ValueError("Please upload a valid gastrointestinal endoscopy image.")
    if min(image.size) < minimum_size:
        raise ValueError(f"The image is too small. Minimum supported dimension is {minimum_size} pixels.")
