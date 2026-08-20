from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

from .inference import _open_image
from .model_loader import ModelBundle


def generate_gradcam(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    target_class: int | None = None,
) -> dict[str, Any]:
    """Generate Grad-CAM at model.layer4[-1].conv2 without altering model weights."""
    opened = _open_image(image)
    tensor = bundle.transform(opened).unsqueeze(0).to(bundle.device)
    layer = bundle.model.layer4[-1].conv2
    captured: dict[str, torch.Tensor] = {}

    forward_hook = layer.register_forward_hook(lambda _m, _i, output: captured.update(activation=output))
    backward_hook = layer.register_full_backward_hook(
        lambda _m, _gi, output: captured.update(gradient=output[0])
    )
    try:
        bundle.model.zero_grad(set_to_none=True)
        logits = bundle.model(tensor)
        class_index = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
        logits[0, class_index].backward()
        activation = captured["activation"][0]
        gradient = captured["gradient"][0]
        weights = gradient.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam_array = cam.detach().cpu().numpy()
    finally:
        forward_hook.remove()
        backward_hook.remove()

    original = np.asarray(opened)
    resized = cv2.resize(cam_array, opened.size, interpolation=cv2.INTER_CUBIC)
    colored = cv2.applyColorMap(np.uint8(255 * resized), cv2.COLORMAP_JET)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    overlay = np.clip(0.58 * original + 0.42 * colored, 0, 255).astype(np.uint8)
    return {
        "original": original,
        "heatmap": colored,
        "overlay": overlay,
        "target_class_index": class_index,
        "target_class": bundle.config["class_names"][class_index],
    }
