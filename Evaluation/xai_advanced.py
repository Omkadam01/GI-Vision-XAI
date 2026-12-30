from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .inference import _open_image
from .model_loader import ModelBundle


def _resize_cam(cam_array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a 2D [0, 1] heatmap to (width, height) using bicubic Pillow resampling."""
    img = Image.fromarray(np.clip(cam_array * 255.0, 0, 255).astype(np.uint8), mode="L")
    resized = img.resize(size, Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _apply_colormap(cam_2d: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """Map a 2D [0, 1] array to an RGB uint8 heatmap without requiring OpenCV."""
    import matplotlib

    cmap = matplotlib.colormaps.get_cmap(colormap)
    rgba = cmap(np.clip(cam_2d, 0.0, 1.0))
    return np.clip(rgba[..., :3] * 255.0, 0, 255).astype(np.uint8)


def render_overlay(
    original: np.ndarray,
    cam_2d: np.ndarray,
    alpha: float = 0.42,
    colormap: str = "jet",
) -> tuple[np.ndarray, np.ndarray]:
    """Blend an RGB image with a normalized 2D heatmap at configurable opacity."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    colored = _apply_colormap(cam_2d, colormap=colormap)
    overlay = np.clip((1.0 - alpha) * original.astype(np.float32) + alpha * colored.astype(np.float32), 0, 255).astype(np.uint8)
    return colored, overlay


def _capture_layer(bundle: ModelBundle, tensor: torch.Tensor, target_class: int | None):
    layer = bundle.model.layer4[-1].conv2
    captured: dict[str, torch.Tensor] = {}
    fwd = layer.register_forward_hook(lambda _m, _i, output: captured.update(activation=output))
    bwd = layer.register_full_backward_hook(lambda _m, _gi, output: captured.update(gradient=output[0]))
    try:
        bundle.model.zero_grad(set_to_none=True)
        logits = bundle.model(tensor)
        class_index = int(logits.argmax(dim=1).item()) if target_class is None else int(target_class)
        logits[0, class_index].backward()
        activation = captured["activation"][0].detach()
        gradient = captured["gradient"][0].detach()
        score = float(logits[0, class_index].detach().item())
    finally:
        fwd.remove()
        bwd.remove()
    return activation, gradient, class_index, score


def generate_gradcam(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    target_class: int | None = None,
    alpha: float = 0.42,
    colormap: str = "jet",
) -> dict[str, Any]:
    """Generate Grad-CAM at ResNet-18 layer4[-1].conv2."""
    opened = _open_image(image)
    tensor = bundle.transform(opened).unsqueeze(0).to(bundle.device)
    activation, gradient, class_index, _ = _capture_layer(bundle, tensor, target_class)

    weights = gradient.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_resized = _resize_cam(cam.cpu().numpy(), opened.size)
    original = np.asarray(opened)
    colored, overlay = render_overlay(original, cam_resized, alpha=alpha, colormap=colormap)

    return {
        "method": "Grad-CAM",
        "original": original,
        "cam": cam_resized,
        "heatmap": colored,
        "overlay": overlay,
        "target_class_index": class_index,
        "target_class": bundle.config["class_names"][class_index],
        "target_layer": bundle.config.get("target_layer", "layer4[-1].conv2"),
    }


def generate_gradcam_pp(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    target_class: int | None = None,
    alpha: float = 0.42,
    colormap: str = "jet",
) -> dict[str, Any]:
    """Generate Grad-CAM++ (Chattopadhay et al., 2018) at ResNet-18 layer4[-1].conv2."""
    opened = _open_image(image)
    tensor = bundle.transform(opened).unsqueeze(0).to(bundle.device)
    activation, gradient, class_index, _ = _capture_layer(bundle, tensor, target_class)

    grad_sq = gradient ** 2
    grad_cu = grad_sq * gradient
    spatial_sum = (activation * grad_cu).sum(dim=(1, 2), keepdim=True)
    denom = 2.0 * grad_sq + spatial_sum
    denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
    alphas = grad_sq / denom
    weights = (alphas * torch.relu(gradient)).sum(dim=(1, 2), keepdim=True)

    cam = torch.relu((weights * activation).sum(dim=0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_resized = _resize_cam(cam.cpu().numpy(), opened.size)
    original = np.asarray(opened)
    colored, overlay = render_overlay(original, cam_resized, alpha=alpha, colormap=colormap)

    return {
        "method": "Grad-CAM++",
        "original": original,
        "cam": cam_resized,
        "heatmap": colored,
        "overlay": overlay,
        "target_class_index": class_index,
        "target_class": bundle.config["class_names"][class_index],
        "target_layer": bundle.config.get("target_layer", "layer4[-1].conv2"),
    }


def generate_occlusion_sensitivity(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    target_class: int | None = None,
    grid_size: int = 7,
    alpha: float = 0.42,
    colormap: str = "jet",
) -> dict[str, Any]:
    """Generate perturbation-based occlusion sensitivity map on a coarse grid."""
    opened = _open_image(image)
    base_tensor = bundle.transform(opened).unsqueeze(0).to(bundle.device)
    with torch.inference_mode():
        base_probs = torch.softmax(bundle.model(base_tensor), dim=1)[0]
        class_index = int(base_probs.argmax().item()) if target_class is None else int(target_class)
        base_score = float(base_probs[class_index].item())

    _, _, h, w = base_tensor.shape
    patch_h = max(1, h // grid_size)
    patch_w = max(1, w // grid_size)
    drops = np.zeros((grid_size, grid_size), dtype=np.float32)

    batch = base_tensor.repeat(grid_size, 1, 1, 1)
    with torch.inference_mode():
        for r in range(grid_size):
            batch.copy_(base_tensor.repeat(grid_size, 1, 1, 1))
            y0, y1 = r * patch_h, min(h, (r + 1) * patch_h)
            for c in range(grid_size):
                x0, x1 = c * patch_w, min(w, (c + 1) * patch_w)
                batch[c, :, y0:y1, x0:x1] = 0.0
            probs = torch.softmax(bundle.model(batch), dim=1)[:, class_index].cpu().numpy()
            drops[r, :] = np.maximum(0.0, base_score - probs)

    drops = drops - drops.min()
    drops = drops / (drops.max() + 1e-8)
    cam_resized = _resize_cam(drops, opened.size)
    original = np.asarray(opened)
    colored, overlay = render_overlay(original, cam_resized, alpha=alpha, colormap=colormap)

    return {
        "method": "Occlusion Sensitivity",
        "original": original,
        "cam": cam_resized,
        "heatmap": colored,
        "overlay": overlay,
        "target_class_index": class_index,
        "target_class": bundle.config["class_names"][class_index],
        "target_layer": f"input ({grid_size}x{grid_size} occlusion)",
    }


def compute_faithfulness_auc(
    image: str | Path | Image.Image,
    bundle: ModelBundle,
    cam_2d: np.ndarray,
    target_class: int,
    steps: int = 8,
) -> dict[str, Any]:
    """Compute Deletion and Insertion faithfulness AUC curves (Petsiuk et al., 2018)."""
    opened = _open_image(image)
    tensor = bundle.transform(opened).to(bundle.device)
    _, h, w = tensor.shape
    cam_model = _resize_cam(cam_2d, (w, h))
    order = np.argsort(-cam_model.reshape(-1))
    total = h * w
    fractions = np.linspace(0.0, 1.0, steps + 1)

    deletion_scores: list[float] = []
    insertion_scores: list[float] = []
    baseline = torch.zeros_like(tensor)

    with torch.inference_mode():
        for frac in fractions:
            k = int(round(frac * total))
            mask = np.zeros(total, dtype=np.float32)
            if k > 0:
                mask[order[:k]] = 1.0
            mask_t = torch.from_numpy(mask.reshape(1, h, w)).to(bundle.device)

            del_img = tensor * (1.0 - mask_t) + baseline * mask_t
            ins_img = baseline * (1.0 - mask_t) + tensor * mask_t

            del_prob = torch.softmax(bundle.model(del_img.unsqueeze(0)), dim=1)[0, target_class].item()
            ins_prob = torch.softmax(bundle.model(ins_img.unsqueeze(0)), dim=1)[0, target_class].item()
            deletion_scores.append(round(float(del_prob), 4))
            insertion_scores.append(round(float(ins_prob), 4))

    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    del_auc = float(trapz(deletion_scores, fractions))
    ins_auc = float(trapz(insertion_scores, fractions))
    return {
        "fractions": [round(float(f), 3) for f in fractions],
        "deletion_scores": deletion_scores,
        "insertion_scores": insertion_scores,
        "deletion_auc": round(del_auc, 4),
        "insertion_auc": round(ins_auc, 4),
        "note": "Lower deletion AUC and higher insertion AUC indicate greater faithfulness to the model.",
    }
