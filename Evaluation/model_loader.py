from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .preprocessing import build_inference_transform

VERIFIED_BASELINE_SHA256 = "A2E7F15294537BD5463A7DD457AB297242EAD5BCD1867A6DD8454B9851299733"


class ModelLoadError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelBundle:
    model: torch.nn.Module
    config: dict
    transform: object
    device: torch.device
    model_dir: Path
    checkpoint_sha256: str = ""


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_checkpoint_sha256(checkpoint_path: Path, expected: str | None = None) -> str:
    actual = compute_sha256(checkpoint_path)
    if expected and actual != expected.upper():
        raise ModelLoadError(
            f"Checkpoint integrity verification failed for {checkpoint_path.name}: "
            f"expected {expected.upper()}, got {actual}."
        )
    return actual


def _conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = _conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _ResNet18(nn.Module):
    """Torchvision-compatible ResNet-18 used to load the unchanged checkpoint."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, channels: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        layers = [_BasicBlock(self.inplanes, channels, stride, downsample)]
        self.inplanes = channels
        layers.extend(_BasicBlock(self.inplanes, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def load_model(
    model_dir: str | Path | None = None,
    device: str | None = None,
    verify_checksum: bool = True,
) -> ModelBundle:
    model_dir = (
        Path(model_dir)
        if model_dir
        else Path(__file__).resolve().parents[1] / "Models" / "Final_Model"
    )
    config_path = model_dir / "model_config.json"
    if not config_path.exists():
        raise ModelLoadError("AI model configuration could not be loaded. Please verify the model files.")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelLoadError("AI model configuration is invalid. Please verify the model files.") from exc

    checkpoint_path = model_dir / config["checkpoint"]
    if not checkpoint_path.exists():
        raise ModelLoadError(
            f"AI model could not be loaded. Place {config['checkpoint']} in {model_dir}."
        )

    expected_sha = config.get("checkpoint_sha256") or (
        VERIFIED_BASELINE_SHA256 if checkpoint_path.name == "resnet18_best.pth" else None
    )
    safetensors_path = model_dir / "resnet18_best.safetensors"
    sha256 = verify_checkpoint_sha256(checkpoint_path, expected_sha if verify_checksum else None)

    selected = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        # Prefer safe zero-pickle safetensors format when present.
        state = None
        if safetensors_path.exists():
            try:
                from safetensors.torch import load_file as load_safetensors

                state = load_safetensors(str(safetensors_path), device=str(selected))
            except Exception:
                state = None

        if state is None:
            # Next prefer PyTorch weights_only=True; permit legacy unpickling ONLY
            # after SHA-256 verification against the pinned baseline digest.
            try:
                checkpoint = torch.load(checkpoint_path, map_location=selected, weights_only=True)
            except Exception:
                if not verify_checksum or not expected_sha:
                    raise ModelLoadError(
                        "Refusing unsafe pickle deserialization for an unverified checkpoint."
                    )
                checkpoint = torch.load(checkpoint_path, map_location=selected, weights_only=False)
            state = checkpoint.get("model_state_dict", checkpoint)
        model = _ResNet18(int(config["num_classes"]))
        model.load_state_dict(state, strict=True)
        model.to(selected).eval()
        with torch.inference_mode():
            probe = model(
                torch.zeros(1, 3, config["image_size"], config["image_size"], device=selected)
            )
        if tuple(probe.shape) != (1, config["num_classes"]):
            raise ValueError("Unexpected model output shape")
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError("AI model could not be loaded. Please verify the model files.") from exc

    transform = build_inference_transform(
        config["image_size"], config["normalization"]["mean"], config["normalization"]["std"]
    )
    return ModelBundle(model, config, transform, selected, model_dir, sha256)
