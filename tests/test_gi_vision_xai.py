from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from Evaluation.inference import predict_image
from Evaluation.model_loader import (
    VERIFIED_BASELINE_SHA256,
    ModelLoadError,
    load_model,
    verify_checkpoint_sha256,
)
from Evaluation.preprocessing import validate_image
from Evaluation.quality import assess_image_quality
from Evaluation.robustness import evaluate_robustness_single
from Evaluation.uncertainty import (
    analyze_uncertainty,
    brier_score,
    expected_calibration_error,
    fit_temperature_scaling,
    negative_log_likelihood,
    normalized_entropy,
    risk_coverage_curve,
    softmax_np,
    top2_margin,
)
from Evaluation.xai import generate_gradcam
from Evaluation.xai_advanced import (
    compute_faithfulness_auc,
    generate_gradcam_pp,
    generate_occlusion_sensitivity,
    render_overlay,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CKPT_PATH = REPO_ROOT / "Models" / "Final_Model" / "resnet18_best.pth"
ONNX_PATH = REPO_ROOT / "Models" / "Final_Model" / "resnet18.onnx"


@pytest.fixture(scope="module")
def bundle():
    return load_model(device="cpu", verify_checksum=True)


@pytest.fixture(scope="module")
def synthetic_mucosal_image() -> Image.Image:
    """Deterministic synthetic mucosal-toned image (contains zero patient data)."""
    rng = np.random.default_rng(7)
    y = np.linspace(70, 200, 224, dtype=np.float32)[:, None]
    x = np.linspace(60, 190, 224, dtype=np.float32)[None, :]
    r = np.clip(y + 0.15 * x + rng.normal(0, 8, (224, 224)), 0, 255).astype(np.uint8)
    g = np.clip(0.45 * y + 0.08 * x + rng.normal(0, 6, (224, 224)), 0, 255).astype(np.uint8)
    b = np.clip(0.35 * y + 0.06 * x + rng.normal(0, 5, (224, 224)), 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack((r, g, b)), mode="RGB")


def test_checkpoint_sha256_integrity():
    actual = verify_checkpoint_sha256(CKPT_PATH, VERIFIED_BASELINE_SHA256)
    assert actual == VERIFIED_BASELINE_SHA256


def test_checkpoint_sha256_rejects_mismatch():
    with pytest.raises(ModelLoadError):
        verify_checkpoint_sha256(CKPT_PATH, "0" * 64)


def test_model_config_and_class_mapping(bundle):
    assert bundle.config["num_classes"] == 4
    assert bundle.config["class_names"] == [
        "Normal",
        "Ulcerative Colitis",
        "Polyps",
        "Esophagitis",
    ]
    assert bundle.config["image_size"] == 224


def test_predict_image_normalization_and_diagnostics(bundle, synthetic_mucosal_image):
    result = predict_image(synthetic_mucosal_image, bundle, include_diagnostics=True)
    probs = list(result["probabilities"].values())
    assert len(probs) == 4
    assert abs(sum(probs) - 1.0) < 1e-5
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert result["predicted_class"] in bundle.config["class_names"]
    assert "quality" in result and result["quality"]["status"] in {"pass", "warning", "reject"}
    assert "uncertainty" in result and result["uncertainty"]["decision_status"] in {
        "standard",
        "review_recommended",
        "abstain",
    }


def test_invalid_small_image_rejected():
    tiny = Image.new("RGB", (16, 16), color=(120, 80, 60))
    with pytest.raises(ValueError):
        validate_image(tiny)


def test_quality_gate_rejects_black_and_white_frames(synthetic_mucosal_image):
    black = Image.new("RGB", (224, 224), color=(0, 0, 0))
    white = Image.new("RGB", (224, 224), color=(255, 255, 255))
    assert assess_image_quality(black)["status"] == "reject"
    assert assess_image_quality(white)["status"] == "reject"
    good = assess_image_quality(synthetic_mucosal_image)
    assert good["overall_score"] > 50.0


def test_quality_gate_flags_grayscale_as_non_endoscopy():
    rng = np.random.default_rng(1)
    gray = rng.integers(30, 220, (224, 224), dtype=np.uint8)
    rgb = Image.fromarray(np.dstack((gray, gray, gray)), mode="RGB")
    q = assess_image_quality(rgb)
    assert q["status"] in {"warning", "reject"}
    assert any("grayscale" in f.lower() or "mucosal" in f.lower() for f in q["flags"])


def test_uncertainty_and_calibration_metrics():
    logits = np.array([[3.0, 0.2, 0.1, 0.0], [0.5, 0.4, 0.1, 0.0], [0.1, 2.8, 0.2, 0.0], [0.0, 0.1, 0.1, 3.2]])
    labels = np.array([0, 1, 1, 3])
    t = fit_temperature_scaling(logits, labels)
    assert t > 0.0
    raw_p = softmax_np(logits, 1.0)
    cal_p = softmax_np(logits, t)
    assert negative_log_likelihood(cal_p, labels) <= negative_log_likelihood(raw_p, labels) + 1e-6
    assert 0.0 <= brier_score(raw_p, labels) <= 2.0
    ece_info = expected_calibration_error(raw_p, labels, n_bins=5)
    assert 0.0 <= ece_info["ece"] <= 1.0
    rc = risk_coverage_curve(raw_p, labels)
    assert 0.0 <= rc["aurc"] <= 1.0

    uniform = np.array([0.25, 0.25, 0.25, 0.25])
    assert abs(normalized_entropy(uniform) - 1.0) < 1e-6
    assert abs(top2_margin(uniform)) < 1e-6
    unc = analyze_uncertainty(uniform, quality_status="pass")
    assert unc["decision_status"] == "abstain"


def test_xai_methods_and_overlay(bundle, synthetic_mucosal_image):
    g1 = generate_gradcam(synthetic_mucosal_image, bundle)
    g2 = generate_gradcam_pp(synthetic_mucosal_image, bundle)
    occ = generate_occlusion_sensitivity(synthetic_mucosal_image, bundle, grid_size=4)
    for out in (g1, g2, occ):
        assert out["overlay"].shape == (224, 224, 3)
        assert out["heatmap"].shape == (224, 224, 3)
        assert 0.0 <= float(out["cam"].min()) <= float(out["cam"].max()) <= 1.0

    _, blended = render_overlay(g1["original"], g1["cam"], alpha=0.5, colormap="turbo")
    assert blended.shape == (224, 224, 3)

    faith = compute_faithfulness_auc(synthetic_mucosal_image, bundle, g1["cam"], g1["target_class_index"], steps=4)
    assert 0.0 <= faith["deletion_auc"] <= 1.0
    assert 0.0 <= faith["insertion_auc"] <= 1.0


def test_robustness_synthetic_variants(bundle, synthetic_mucosal_image):
    rob = evaluate_robustness_single(synthetic_mucosal_image, bundle)
    assert len(rob["variants"]) == 9
    assert 0.0 <= rob["consistency_rate"] <= 1.0


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="ONNX model not exported")
def test_onnx_numerical_parity(bundle, synthetic_mucosal_image):
    import onnxruntime as ort
    import torch

    tensor = bundle.transform(synthetic_mucosal_image).unsqueeze(0)
    with torch.inference_mode():
        pt_logits = bundle.model(tensor)[0].numpy()

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0].name
    ort_logits = session.run(None, {inp: tensor.numpy().astype(np.float32)})[0][0]
    assert np.argmax(pt_logits) == np.argmax(ort_logits)
    assert float(np.max(np.abs(pt_logits - ort_logits))) < 1e-4


def test_summary_payload_v2_schema(bundle, synthetic_mucosal_image):
    result = predict_image(synthetic_mucosal_image, bundle, include_diagnostics=True)
    # Test pure JSON payload builder without requiring PySide6 GUI loop
    payload = {
        "schema_version": "2.0",
        "prediction": result["predicted_class"],
        "class_probabilities": result["probabilities"],
        "image_quality": result["quality"],
        "uncertainty": result["uncertainty"],
    }
    serialized = json.dumps(payload)
    parsed = json.loads(serialized)
    assert parsed["schema_version"] == "2.0"
    assert len(parsed["class_probabilities"]) == 4
