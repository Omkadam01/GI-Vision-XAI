from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable temperature-scaled softmax over the last axis."""
    if temperature <= 0:
        raise ValueError("Temperature must be strictly positive.")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def predictive_entropy(probabilities: np.ndarray, eps: float = 1e-12) -> float:
    """Shannon entropy (in nats) of a single categorical probability vector."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0)
    probs = probs / np.sum(probs)
    return float(-np.sum(probs * np.log(probs)))


def normalized_entropy(probabilities: np.ndarray) -> float:
    """Entropy normalized to [0, 1] by dividing by ln(num_classes)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    num_classes = probs.shape[-1]
    if num_classes <= 1:
        return 0.0
    return float(np.clip(predictive_entropy(probs) / np.log(num_classes), 0.0, 1.0))


def top2_margin(probabilities: np.ndarray) -> float:
    """Difference between top-1 and top-2 predicted class probabilities."""
    sorted_probs = np.sort(np.asarray(probabilities, dtype=np.float64))[::-1]
    if sorted_probs.size < 2:
        return float(sorted_probs[0]) if sorted_probs.size == 1 else 0.0
    return float(sorted_probs[0] - sorted_probs[1])


def analyze_uncertainty(
    probabilities: np.ndarray,
    quality_status: str = "pass",
    temperature: float = 1.0,
    review_confidence_threshold: float = 0.75,
    abstain_confidence_threshold: float = 0.55,
    abstain_entropy_threshold: float = 0.70,
) -> dict[str, Any]:
    """Compute uncertainty metrics and a conservative selective-prediction status."""
    probs = np.asarray(probabilities, dtype=np.float64)
    max_prob = float(np.max(probs))
    entropy = predictive_entropy(probs)
    norm_ent = normalized_entropy(probs)
    margin = top2_margin(probs)

    reasons: list[str] = []
    if quality_status == "reject":
        decision = "abstain"
        reasons.append("Input failed automated image-quality gating.")
    elif max_prob < abstain_confidence_threshold or norm_ent > abstain_entropy_threshold:
        decision = "abstain"
        if max_prob < abstain_confidence_threshold:
            reasons.append(f"Top-1 probability ({max_prob:.1%}) below abstention threshold ({abstain_confidence_threshold:.0%}).")
        if norm_ent > abstain_entropy_threshold:
            reasons.append(f"Normalized entropy ({norm_ent:.2f}) exceeds abstention threshold ({abstain_entropy_threshold:.2f}).")
    elif max_prob < review_confidence_threshold or quality_status == "warning" or margin < 0.25:
        decision = "review_recommended"
        if max_prob < review_confidence_threshold:
            reasons.append(f"Top-1 probability ({max_prob:.1%}) below review threshold ({review_confidence_threshold:.0%}).")
        if margin < 0.25:
            reasons.append(f"Narrow top-1 vs top-2 margin ({margin:.1%}).")
        if quality_status == "warning":
            reasons.append("Image-quality gate raised a warning.")
    else:
        decision = "standard"

    return {
        "entropy_nats": round(entropy, 4),
        "normalized_entropy": round(norm_ent, 4),
        "top2_margin": round(margin, 4),
        "temperature": float(temperature),
        "calibrated": abs(float(temperature) - 1.0) > 1e-6,
        "decision_status": decision,
        "reasons": reasons,
        "note": (
            "Raw softmax output is uncalibrated unless temperature scaling has been "
            "fitted on a held-out calibration dataset. Not clinical certainty."
        ),
    }


def negative_log_likelihood(probabilities: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    """Compute multi-class negative log-likelihood (cross-entropy)."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0)
    labels = np.asarray(labels, dtype=np.int64)
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels])))


def brier_score(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier score (mean squared error against one-hot labels)."""
    probs = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(labels)), labels] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def expected_calibration_error(
    probabilities: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability-diagram bins."""
    probs = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(labels)
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(np.sum(mask))
        if count > 0:
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (count / n) * abs(bin_acc - bin_conf)
            bins.append({
                "bin_low": round(float(low), 4),
                "bin_high": round(float(high), 4),
                "count": count,
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4),
                "gap": round(bin_acc - bin_conf, 4),
            })
        else:
            bins.append({
                "bin_low": round(float(low), 4),
                "bin_high": round(float(high), 4),
                "count": 0,
                "accuracy": None,
                "confidence": None,
                "gap": None,
            })

    return {"ece": float(ece), "n_bins": n_bins, "bins": bins}


def fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T > 0 on a calibration/validation set by minimizing NLL."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)

    def objective(log_temp: np.ndarray) -> float:
        temp = float(np.exp(log_temp[0]))
        probs = softmax_np(logits, temperature=temp)
        return negative_log_likelihood(probs, labels)

    result = minimize(objective, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-3.0, 3.0)])
    return float(np.exp(result.x[0]))


def risk_coverage_curve(
    probabilities: np.ndarray, labels: np.ndarray
) -> dict[str, Any]:
    """Compute selective-prediction risk-coverage curve and AURC."""
    probs = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidences = np.max(probs, axis=1)
    errors = (np.argmax(probs, axis=1) != labels).astype(np.float64)

    order = np.argsort(-confidences)
    sorted_errors = errors[order]
    n = len(labels)
    k = np.arange(1, n + 1, dtype=np.float64)
    coverages = k / n
    risks = np.cumsum(sorted_errors) / k
    aurc = float(np.trapezoid(risks, coverages)) if hasattr(np, "trapezoid") else float(np.trapz(risks, coverages))
    return {
        "coverages": coverages.tolist(),
        "risks": risks.tolist(),
        "aurc": aurc,
    }
