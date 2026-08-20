from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPainter, QPageSize, QPdfWriter
from PySide6.QtWidgets import QFileDialog, QMessageBox


DISCLAIMER = (
    "This system performs four-class gastrointestinal endoscopy image classification for research and "
    "decision-support purposes. It is not a validated cancer detection or diagnostic system."
)


def result_payload(result: dict, case_id: str, xai_generated: bool) -> dict:
    return {
        "application": "GI-Vision XAI",
        "subtitle": "Explainable Gastrointestinal Endoscopy Classification",
        "case_id": case_id or "Not provided",
        "date_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prediction": result["predicted_class"],
        "model_confidence": result["confidence"],
        "confidence_note": "Model confidence is not clinical certainty.",
        "class_probabilities": result["probabilities"],
        "xai": "Grad-CAM generated" if xai_generated else "Not generated",
        "model": "ResNet-18",
        "model_version": result["model_version"],
        "disclaimer": DISCLAIMER,
    }


def save_result(parent, result: dict, case_id: str, xai_generated: bool):
    path, selected = QFileDialog.getSaveFileName(
        parent, "Save analysis result", "GI_Vision_XAI_Result.pdf", "PDF (*.pdf);;JSON (*.json)"
    )
    if not path:
        return
    payload = result_payload(result, case_id, xai_generated)
    try:
        if selected.startswith("JSON") or Path(path).suffix.lower() == ".json":
            Path(path).with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            destination = str(Path(path).with_suffix(".pdf"))
            writer = QPdfWriter(destination)
            writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
            writer.setResolution(144)
            painter = QPainter(writer)
            painter.setFont(QFont("Arial", 12))
            x, y, line = 120, 150, 44
            painter.setFont(QFont("Arial", 20, QFont.Weight.Bold))
            painter.drawText(x, y, "GI-Vision XAI")
            y += 55
            painter.setFont(QFont("Arial", 11))
            painter.drawText(x, y, "Explainable Gastrointestinal Endoscopy Classification")
            y += 70
            lines = [
                f"Case ID: {payload['case_id']}", f"Date/Time: {payload['date_time']}", "",
                f"Prediction: {payload['prediction']}", f"Model confidence: {payload['model_confidence']:.1%}",
                "Model confidence is not clinical certainty.", "", "Class probabilities:",
            ]
            lines += [f"  {name}: {value:.1%}" for name, value in payload["class_probabilities"].items()]
            lines += ["", f"XAI: {payload['xai']}", "Model: ResNet-18", f"Model version: {payload['model_version']}", "", "RESEARCH / DECISION-SUPPORT PROTOTYPE", DISCLAIMER]
            for text in lines:
                painter.drawText(x, y, text)
                y += line
            painter.end()
        QMessageBox.information(parent, "Result saved", "The analysis summary was saved successfully.")
    except Exception:
        QMessageBox.warning(parent, "Save failed", "The analysis result could not be saved.")
