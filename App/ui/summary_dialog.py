from __future__ import annotations

import base64
import io
import json
from datetime import datetime
from pathlib import Path

from PIL import Image
from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter, QTextDocument
from PySide6.QtWidgets import QFileDialog, QMessageBox


DISCLAIMER = (
    "This system performs four-class gastrointestinal endoscopy image classification for research and "
    "decision-support purposes only. It is not a validated cancer detection or diagnostic system and is "
    "not a substitute for professional medical assessment. Model confidence is uncalibrated unless "
    "temperature scaling has been fitted on a held-out calibration dataset."
)


def _array_to_data_uri(array) -> str:
    buf = io.BytesIO()
    Image.fromarray(array.astype("uint8"), mode="RGB").resize((240, 240)).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def result_payload(
    result: dict,
    case_id: str,
    xai_generated: bool,
    xai_method: str = "Grad-CAM",
    checkpoint_sha256: str = "",
) -> dict:
    quality = result.get("quality") or {}
    uncertainty = result.get("uncertainty") or {}
    return {
        "schema_version": "2.0",
        "application": "GI-Vision XAI",
        "subtitle": "Uncertainty-Aware, Quality-Gated Gastrointestinal Endoscopy Assessment",
        "case_id": case_id or "Not provided",
        "date_time": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prediction": result["predicted_class"],
        "model_confidence": result["confidence"],
        "confidence_type": result.get("confidence_type", "raw_softmax"),
        "confidence_note": "Model confidence is not clinical certainty.",
        "class_probabilities": result["probabilities"],
        "image_quality": quality,
        "uncertainty": uncertainty,
        "xai": f"{xai_method} generated" if xai_generated else "Not generated",
        "model": result.get("model_name", "ResNet-18"),
        "model_version": result.get("model_version", "1.0"),
        "checkpoint_sha256": checkpoint_sha256,
        "disclaimer": DISCLAIMER,
    }


def _render_html_report(payload: dict, xai: dict | None = None) -> str:
    prob_rows = "".join(
        f"<tr><td style='padding:4px 8px;'>{name}</td>"
        f"<td style='padding:4px 8px;text-align:right;'><b>{val:.2%}</b></td></tr>"
        for name, val in payload["class_probabilities"].items()
    )
    q = payload.get("image_quality") or {}
    u = payload.get("uncertainty") or {}
    flags = ", ".join(q.get("flags") or []) or "None"
    reasons = ", ".join(u.get("reasons") or []) or "None"

    xai_block = ""
    if xai and "original" in xai and "overlay" in xai:
        orig_uri = _array_to_data_uri(xai["original"])
        over_uri = _array_to_data_uri(xai["overlay"])
        xai_block = f"""
        <h3 style='color:#0b5f61;margin-top:16px;'>Explainability Visualization ({xai.get('method', 'Grad-CAM')})</h3>
        <table width='100%'>
          <tr>
            <td align='center'><img src='{orig_uri}' width='210'/><br/><small>Original image</small></td>
            <td align='center'><img src='{over_uri}' width='210'/><br/><small>Model influence overlay</small></td>
          </tr>
        </table>
        <p style='font-size:10px;color:#556b70;'>
          Saliency maps indicate regions influencing the model score; they are not validated lesion localization.
        </p>
        """

    return f"""
    <html><body style='font-family:Segoe UI,Arial,sans-serif;color:#18252d;'>
      <div style='background:#0b3a43;color:#ffffff;padding:14px 18px;'>
        <h1 style='margin:0;font-size:20px;'>GI-Vision XAI v2.0 — Research Report</h1>
        <p style='margin:4px 0 0 0;font-size:11px;color:#bce0df;'>
          Uncertainty-Aware, Quality-Gated Gastrointestinal Endoscopy Assessment
        </p>
      </div>
      <table width='100%' style='margin-top:12px;font-size:11px;'>
        <tr><td><b>Case ID:</b> {payload['case_id']}</td><td align='right'><b>Timestamp:</b> {payload['date_time']}</td></tr>
        <tr><td><b>Model:</b> {payload['model']} (v{payload['model_version']})</td>
            <td align='right'><b>Confidence type:</b> {payload['confidence_type']}</td></tr>
      </table>
      <hr style='border:0;border-top:1px solid #d9e4e4;margin:10px 0;'/>
      <h2 style='color:#087d78;margin:4px 0;'>Predicted Finding: {payload['prediction']}</h2>
      <p style='margin:2px 0 10px 0;'><b>Model Confidence:</b> {payload['model_confidence']:.2%}
        &nbsp; | &nbsp; <b>Quality:</b> {q.get('status', 'N/A').upper()} ({q.get('overall_score', '—')}/100)
        &nbsp; | &nbsp; <b>Gate:</b> {u.get('decision_status', 'N/A')}</p>
      <h3 style='color:#0b5f61;'>Class Probabilities</h3>
      <table width='60%' border='1' cellspacing='0' style='border-color:#d9e4e4;font-size:11px;'>
        {prob_rows}
      </table>
      <h3 style='color:#0b5f61;margin-top:14px;'>Quality &amp; Uncertainty Diagnostics</h3>
      <p style='font-size:11px;margin:2px 0;'><b>Quality flags:</b> {flags}</p>
      <p style='font-size:11px;margin:2px 0;'>
        <b>Normalized entropy:</b> {u.get('normalized_entropy', '—')} &nbsp; | &nbsp;
        <b>Top-2 margin:</b> {u.get('top2_margin', '—')} &nbsp; | &nbsp;
        <b>Temperature:</b> {u.get('temperature', 1.0)}
      </p>
      <p style='font-size:11px;margin:2px 0;'><b>Abstention / review notes:</b> {reasons}</p>
      {xai_block}
      <div style='margin-top:16px;padding:10px;background:#fff7df;border:1px solid #ead28a;font-size:10px;color:#664f0f;'>
        <b>RESEARCH / DECISION-SUPPORT PROTOTYPE:</b> {DISCLAIMER}
      </div>
      <p style='font-size:9px;color:#7c8f94;margin-top:8px;'>Checkpoint SHA-256: {payload['checkpoint_sha256'] or 'N/A'}</p>
    </body></html>
    """


def save_result(
    parent,
    result: dict,
    case_id: str,
    xai_generated: bool,
    xai: dict | None = None,
    checkpoint_sha256: str = "",
):
    path, selected = QFileDialog.getSaveFileName(
        parent, "Save analysis result", "GI_Vision_XAI_v2_Result.pdf", "PDF (*.pdf);;JSON (*.json)"
    )
    if not path:
        return
    xai_method = xai.get("method", "Grad-CAM") if xai else "Grad-CAM"
    payload = result_payload(result, case_id, xai_generated, xai_method=xai_method, checkpoint_sha256=checkpoint_sha256)
    try:
        if selected.startswith("JSON") or Path(path).suffix.lower() == ".json":
            Path(path).with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            destination = str(Path(path).with_suffix(".pdf"))
            writer = QPdfWriter(destination)
            writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
            writer.setPageOrientation(QPageLayout.Orientation.Portrait)
            writer.setResolution(150)
            doc = QTextDocument()
            doc.setHtml(_render_html_report(payload, xai))
            doc.print_(writer)
        QMessageBox.information(parent, "Result saved", "The analysis report was saved successfully.")
    except Exception:
        QMessageBox.warning(parent, "Save failed", "The analysis result could not be saved.")
