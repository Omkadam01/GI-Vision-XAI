import { CLASS_NAMES, VERIFIED_METRICS } from './constants';
import { PredictionOutput } from './onnxEngine';
import { QualityAssessment } from './quality';
import { UncertaintyResult } from './uncertainty';

export function buildReportPayload(
  caseId: string,
  fileName: string,
  pred: PredictionOutput,
  quality: QualityAssessment,
  uncertainty: UncertaintyResult,
  xaiGenerated: boolean
) {
  const probabilities: Record<string, number> = {};
  CLASS_NAMES.forEach((c, i) => {
    probabilities[c] = Math.round(pred.probabilities[i] * 10000) / 10000;
  });
  return {
    schema_version: '2.0-web',
    application: 'GI-Vision XAI Web Research Workstation',
    case_id: caseId || 'Not provided',
    source_file: fileName,
    timestamp: new Date().toISOString(),
    execution: `Browser-side ONNX Runtime Web (${pred.backend.toUpperCase()}) — image never left device`,
    model:
      pred.precision === 'int8'
        ? VERIFIED_METRICS.modelFormatInt8
        : VERIFIED_METRICS.modelFormat,
    model_precision: pred.precision,
    telemetry_ms: {
      model_download_ms: pred.downloadMs,
      model_init_ms: pred.initMs,
      inference_ms: pred.latencyMs,
      is_first_inference: pred.isFirstInference,
    },
    baseline_checkpoint_sha256: VERIFIED_METRICS.checkpointSha256,
    prediction: pred.predictedClass,
    model_confidence: Math.round(pred.confidence * 10000) / 10000,
    confidence_type: 'raw_softmax_uncalibrated',
    class_probabilities: probabilities,
    image_quality: quality,
    uncertainty,
    xai_method: xaiGenerated ? 'Occlusion Sensitivity (browser-side, gradient-free)' : 'Not generated',
    disclaimer:
      'RESEARCH / DECISION-SUPPORT PROTOTYPE. Not a validated diagnostic or cancer detection system. Softmax confidence is uncalibrated; occlusion maps show model influence, not clinical lesion localization.',
  };
}

export function downloadJson(payload: object, filename = 'GI_Vision_XAI_v2_Report.json') {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function openPrintablePdfReport(
  payload: ReturnType<typeof buildReportPayload>,
  originalDataUrl?: string | null,
  overlayDataUrl?: string | null
) {
  const rows = Object.entries(payload.class_probabilities)
    .map(
      ([name, val]) =>
        `<tr><td style="padding:6px 10px;border-bottom:1px solid #d9e4e4;">${name}</td>` +
        `<td style="padding:6px 10px;border-bottom:1px solid #d9e4e4;text-align:right;font-weight:700;">${(
          val * 100
        ).toFixed(2)}%</td></tr>`
    )
    .join('');

  const imgs =
    originalDataUrl && overlayDataUrl
      ? `<div style="display:flex;gap:20px;margin-top:16px;">
          <div style="text-align:center;"><img src="${originalDataUrl}" width="210" style="border-radius:8px;border:1px solid #d9e4e4;"/><div style="font-size:11px;color:#546b70;">Input image</div></div>
          <div style="text-align:center;"><img src="${overlayDataUrl}" width="210" style="border-radius:8px;border:1px solid #d9e4e4;"/><div style="font-size:11px;color:#546b70;">Occlusion sensitivity overlay</div></div>
        </div>`
      : '';

  const win = window.open('', '_blank', 'width=860,height=920');
  if (!win) return;
  win.document.write(`
    <html><head><title>GI-Vision XAI v2.0 Report</title></head>
    <body style="font-family:Inter,Arial,sans-serif;color:#18252d;padding:28px;max-width:780px;margin:auto;">
      <div style="background:#0b3a43;color:#fff;padding:18px 22px;border-radius:10px;">
        <h1 style="margin:0;font-size:22px;">GI-Vision XAI v2.0 — Research Analysis Report</h1>
        <p style="margin:4px 0 0;font-size:12px;color:#bce0df;">Uncertainty-Aware, Quality-Gated Endoscopy Assessment (Browser-Side)</p>
      </div>
      <p style="font-size:12px;margin-top:14px;"><b>Case ID:</b> ${payload.case_id} &nbsp;|&nbsp; <b>Timestamp:</b> ${payload.timestamp}<br/>
      <b>Runtime:</b> ${payload.execution} &nbsp;|&nbsp; <b>Model:</b> ${payload.model}</p>
      <h2 style="color:#087d78;margin:16px 0 4px;">Predicted Finding: ${payload.prediction} (${(payload.model_confidence * 100).toFixed(2)}%)</h2>
      <p style="font-size:12px;margin:0 0 12px;"><b>Quality Gate:</b> ${payload.image_quality.status.toUpperCase()} (${payload.image_quality.overallScore}/100) &nbsp;|&nbsp;
      <b>Heuristic Gate:</b> ${payload.uncertainty.decisionStatus} &nbsp;|&nbsp;
      <b>Norm. Entropy:</b> ${payload.uncertainty.normalizedEntropy} &nbsp;|&nbsp;
      <b>Top-2 Margin:</b> ${(payload.uncertainty.top2Margin * 100).toFixed(1)}%</p>
      <table style="width:100%;border-collapse:collapse;font-size:13px;">${rows}</table>
      ${imgs}
      <div style="margin-top:20px;padding:12px;background:#fff7df;border:1px solid #ead28a;border-radius:8px;font-size:11px;color:#664f0f;">
        <b>RESEARCH / DECISION-SUPPORT PROTOTYPE:</b> ${payload.disclaimer}
      </div>
      <p style="font-size:10px;color:#64777c;margin-top:10px;">Baseline SHA-256: ${payload.baseline_checkpoint_sha256}</p>
      <script>window.onload=()=>window.print();</script>
    </body></html>
  `);
  win.document.close();
}
