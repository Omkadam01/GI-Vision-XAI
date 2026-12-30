from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas


REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = REPO_ROOT / "Documentation"
LOGO = REPO_ROOT / "App" / "assets" / "logo.png"
CM_IMG = REPO_ROOT / "Outputs" / "Confusion_Matrix" / "confusion_matrix.png"
ROC_IMG = REPO_ROOT / "Outputs" / "Test_Results" / "roc_pr_curves.png"
F1_IMG = REPO_ROOT / "Outputs" / "Test_Results" / "validation_macro_f1.png"
LOSS_IMG = REPO_ROOT / "Outputs" / "Test_Results" / "validation_loss.png"
BENCH_JSON = REPO_ROOT / "Outputs" / "Test_Results" / "benchmark_v2.json"

W, H = 13.333 * inch, 7.5 * inch
TEAL_DARK = colors.HexColor("#0b3a43")
TEAL = colors.HexColor("#087d78")
TEAL_SUB = colors.HexColor("#bce0df")
SLATE = colors.HexColor("#18252d")
BG = colors.HexColor("#f3f7f7")


def _header(c: canvas.Canvas, title: str, subtitle: str, page_num: int):
    c.setFillColor(BG)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    c.setFillColor(TEAL_DARK)
    c.rect(0, H - 1.05 * inch, W, 1.05 * inch, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 24)
    c.drawString(0.55 * inch, H - 0.55 * inch, title)
    c.setFillColor(TEAL_SUB)
    c.setFont("Helvetica", 12)
    c.drawString(0.55 * inch, H - 0.82 * inch, subtitle)
    c.setFillColor(colors.HexColor("#64777c"))
    c.setFont("Helvetica", 9.5)
    c.drawString(0.55 * inch, 0.28 * inch, "GI-Vision XAI v2.0  •  Research / Decision-Support Prototype")
    c.drawRightString(W - 0.55 * inch, 0.28 * inch, f"Slide {page_num} / 16")


def _bullets(c: canvas.Canvas, items: list[str], x=0.7 * inch, y_top=None, size=17, gap=0.58 * inch):
    y = y_top if y_top is not None else H - 1.65 * inch
    c.setFillColor(SLATE)
    c.setFont("Helvetica", size)
    for item in items:
        c.setFillColor(TEAL)
        c.circle(x - 0.14 * inch, y + 0.07 * inch, 0.045 * inch, stroke=0, fill=1)
        c.setFillColor(SLATE)
        c.drawString(x, y, item)
        y -= gap


def build_presentation_pdf():
    bench = json.loads(BENCH_JSON.read_text(encoding="utf-8")) if BENCH_JSON.exists() else {}
    pt = bench.get("pytorch_cpu", {})
    ox = bench.get("onnx_cpu", {})

    out = DOC_DIR / "GI_Vision_XAI_v2_Presentation.pdf"
    c = canvas.Canvas(str(out), pagesize=(W, H))

    # Slide 1: Cover
    c.setFillColor(TEAL_DARK)
    c.rect(0, 0, W, H, stroke=0, fill=1)
    if LOGO.exists():
        c.drawImage(str(LOGO), 0.9 * inch, 2.3 * inch, width=2.4 * inch, height=2.4 * inch, mask="auto")
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 46)
    c.drawString(3.8 * inch, 4.4 * inch, "GI-Vision XAI v2.0")
    c.setFillColor(TEAL_SUB)
    c.setFont("Helvetica", 21)
    c.drawString(3.8 * inch, 3.75 * inch, "Uncertainty-Aware, Explainable & Quality-Gated")
    c.drawString(3.8 * inch, 3.35 * inch, "Gastrointestinal Endoscopy Assessment Platform")
    c.setFillColor(colors.HexColor("#dceeee"))
    c.setFont("Helvetica", 13.5)
    c.drawString(3.8 * inch, 2.65 * inch, "Om Kiran Kadam  •  github.com/Omkadam01/GI-Vision-XAI  •  Research Prototype")
    c.showPage()

    text_slides = [
        ("The Problem & Clinical Motivation", "Why conventional GI classifiers fall short", [
            "Standard CNN classifiers output raw, uncalibrated softmax scores that overstate certainty.",
            "Endoscopy frames suffer from blur, glare, dark borders, occlusion, and OOD uploads.",
            "Single-heatmap XAI lacks interactivity, class comparison, and faithfulness metrics.",
            "Goal: Build a rigorous, honest, locally runnable research platform — not a diagnostic claim.",
        ]),
        ("Phase 1 Scientific Audit — Key Findings", "Independently verified against primary artifacts", [
            "Verified baseline (n = 1,805): 97.06% accuracy, 96.98% macro F1, 99.87% macro OVR AUC.",
            "Discrepancy #1: Saved checkpoint is epoch 5 (0.9682), while epoch 6 hit 0.9690 val F1.",
            "Discrepancy #2: Report stated 44 UC→Polyps; matrix shows 34 UC→Polyps (44 total UC FN).",
            "Hardened loading: SHA-256 verification + zero-pickle safetensors format.",
        ]),
        ("Dataset Engineering & Leakage Awareness", "Hospital-derived 4-class research collection (restricted)", [
            "6,000 balanced images: 1,500 each of Normal, Ulcerative Colitis, Polyps, Esophagitis.",
            "Duplicate audit: 1,276 exact-duplicate rows & 7,350 near-duplicate candidate pairs.",
            "Connected-component grouped split: Train 2,391 | Validation 1,804 | Test 1,805.",
            "Limitation: Patient IDs unavailable — patient-level leakage cannot be ruled out.",
        ]),
        ("v2.0 Research Architecture", "Quality-Gated • Uncertainty-Aware • Multi-Method XAI", [
            "1. Input Quality Gate: blur, exposure, contrast, blank & heuristic warm mucosal hue.",
            "2. ResNet-18 Baseline + ONNX Runtime FP32 (42.63 MB) & INT8 (10.71 MB).",
            "3. Uncertainty & Heuristic Abstention: entropy, margin, temperature scaling, ECE/AURC.",
            "4. Explainability Studio: Grad-CAM, Grad-CAM++, Occlusion Sensitivity & faithfulness AUC.",
        ]),
    ]
    for i, (t, s, b) in enumerate(text_slides, start=2):
        _header(c, t, s, i)
        _bullets(c, b)
        c.showPage()

    # Slide 6: Confusion matrix
    _header(c, "Verified Test Performance & Confusion Matrix", "Duplicate-grouped test split (n = 1,805)", 6)
    if CM_IMG.exists():
        c.drawImage(str(CM_IMG), 0.55 * inch, 1.0 * inch, width=6.1 * inch, height=4.8 * inch, preserveAspectRatio=True)
    _bullets(c, [
        "Normal: 100.00% sensitivity (487/487)",
        "UC: 89.95% sensitivity (34→Polyps, 9→Normal)",
        "Polyps: 92.06% precision (37 FP)",
        "Esophagitis: 99.44% F1 (442/446)",
        "Accuracy: 97.06% (1,752 / 1,805)",
    ], x=7.05 * inch, y_top=H - 1.95 * inch, size=15.5)
    c.showPage()

    # Slide 7: ROC / PR
    _header(c, "ROC & Precision-Recall Evaluation", "Macro OVR AUC: 99.87%", 7)
    if ROC_IMG.exists():
        c.drawImage(str(ROC_IMG), 0.65 * inch, 1.65 * inch, width=12.0 * inch, height=4.0 * inch, preserveAspectRatio=True)
    c.showPage()

    # Slide 8: Training curves
    _header(c, "Training Curves & Epoch Audit", "Epoch 5 saved vs Epoch 6 peak in training_history.csv", 8)
    if F1_IMG.exists():
        c.drawImage(str(F1_IMG), 0.55 * inch, 1.55 * inch, width=5.9 * inch, height=3.8 * inch, preserveAspectRatio=True)
    if LOSS_IMG.exists():
        c.drawImage(str(LOSS_IMG), 6.85 * inch, 1.55 * inch, width=5.9 * inch, height=3.8 * inch, preserveAspectRatio=True)
    c.showPage()

    rest = [
        ("Heuristic Image-Quality Gate", "Preventing garbage-in / garbage-out predictions", [
            "Rejects blank, solid black/white, excessively dark/bright, or undersized (<32px) frames.",
            "Detects blur via vectorized Laplacian variance (pure NumPy / Canvas TypeScript).",
            "Flags desaturated/grayscale or low mucosal-hue inputs as potential non-endoscopy.",
            "Disclosure: Heuristic gate, NOT a clinically validated OOD detector.",
        ]),
        ("Uncertainty, Calibration & Selective Prediction", "Knowing when to defer to human experts", [
            "Computes Shannon entropy, normalized entropy [0,1], and top-1 vs top-2 margin.",
            "Provides Temperature Scaling (L-BFGS-B NLL fit), ECE, Brier score, Risk-Coverage & AURC.",
            "Heuristic Gate: Standard | Review Recommended | Abstain (manual review required).",
            "Baseline stays uncalibrated (T = 1.0) until fitted on an authorized calibration split.",
        ]),
        ("Advanced Explainability Studio", "Desktop & Browser-side model influence tools", [
            "Desktop (PyTorch): Grad-CAM, Grad-CAM++, Occlusion Sensitivity + faithfulness AUC.",
            "Browser (ONNX Runtime Web): Real gradient-free Occlusion Sensitivity (36 forward passes).",
            "Interactive controls: target class, colormap picker, live opacity slider (0–100%).",
            "Disclosure: Visualizes model influence, NOT validated clinical lesion localization.",
        ]),
        ("Measured Performance, INT8 & Memory", "Honest hardware benchmarks (CPU)", [
            f"PyTorch CPU load / infer: {pt.get('model_load_ms', '—')} ms / {pt.get('inference_ms_median', '—')} ms.",
            f"ONNX FP32 CPU load / infer: {ox.get('model_load_ms', '—')} ms / {ox.get('inference_ms_median', '—')} ms (2.72x faster).",
            "ONNX INT8: 10.71 MB (74.9% smaller) — 9/10 synthetic agreement (clinical accuracy unverified).",
            f"Memory: tracemalloc {pt.get('tracemalloc_peak_mb', '—')} MB | Process RSS {pt.get('process_rss_mb', '—')} MB.",
        ]),
        ("Browser-Side Web Research Workstation", "React + TypeScript + Vite + ONNX Runtime Web", [
            "100% client-side inference — uploaded medical images never leave the user's device.",
            "WebGPU probe with graceful WebAssembly fallback for broad device support.",
            "Light & dark clinical themes, responsive desktop/mobile layout, PDF & JSON reports.",
            "No Render cold starts — fast static edge hosting with honest model-download telemetry.",
        ]),
        ("Testing, Security & Reproducibility", "Automated verification with zero fabricated data", [
            "12/12 pytest suite passing: checksum, quality, uncertainty, XAI, robustness & ONNX parity.",
            "GitHub Actions CI workflow (.github/workflows/ci.yml) runs on push & PR.",
            "Zero-pickle safetensors format + pinned SHA-256 baseline check.",
            "Kaggle GPU benchmark notebook ready for multi-architecture evaluation on authorized data.",
        ]),
        ("Limitations & Future Roadmap", "Honest research posture for credible advancement", [
            "No patient-level, external, multi-center, or prospective clinical validation yet.",
            "Execute multi-architecture Kaggle benchmark & calibration fit on authorized dataset.",
            "Conduct blinded gastroenterologist review & lesion-mask localization evaluation.",
            "Maintain clear separation between v1.0 baseline and future retrained checkpoints.",
        ]),
        ("Thank You — GI-Vision XAI v2.0", "Research & AI Decision-Support Prototype", [
            "Owner: Om Kiran Kadam",
            "Repository: https://github.com/Omkadam01/GI-Vision-XAI",
            "Branch: v2.0-research-platform (main preserved untouched for rollback)",
            "Disclaimer: Not a validated diagnostic system or substitute for medical assessment.",
        ]),
    ]
    for i, (t, s, b) in enumerate(rest, start=9):
        _header(c, t, s, i)
        _bullets(c, b)
        c.showPage()

    c.save()
    print(f"Presentation PDF generated: {out}")


if __name__ == "__main__":
    build_presentation_pdf()
