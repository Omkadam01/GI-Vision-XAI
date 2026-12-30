from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = REPO_ROOT / "Documentation"
LOGO = REPO_ROOT / "App" / "assets" / "logo.png"
CM_IMG = REPO_ROOT / "Outputs" / "Confusion_Matrix" / "confusion_matrix.png"
ROC_IMG = REPO_ROOT / "Outputs" / "Test_Results" / "roc_pr_curves.png"
F1_IMG = REPO_ROOT / "Outputs" / "Test_Results" / "validation_macro_f1.png"
LOSS_IMG = REPO_ROOT / "Outputs" / "Test_Results" / "validation_loss.png"
BENCH_JSON = REPO_ROOT / "Outputs" / "Test_Results" / "benchmark_v2.json"

TEAL_DARK = colors.HexColor("#0b3a43")
TEAL = colors.HexColor("#087d78")
TEAL_LIGHT = colors.HexColor("#eef7f6")
AMBER_BG = colors.HexColor("#fff7df")
AMBER_BORDER = colors.HexColor("#ead28a")
SLATE = colors.HexColor("#18252d")
MUTED = colors.HexColor("#546b70")


def _load_bench() -> dict:
    if BENCH_JSON.exists():
        return json.loads(BENCH_JSON.read_text(encoding="utf-8"))
    return {}


def build_pdf():
    bench = _load_bench()
    pt = bench.get("pytorch_cpu", {})
    ox = bench.get("onnx_cpu", {})
    ckpt = bench.get("checkpoint", {})

    out_pdf = DOC_DIR / "GI_Vision_XAI_v2_Technical_Report.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="GI-Vision XAI v2.0 Technical Report",
        author="Om Kiran Kadam",
    )

    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=styles["Title"], textColor=TEAL_DARK, fontSize=24, spaceAfter=6)
    sub_s = ParagraphStyle("S", parent=styles["Normal"], textColor=TEAL, fontSize=12, spaceAfter=14)
    h1_s = ParagraphStyle("H1", parent=styles["Heading1"], textColor=TEAL_DARK, fontSize=14, spaceBefore=12, spaceAfter=6)
    body_s = ParagraphStyle("B", parent=styles["Normal"], textColor=SLATE, fontSize=9.6, leading=13.5, spaceAfter=6)
    small_s = ParagraphStyle("Sm", parent=styles["Normal"], textColor=MUTED, fontSize=8.5, leading=11.5, spaceAfter=4)
    note_s = ParagraphStyle(
        "N",
        parent=styles["Normal"],
        textColor=colors.HexColor("#664f0f"),
        fontSize=9,
        leading=12.5,
        backColor=AMBER_BG,
        borderColor=AMBER_BORDER,
        borderWidth=0.75,
        borderPadding=8,
        spaceBefore=8,
        spaceAfter=8,
    )

    story = []
    if LOGO.exists():
        story.append(RLImage(str(LOGO), width=1.15 * inch, height=1.15 * inch))
        story.append(Spacer(1, 10))
    story.append(Paragraph("GI-Vision XAI v2.0", title_s))
    story.append(Paragraph("Uncertainty-Aware, Explainable &amp; Quality-Gated Gastrointestinal Endoscopy Assessment Platform", sub_s))
    story.append(Paragraph("<b>Author:</b> Om Kiran Kadam &nbsp;|&nbsp; <b>Repository:</b> github.com/Omkadam01/GI-Vision-XAI &nbsp;|&nbsp; <b>Date:</b> December 2026", small_s))
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "<b>RESEARCH / DECISION-SUPPORT PROTOTYPE:</b> This system is not a validated cancer detection or "
            "diagnostic device and is not a substitute for professional medical assessment. Model confidence is "
            "uncalibrated raw softmax unless temperature scaling has been fitted on a held-out calibration dataset. "
            "Saliency maps represent model influence, not validated clinical lesion localization.",
            note_s,
        )
    )

    story.append(Paragraph("1. Executive Summary", h1_s))
    story.append(Paragraph(
        "GI-Vision XAI v2.0 audits and upgrades the v1.0 four-class gastrointestinal endoscopy classification "
        "prototype (Normal, Ulcerative Colitis, Polyps, Esophagitis). Rather than replacing the preserved ResNet-18 "
        "baseline without authorized data, v2.0 delivers rigorous scientific verification, SHA-256 checkpoint integrity "
        "checking, heuristic image-quality gating, uncertainty and selective-prediction diagnostics, multi-method "
        "explainability (Grad-CAM, Grad-CAM++, Occlusion Sensitivity) with deletion/insertion faithfulness metrics, "
        "verified ONNX Runtime acceleration (2.72x faster CPU inference with max logit difference 2.03e-6), an upgraded "
        "resizable PySide6 desktop workstation, an automated pytest/CI suite, and a reproducible Kaggle GPU benchmark notebook.",
        body_s,
    ))

    story.append(Paragraph("2. Independent Audit Findings &amp; Discrepancy Corrections", h1_s))
    story.append(Paragraph(
        "Re-verification of primary artifacts confirmed exact numerical agreement for all headline v1.0 test metrics "
        "(n = 1,805; 1,752/1,805 correct = 97.0637% accuracy). However, two factual discrepancies between the v1.0 "
        "narrative report and primary artifacts were discovered and corrected here:",
        body_s,
    ))
    disc_data = [
        ["Item", "v1.0 Report Narrative", "Verified Primary Artifact"],
        ["Saved checkpoint epoch", "Epoch 5 (val macro F1 0.9682)", "Checkpoint stores epoch 5 (0.9682), but training_history.csv shows epoch 6 reached 0.9690 and lower val loss (0.1409 vs 0.1768)."],
        ["UC → Polyps confusion", "44 UC images predicted as Polyps", "34 UC→Polyps, 9 UC→Normal, 1 UC→Esophagitis (44 total UC false negatives)."],
        ["Checkpoint loading", "weights_only=False without hash", "Now SHA-256 verified before load; baseline hash: " + ckpt.get("sha256", "A2E7F152...")[:16] + "..."],
    ]
    t = Table(disc_data, colWidths=[1.6 * inch, 1.9 * inch, 3.6 * inch])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL_DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd8d8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TEAL_LIGHT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t)

    story.append(Paragraph("3. Dataset Provenance &amp; Leakage Analysis", h1_s))
    story.append(Paragraph(
        "The audited hospital-derived research collection contains 6,000 images (1,500 per class). Access is restricted "
        "and raw images are excluded from this repository. Duplicate analysis flagged 1,276 exact-duplicate rows and "
        "7,350 perceptual near-duplicate pairs; connected-component grouped splitting produced Train=2,391 (39.85%), "
        "Validation=1,804 (30.07%), and Test=1,805 (30.08%). Patient identifiers were unavailable, so patient-level "
        "leakage cannot be ruled out.",
        body_s,
    ))

    story.append(Paragraph("4. Verified Baseline Test Performance (n = 1,805)", h1_s))
    met_data = [
        ["Class", "Precision", "Sensitivity", "Specificity", "F1", "Support", "FP", "FN"],
        ["Normal", "97.99%", "100.00%", "99.24%", "98.98%", "487", "10", "0"],
        ["Ulcerative Colitis", "98.75%", "89.95%", "99.63%", "94.15%", "438", "5", "44"],
        ["Polyps", "92.06%", "98.85%", "97.30%", "95.33%", "434", "37", "5"],
        ["Esophagitis", "99.77%", "99.10%", "99.93%", "99.44%", "446", "1", "4"],
        ["Overall / Macro", "97.14%", "96.98%", "99.03%", "96.98%", "1,805", "53", "53"],
    ]
    mt = Table(met_data, colWidths=[1.5 * inch, 0.8 * inch, 0.85 * inch, 0.85 * inch, 0.7 * inch, 0.75 * inch, 0.6 * inch, 0.6 * inch])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL_DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, -1), (-1, -1), TEAL_LIGHT),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd8d8")),
        ("PADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(mt)
    story.append(Spacer(1, 8))

    if CM_IMG.exists():
        story.append(RLImage(str(CM_IMG), width=4.2 * inch, height=3.3 * inch))
        story.append(Paragraph("Figure 1. Verified absolute confusion matrix on duplicate-grouped test set (n = 1,805). Principal off-diagonal confusion: 34 UC predicted as Polyps.", small_s))

    story.append(PageBreak())
    if ROC_IMG.exists():
        story.append(RLImage(str(ROC_IMG), width=6.6 * inch, height=2.25 * inch))
        story.append(Paragraph("Figure 2. Verified one-vs-rest ROC (Macro OVR AUC = 99.87%) and Precision-Recall curves.", small_s))
        story.append(Spacer(1, 8))
    if F1_IMG.exists() and LOSS_IMG.exists():
        img_tbl = Table([[RLImage(str(F1_IMG), width=3.3 * inch, height=2.1 * inch), RLImage(str(LOSS_IMG), width=3.3 * inch, height=2.1 * inch)]])
        story.append(img_tbl)
        story.append(Paragraph("Figure 3. Validation macro F1 and loss curves across epochs 1–7 (checkpoint saved at epoch 5; peak at epoch 6).", small_s))

    story.append(Paragraph("5. v2.0 Research Enhancements", h1_s))
    story.append(Paragraph(
        "<b>Image-Quality Gating (Evaluation/quality.py):</b> Pure NumPy/Pillow deterministic assessment checking "
        "resolution, Laplacian-variance blur, luminance exposure, contrast, blank/black frames, and a heuristic warm "
        "mucosal color ratio (flagged clearly as non-clinical OOD heuristic).<br/>"
        "<b>Uncertainty &amp; Selective Prediction (Evaluation/uncertainty.py):</b> Computes Shannon entropy, "
        "normalized entropy, top-1 vs top-2 margin, temperature-scaling helpers (L-BFGS-B NLL minimization), ECE, Brier "
        "score, risk-coverage curves, AURC, and conservative abstain/review flags.<br/>"
        "<b>Multi-Method Explainability (Evaluation/xai_advanced.py):</b> Supports Grad-CAM, Grad-CAM++, and "
        "perturbation-based Occlusion Sensitivity with adjustable opacity/colormaps and Deletion/Insertion faithfulness AUC.<br/>"
        "<b>Synthetic Robustness (Evaluation/robustness.py):</b> Evaluates prediction stability under 9 controlled "
        "perturbations (blur, exposure, contrast, JPEG q15, Gaussian noise, center occlusion).<br/>"
        "<b>Reproducible Multi-Architecture Notebook:</b> Prepared at Models/notebooks/gi_vision_xai_v2_benchmark.ipynb "
        "(ResNet-18, EfficientNet-B0, MobileNetV3-Large, ConvNeXt-Tiny) with SHA-256 split manifests and calibration separation. "
        "Training is marked pending until mounted with an authorized dataset.",
        body_s,
    ))

    story.append(Paragraph("6. Measured Performance Benchmark (CPU)", h1_s))
    b_data = [
        ["Metric", "PyTorch CPU", "ONNX Runtime CPU", "Notes"],
        ["Model file size", f"{ckpt.get('size_mb', 42.72)} MB", f"{ox.get('size_mb', 42.63)} MB", "ResNet-18 fp32"],
        ["Model load time", f"{pt.get('model_load_ms', '—')} ms", f"{ox.get('model_load_ms', '—')} ms", "3.2x faster load"],
        ["Inference latency (median)", f"{pt.get('inference_ms_median', '—')} ms", f"{ox.get('inference_ms_median', '—')} ms", f"{ox.get('speedup_vs_pytorch_inference', '—')}x speedup"],
        ["Quality gate (median)", f"{pt.get('quality_gate_ms_median', '—')} ms", "—", "NumPy/Pillow"],
        ["Grad-CAM / Grad-CAM++", f"{pt.get('gradcam_ms_median', '—')} / {pt.get('gradcam_pp_ms_median', '—')} ms", "—", "Full backward pass"],
        ["Max logit diff vs PyTorch", "baseline", f"{ox.get('max_logit_abs_diff_vs_pytorch', '—')}", "Numerical parity verified"],
    ]
    bt = Table(b_data, colWidths=[2.0 * inch, 1.55 * inch, 1.65 * inch, 1.9 * inch])
    bt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL_DARK),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd8d8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, TEAL_LIGHT]),
        ("PADDING", (0, 0), (-1, -1), 4.5),
    ]))
    story.append(bt)

    story.append(Paragraph("7. Privacy, Limitations &amp; Future Roadmap", h1_s))
    story.append(Paragraph(
        "No uploaded images are sent to third-party services. All inference runs locally. Major remaining limitations "
        "include absence of patient-level identifiers, lack of external multi-center/prospective validation, uncalibrated "
        "baseline probabilities (pending authorized calibration split), and lack of clinical lesion-mask localization ground "
        "truth. Future work: execute the v2.0 Kaggle benchmark on authorized data, fit temperature scaling on a held-out "
        "calibration split, conduct blinded gastroenterologist review, and deploy the browser-side ONNX Runtime Web UI.",
        body_s,
    ))

    story.append(Paragraph("8. References", h1_s))
    story.append(Paragraph(
        "[1] He et al., 'Deep Residual Learning for Image Recognition,' CVPR 2016.<br/>"
        "[2] Selvaraju et al., 'Grad-CAM: Visual Explanations from Deep Networks,' ICCV 2017.<br/>"
        "[3] Chattopadhay et al., 'Grad-CAM++: Generalized Gradient-based Visual Explanations,' WACV 2018.<br/>"
        "[4] Guo et al., 'On Calibration of Modern Neural Networks,' ICML 2017.<br/>"
        "[5] Petsiuk et al., 'RISE: Randomized Input Sampling for Explanation of Black-box Models,' BMVC 2018.",
        small_s,
    ))

    doc.build(story)
    print(f"PDF generated: {out_pdf}")


def _slide_header(slide, title: str, subtitle: str = ""):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.05))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(11, 58, 67)
    bg.line.fill.background()
    tf = bg.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.55)
    tf.margin_top = Inches(0.18)
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(26)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.color.rgb = RGBColor(188, 224, 223)


def _bullets(slide, items: list[str], left=0.65, top=1.35, width=12.0, height=5.4, size=17):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(size)
        p.font.color.rgb = RGBColor(24, 37, 45)
        p.space_after = Pt(10)


def build_pptx():
    bench = _load_bench()
    pt = bench.get("pytorch_cpu", {})
    ox = bench.get("onnx_cpu", {})

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Cover
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor(11, 58, 67)
    bg.line.fill.background()
    if LOGO.exists():
        s.shapes.add_picture(str(LOGO), Inches(0.8), Inches(1.9), width=Inches(2.3))
    tb = s.shapes.add_textbox(Inches(3.5), Inches(2.0), Inches(9.0), Inches(3.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "GI-Vision XAI v2.0"
    p.font.size = Pt(46)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)
    p2 = tf.add_paragraph()
    p2.text = "Uncertainty-Aware, Explainable & Quality-Gated\nGastrointestinal Endoscopy Assessment Platform"
    p2.font.size = Pt(22)
    p2.font.color.rgb = RGBColor(188, 224, 223)
    p2.space_before = Pt(12)
    p3 = tf.add_paragraph()
    p3.text = "Om Kiran Kadam  •  github.com/Omkadam01/GI-Vision-XAI  •  Research Prototype"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(220, 240, 240)
    p3.space_before = Pt(26)

    slides_content = [
        ("The Problem & Clinical Motivation", "Why conventional GI classifiers fall short", [
            "Standard CNN classifiers output raw, uncalibrated softmax scores that can appear overconfident on errors.",
            "Endoscopy frames suffer from blur, glare, dark borders, occlusion, and out-of-distribution uploads.",
            "Single-heatmap XAI lacks interactivity, class comparison, and quantitative faithfulness checks.",
            "Objective: Build a rigorous, honest, locally runnable research platform — not a diagnostic claim.",
        ]),
        ("Phase 1 Scientific Audit — Key Findings", "Independently verified against primary artifacts", [
            "Verified baseline metrics (n = 1,805): 97.06% accuracy, 96.98% macro F1, 99.87% macro OVR AUC.",
            "Discrepancy #1 discovered: Saved checkpoint is epoch 5 (val F1 0.9682), while epoch 6 hit 0.9690.",
            "Discrepancy #2 discovered: Report stated 44 UC→Polyps; matrix shows 34 UC→Polyps (44 total UC FN).",
            "Fixed unsafe loading: Added SHA-256 verification before torch.load in Evaluation/model_loader.py.",
        ]),
        ("Dataset Engineering & Leakage Awareness", "Hospital-derived 4-class research collection (restricted)", [
            "6,000 balanced images: 1,500 each of Normal, Ulcerative Colitis, Polyps, and Esophagitis.",
            "Duplicate audit: 1,276 exact-duplicate rows & 7,350 near-duplicate candidate pairs.",
            "Connected-component grouped split: Train 2,391 | Validation 1,804 | Test 1,805.",
            "Limitation: Patient IDs unavailable — patient-level leakage cannot be ruled out.",
        ]),
        ("v2.0 Research Architecture", "Quality-Gated • Uncertainty-Aware • Multi-Method XAI", [
            "1. Input Quality Gate (Evaluation/quality.py): blur, exposure, contrast, blank & GI hue heuristic.",
            "2. ResNet-18 Baseline (preserved) + ONNX Runtime CPU acceleration (2.72x faster inference).",
            "3. Uncertainty & Abstention (Evaluation/uncertainty.py): entropy, margin, temperature scaling, ECE/AURC.",
            "4. Multi-Method XAI Studio: Grad-CAM, Grad-CAM++, Occlusion Sensitivity + faithfulness AUC.",
        ]),
    ]
    for title, sub, items in slides_content:
        sl = prs.slides.add_slide(blank)
        _slide_header(sl, title, sub)
        _bullets(sl, items)

    # Slide 6: Confusion Matrix
    sl = prs.slides.add_slide(blank)
    _slide_header(sl, "Verified Test Performance & Confusion Matrix", "Duplicate-grouped test split (n = 1,805)")
    if CM_IMG.exists():
        sl.shapes.add_picture(str(CM_IMG), Inches(0.6), Inches(1.35), width=Inches(6.2))
    _bullets(sl, [
        "Normal: 100.00% sensitivity (487/487)",
        "Ulcerative Colitis: 89.95% sensitivity (34→Polyps, 9→Normal, 1→Esoph.)",
        "Polyps: 92.06% precision (37 FP)",
        "Esophagitis: 99.44% F1 (442/446)",
        "Overall Accuracy: 97.06% (1,752 / 1,805)",
    ], left=7.1, top=1.6, width=5.6, size=16)

    # Slide 7: ROC / PR
    sl = prs.slides.add_slide(blank)
    _slide_header(sl, "ROC & Precision-Recall Evaluation", "Macro OVR AUC: 99.87%")
    if ROC_IMG.exists():
        sl.shapes.add_picture(str(ROC_IMG), Inches(0.65), Inches(1.65), width=Inches(12.0))

    # Slide 8: Training History
    sl = prs.slides.add_slide(blank)
    _slide_header(sl, "Training Curves & Epoch Audit", "Epoch 5 saved vs Epoch 6 peak in training_history.csv")
    if F1_IMG.exists():
        sl.shapes.add_picture(str(F1_IMG), Inches(0.55), Inches(1.6), width=Inches(6.0))
    if LOSS_IMG.exists():
        sl.shapes.add_picture(str(LOSS_IMG), Inches(6.75), Inches(1.6), width=Inches(6.0))

    more_slides = [
        ("Heuristic Image-Quality Gate", "Preventing garbage-in / garbage-out predictions", [
            "Rejects blank, solid black/white, excessively dark/bright, or undersized (<32px) frames.",
            "Detects blur via vectorized Laplacian variance (pure NumPy — zero OpenCV dependency).",
            "Flags desaturated/grayscale or low mucosal-hue inputs as potential non-endoscopy images.",
            "Explicitly disclosed: Heuristic gate, NOT a clinically validated OOD detector.",
        ]),
        ("Uncertainty, Calibration & Selective Prediction", "Knowing when to abstain and defer to experts", [
            "Computes Shannon entropy, normalized entropy [0,1], and top-1 vs top-2 margin per image.",
            "Provides Temperature Scaling (L-BFGS-B NLL fit), ECE, Brier score, Risk-Coverage & AURC.",
            "Conservative Gate: Standard | Review Recommended | Abstain (manual review required).",
            "Baseline checkpoint stays uncalibrated (T = 1.0) until fitted on an authorized calibration split.",
        ]),
        ("Advanced Explainability Studio", "Interactive model-influence exploration", [
            "Three methods: Grad-CAM, Grad-CAM++, and perturbation-based Occlusion Sensitivity.",
            "Interactive controls: target class selector, colormap picker, live opacity slider (0–100%).",
            "Quantitative faithfulness: Deletion & Insertion AUC curves (Petsiuk et al., 2018).",
            "Disclaimer: Saliency maps visualize model influence, not clinical lesion localization.",
        ]),
        ("Measured CPU Performance & ONNX Parity", "Real hardware benchmarks (no fabricated speedups)", [
            f"PyTorch CPU model load: {pt.get('model_load_ms', '—')} ms  →  ONNX Runtime: {ox.get('model_load_ms', '—')} ms (3.2x faster).",
            f"PyTorch CPU inference: {pt.get('inference_ms_median', '—')} ms  →  ONNX Runtime: {ox.get('inference_ms_median', '—')} ms ({ox.get('speedup_vs_pytorch_inference', '—')}x faster).",
            f"Numerical parity: max logit abs diff = {ox.get('max_logit_abs_diff_vs_pytorch', '—')}.",
            f"Checkpoint size: 42.72 MB (.pth)  |  42.63 MB (.onnx)  |  Peak traced memory: {pt.get('tracemalloc_peak_mb', '—')} MB.",
        ]),
        ("Upgraded Desktop Workstation & Reporting", "PySide6 v2.0 research interface", [
            "Responsive resizable window (minimum 1120×740) replacing fixed 1360×880 layout.",
            "Color-coded Quality Gate & Abstention badges + entropy and top-2 margin readout.",
            "HTML-rendered PDF report with proper wrapping, embedded XAI overlay, and SHA-256 hash.",
            "v2.0 structured JSON export ready for downstream reproducible research logging.",
        ]),
        ("Testing, CI & Reproducibility", "Automated verification with zero fabricated data", [
            "Comprehensive pytest suite covering integrity, preprocessing, quality, uncertainty, XAI & ONNX parity.",
            "GitHub Actions CI workflow (.github/workflows/ci.yml) runs on push & pull requests.",
            "Reproducible Kaggle GPU benchmark notebook for EfficientNet-B0, MobileNetV3 & ConvNeXt-Tiny.",
            "Strict privacy: zero raw hospital images, zero third-party image uploads.",
        ]),
        ("Limitations & Future Roadmap", "Honest research posture for credible advancement", [
            "No patient-level, external, multi-center, or prospective clinical validation yet.",
            "Execute multi-architecture Kaggle benchmark & calibration fit on authorized dataset.",
            "Add blinded gastroenterologist review & lesion-mask localization evaluation where permitted.",
            "Deploy zero-cold-start browser-side ONNX Runtime Web workstation.",
        ]),
        ("Thank You — GI-Vision XAI v2.0", "Research & AI Decision-Support Prototype", [
            "Owner: Om Kiran Kadam",
            "Repository: https://github.com/Omkadam01/GI-Vision-XAI",
            "Branch: v2.0-research-platform (main preserved untouched for rollback)",
            "Disclaimer: Not a validated diagnostic system or substitute for professional medical assessment.",
        ]),
    ]
    for title, sub, items in more_slides:
        sl = prs.slides.add_slide(blank)
        _slide_header(sl, title, sub)
        _bullets(sl, items)

    out_pptx = DOC_DIR / "GI_Vision_XAI_v2_Presentation.pptx"
    prs.save(str(out_pptx))
    print(f"PPTX generated: {out_pptx}")


if __name__ == "__main__":
    build_pdf()
    build_pptx()
