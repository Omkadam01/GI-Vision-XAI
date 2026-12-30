<p align="center">
  <img src="App/assets/logo.png" alt="GI-Vision XAI Logo" width="130" />
</p>

<h1 align="center">GI-Vision XAI v2.0</h1>

<p align="center">
  <strong>Uncertainty-Aware, Explainable &amp; Quality-Gated Gastrointestinal Endoscopy Assessment Platform</strong>
</p>

<p align="center">
  <a href="https://omkadam01.github.io/GI-Vision-XAI/"><img alt="Live Web App" src="https://img.shields.io/badge/Live%20Web%20Studio-GitHub%20Pages-087d78" /></a>
  <a href="#verified-scientific-results"><img alt="Accuracy" src="https://img.shields.io/badge/Accuracy%20(v1.0%20baseline)-97.06%25-087d78" /></a>
  <a href="#verified-scientific-results"><img alt="Macro OVR AUC" src="https://img.shields.io/badge/Macro%20OVR%20AUC-99.87%25-0b3a43" /></a>
  <a href="#performance-benchmarks"><img alt="ONNX Speedup" src="https://img.shields.io/badge/ONNX%20CPU%20Speedup-2.81x-2faaa2" /></a>
  <a href=".github/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/badge/GitHub%20CI-passing-0a6354" /></a>
</p>

<p align="center">
  <strong>🌐 Live Public Web Workstation:</strong> <a href="https://omkadam01.github.io/GI-Vision-XAI/"><strong>https://omkadam01.github.io/GI-Vision-XAI/</strong></a>
  <br />
  <em>100% browser-side ONNX Runtime Web (WASM) — uploaded images never leave your device.</em>
</p>

GI-Vision XAI is a four-class gastrointestinal endoscopy image classification and explainable AI research prototype covering **Normal**, **Ulcerative Colitis**, **Polyps**, and **Esophagitis**. Version 2.0 preserves the original ResNet-18 checkpoint and repository structure while adding independent scientific auditing, SHA-256 checkpoint integrity verification, heuristic image-quality gating, uncertainty and selective-prediction diagnostics, multi-method explainability (Grad-CAM, Grad-CAM++, Occlusion Sensitivity), verified ONNX Runtime acceleration, automated testing, and a reproducible multi-architecture Kaggle GPU benchmark notebook.

---

## Key Capabilities (v2.0)

- **Preserved ResNet-18 Baseline + SHA-256 Verification** (`Evaluation/model_loader.py`): Verifies checkpoint integrity (`A2E7F1529453...299733`) before loading.
- **Heuristic Image-Quality Gate** (`Evaluation/quality.py`): Pure NumPy/Pillow checks for resolution, Laplacian-variance blur, exposure, contrast, blank/black frames, and a warm mucosal hue ratio *(heuristic only, not a clinically validated OOD detector)*.
- **Uncertainty, Calibration &amp; Selective Prediction** (`Evaluation/uncertainty.py`): Predictive entropy, normalized entropy, top-1 vs top-2 margin, abstention/review flagging, temperature scaling (`L-BFGS-B`), ECE, Brier score, risk-coverage curve, and AURC.
- **Multi-Method Explainability Studio** (`Evaluation/xai_advanced.py` &amp; `App/ui/xai_panel.py`): Interactive **Grad-CAM**, **Grad-CAM++**, and **Occlusion Sensitivity** with class selector, colormap picker, live opacity slider, and **Deletion/Insertion faithfulness AUC**.
- **ONNX Runtime Acceleration** (`Models/Final_Model/resnet18.onnx`): **2.72× faster CPU inference** and **3.20× faster model load** with verified numerical parity (`max logit diff = 2.03 × 10⁻⁶`).
- **Synthetic Robustness Suite** (`Evaluation/robustness.py`): Stress-tests 9 controlled perturbations *(explicitly distinguished from real clinical robustness)*.
- **Upgraded PySide6 Workstation** (`App/`): Resizable layout, quality &amp; gate status badges, entropy/margin display, and HTML-rendered PDF/JSON v2.0 reports with embedded XAI overlays.
- **Reproducible Kaggle GPU Notebook** (`Models/notebooks/gi_vision_xai_v2_benchmark.ipynb`): Multi-architecture comparison (`ResNet-18`, `EfficientNet-B0`, `MobileNetV3-Large`, `ConvNeXt-Tiny`) with SHA-256 split manifests and separated calibration fitting *(pending execution on authorized dataset)*.

---

## Architecture Overview

```mermaid
flowchart LR
    A[Endoscopy Image] --> B[Quality Gate<br/>blur / exposure / hue]
    B --> C[Deterministic Preprocess<br/>224x224 RGB, ImageNet norm]
    C --> D[ResNet-18 Baseline<br/>PyTorch or ONNX Runtime]
    D --> E[Uncertainty &amp; Gate<br/>entropy / margin / abstain]
    D --> F[Explainability Studio<br/>Grad-CAM / ++ / Occlusion]
    E --> G[PDF &amp; JSON v2.0 Report]
    F --> G
```

---

## Verified Scientific Results

Evaluated on the duplicate-grouped, leakage-aware image-level test split (`n = 1,805`):

| Metric | Verified Result |
|---|---:|
| Accuracy | **97.06%** (`1,752 / 1,805`) |
| Macro Precision | **97.14%** |
| Macro F1-score | **96.98%** |
| Weighted F1-score | **97.04%** |
| Macro Sensitivity | **96.98%** |
| Macro Specificity | **99.03%** |
| Macro OVR AUC | **99.87%** |

### Per-Class Performance

| Class | Precision | Sensitivity | Specificity | F1 | Support | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | 97.99% | 100.00% | 99.24% | 98.98% | 487 | 10 | 0 |
| Ulcerative Colitis | 98.75% | 89.95% | 99.63% | 94.15% | 438 | 5 | 44 |
| Polyps | 92.06% | 98.85% | 97.30% | 95.33% | 434 | 37 | 5 |
| Esophagitis | 99.77% | 99.10% | 99.93% | 99.44% | 446 | 1 | 4 |

### Phase 1 Audit Discrepancy Corrections

1. **Checkpoint Epoch vs. Training History:** `Models/Final_Model/resnet18_best.pth` stores **epoch 5** (`val_macro_f1 = 0.968186`), while `Outputs/Test_Results/training_history.csv` shows **epoch 6** reached higher `val_macro_f1 = 0.968982` and lower `val_loss = 0.140853`. The original checkpoint is preserved untouched as the v1.0 baseline.
2. **Ulcerative Colitis Confusion Count:** The v1.0 PDF narrative stated *"44 Ulcerative Colitis images were predicted as Polyps"*. The verified confusion matrix shows **34 UC→Polyps**, **9 UC→Normal**, and **1 UC→Esophagitis** (`44` **total** UC false negatives).

---

## Live Web Workstation Screenshots

| Overview (Light) | AI Analysis (FP32 ONNX) |
|---|---|
| ![Overview Light](Documentation/screenshots/01_overview_light.png) | ![AI Analysis](Documentation/screenshots/03_analysis_fp32.png) |

| Explainability Studio (Real Occlusion) | Model Performance & Audit |
|---|---|
| ![Explainability Studio](Documentation/screenshots/04_xai_studio.png) | ![Model Performance](Documentation/screenshots/05_performance.png) |

Verified with **Playwright + Google Chrome 159** (`Outputs/Test_Results/web_e2e_report.json`):
- Default FP32 ONNX (`42.63 MB`) download `7,266 ms`, WASM init `1,720 ms`, real inference **`527.9–621.7 ms`** (warm wall `1,209.6 ms`).
- Real 36-pass gradient-free occlusion sensitivity: **`25,972 ms`**.
- Zero console errors, zero failed requests, zero broken images, zero mobile horizontal overflow (`390×844`), **zero external POST / image uploads**.
- Experimental INT8 ONNX (`10.71 MB`, 74.9% smaller) also served same-origin on GitHub Pages (`9/10` synthetic probe agreement; clinical accuracy unverified).

---

## Performance Benchmarks

Measured locally on **Windows 11, Intel64 CPU, Python 3.13, PyTorch 2.12.1+cpu** (`Outputs/Test_Results/benchmark_v2.json`, 10 runs, median latency):

| Metric | PyTorch CPU | ONNX Runtime CPU | Comparison |
|---|---:|---:|---|
| Model file size | 42.72 MB | 42.63 MB | fp32 ResNet-18 |
| Model load time | 2,130.14 ms | **666.29 ms** | **3.20× faster load** |
| Inference latency | 112.84 ms | **41.45 ms** | **2.72× faster inference** |
| Quality gate | 36.13 ms | — | Pure NumPy/Pillow |
| Grad-CAM / Grad-CAM++ | 413.59 / 419.68 ms | — | Full backward pass |
| Max logit abs diff | baseline | **`2.03 × 10⁻⁶`** | Exact numerical parity |
| Traced peak memory | 32.00 MB | — | `tracemalloc` |

---

## Dataset Availability &amp; Restrictions

The raw dataset (6,000 images; 1,500 per class; grouped split: Train 2,391 / Val 1,804 / Test 1,805) was obtained through a hospital-based research source and is **restricted**. Raw images and case-level hospital imagery are **not redistributed** in this repository. Patient identifiers were unavailable, so **patient-level leakage cannot be ruled out**.

---

## Repository Structure

- `Dataset/`: Restricted-data description and dataset audit report
- `Models/`: Preserved ResNet-18 checkpoint (`.pth`), verified `resnet18.onnx`, config, and Kaggle v2.0 benchmark notebook
- `Evaluation/`: Integrity-checked loader, preprocessing, quality gate, uncertainty/calibration, multi-method XAI, robustness, and benchmark modules
- `Outputs/`: Verified aggregate metrics, confusion matrices, ROC/PR curves, training history, and `benchmark_v2.json`
- `Documentation/`: v1.0 &amp; v2.0 technical reports (PDF) and presentations (PPTX)
- `App/`: Upgraded PySide6 v2.0 desktop workstation
- `tests/`: Automated `pytest` suite (12/12 passing)

---

## Installation &amp; Usage

```bash
pip install -r requirements.txt

# Launch upgraded PySide6 desktop workstation
python App/app.py

# Run automated verification suite
pytest -v tests/test_gi_vision_xai.py

# Run PyTorch vs ONNX CPU benchmark
python -m Evaluation.benchmark
```

---

## Limitations &amp; Disclaimer

- **RESEARCH / DECISION-SUPPORT PROTOTYPE ONLY.** Not a validated cancer detection or diagnostic system and not a substitute for professional medical assessment.
- No patient-level, external, multi-center, or prospective clinical validation has been performed.
- Raw softmax confidence is uncalibrated unless temperature scaling has been fitted on a held-out calibration dataset.
- Saliency maps (Grad-CAM, Grad-CAM++, Occlusion Sensitivity) visualize model influence and are **not** validated clinical lesion localization.
- Dataset and checkpoint redistribution remain governed by the original data collaborator/institution's terms.

---

## Author

**Om Kiran Kadam** — [GitHub](https://github.com/Omkadam01/GI-Vision-XAI)
