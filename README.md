<p align="center">
  <img src="App/assets/logo.png" alt="GI-Vision XAI Logo" width="128" />
</p>

<h1 align="center">GI-Vision XAI v2.0</h1>

<p align="center">
  <strong>Uncertainty-Aware, Explainable &amp; Quality-Gated Gastrointestinal Endoscopy Assessment Platform</strong>
</p>

<p align="center">
  <a href="https://omkadam01.github.io/GI-Vision-XAI/"><img alt="Live Web Studio" src="https://img.shields.io/badge/Live%20Web%20Studio-GitHub%20Pages-087d78" /></a>
  <a href="https://github.com/Omkadam01/GI-Vision-XAI/releases/tag/v2.0.0"><img alt="Release v2.0.0" src="https://img.shields.io/badge/Release-v2.0.0-0b3a43" /></a>
  <a href="#verified-scientific-results"><img alt="Accuracy" src="https://img.shields.io/badge/Accuracy%20(v1.0%20baseline)-97.06%25-087d78" /></a>
  <a href="#verified-scientific-results"><img alt="Macro OVR AUC" src="https://img.shields.io/badge/Macro%20OVR%20AUC-99.87%25-0b3a43" /></a>
  <a href="LICENSE"><img alt="License MIT" src="https://img.shields.io/badge/License-MIT%20(code)-2faaa2" /></a>
</p>

<p align="center">
  <strong>🌐 Official Live Web Application:</strong> <a href="https://omkadam01.github.io/GI-Vision-XAI/"><strong>https://omkadam01.github.io/GI-Vision-XAI/</strong></a>
  &nbsp;•&nbsp;
  <strong>🖥️ Desktop Release:</strong> <a href="https://github.com/Omkadam01/GI-Vision-XAI/releases/tag/v2.0.0"><strong>v2.0.0 Downloads</strong></a>
  <br />
  <em>100% client-side ONNX Runtime Web (WASM) — uploaded images never leave your device.</em>
</p>

---

## Demonstration Video

<p align="center">
  <a href="https://github.com/Omkadam01/GI-Vision-XAI/releases/tag/v2.0.0">
    <img src="https://github.com/Omkadam01/GI-Vision-XAI/releases/download/v2.0.0/GI_Vision_XAI_v2_Thumbnail.png" alt="GI-Vision XAI v2.0 Demonstration Video" width="760" />
  </a>
  <br />
  <em>Click to watch/download the Full HD 1080p MP4 demonstration video (4m 09s) with synchronized English subtitles from the <a href="https://github.com/Omkadam01/GI-Vision-XAI/releases/tag/v2.0.0">v2.0.0 Release</a>.</em>
</p>

---

## Key Capabilities (v2.0)

- **Preserved ResNet-18 Baseline + Zero-Pickle Integrity** (`Evaluation/model_loader.py`): Verifies pinned SHA-256 (`A2E7F1529453...299733`), prefers `safetensors` / `weights_only=True`.
- **Heuristic Image-Quality Gate** (`Evaluation/quality.py` & `Web/src/lib/quality.ts`): Resolution, Laplacian-variance blur, exposure, contrast, blank/black frame rejection, and warm mucosal color heuristic *(not a clinically validated OOD detector)*.
- **Uncertainty, Calibration & Selective Prediction** (`Evaluation/uncertainty.py`): Shannon & normalized entropy, top-1 vs top-2 margin, heuristic abstention/review flags, temperature scaling (`L-BFGS-B`), ECE, Brier score, risk-coverage curve, and AURC.
- **Multi-Method Explainability Studio**:
  - **Browser (ONNX Runtime Web):** Real gradient-free **6×6 Occlusion Sensitivity** (36 actual forward passes).
  - **Desktop (PySide6):** Native **Grad-CAM**, **Grad-CAM++**, and **Occlusion Sensitivity** with class selector, colormap picker, opacity slider, and **Deletion/Insertion faithfulness AUC**.
- **FP32 Default + Experimental INT8 ONNX:** Browser defaults to **`resnet18.onnx` (42.63 MB exact-parity)** with streaming download progress, retry logic, and Cache API caching; **`resnet18_int8.onnx` (10.71 MB)** is an explicitly labeled experimental option *(clinical accuracy unverified)*.
- **Synthetic Robustness Suite** (`Evaluation/robustness.py`): 9 controlled perturbations *(clearly distinguished from clinical robustness)*.
- **Reproducible Kaggle GPU Notebook** (`Models/notebooks/gi_vision_xai_v2_benchmark.ipynb`): Multi-architecture comparison (`ResNet-18`, `EfficientNet-B0`, `MobileNetV3-Large`, `ConvNeXt-Tiny`) *(pending authorized dataset)*.

---

## Live Web Workstation Screenshots

| Overview (Light) | AI Analysis (FP32 ONNX) |
|---|---|
| ![Overview Light](Documentation/screenshots/01_overview_light.png) | ![AI Analysis](Documentation/screenshots/03_analysis_fp32.png) |

| Explainability Studio (Real Occlusion) | Model Performance & Audit |
|---|---|
| ![Explainability Studio](Documentation/screenshots/04_xai_studio.png) | ![Model Performance](Documentation/screenshots/05_performance.png) |

---

## Verified Scientific Results

Evaluated on the duplicate-grouped, leakage-aware image-level test split (`n = 1,805`; Train 2,391 | Val 1,804 | Test 1,805):

| Metric | Verified Result |
|---|---:|
| Accuracy | **97.06%** (`1,752 / 1,805`) |
| Macro Precision | **97.14%** |
| Macro F1-score | **96.98%** |
| Weighted F1-score | **97.04%** |
| Macro Sensitivity | **96.98%** |
| Macro Specificity | **99.03%** |
| Macro OVR AUC | **99.87%** |

| Class | Precision | Sensitivity | Specificity | F1 | Support | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal | 97.99% | 100.00% | 99.24% | 98.98% | 487 | 10 | 0 |
| Ulcerative Colitis | 98.75% | 89.95% | 99.63% | 94.15% | 438 | 5 | 44 |
| Polyps | 92.06% | 98.85% | 97.30% | 95.33% | 434 | 37 | 5 |
| Esophagitis | 99.77% | 99.10% | 99.93% | 99.44% | 446 | 1 | 4 |

### Phase 1 Audit Discrepancy Corrections

1. **Saved Checkpoint Epoch:** `Models/Final_Model/resnet18_best.pth` stores **epoch 5** (`val_macro_f1 = 0.968186`), while `training_history.csv` shows **epoch 6** reached `0.968982` and lower `val_loss` (`0.140853`). Original checkpoint preserved untouched as the v1.0 baseline.
2. **Ulcerative Colitis Confusion:** The v1.0 report stated *"44 UC images predicted as Polyps"*. The verified matrix shows **34 UC→Polyps**, **9 UC→Normal**, and **1 UC→Esophagitis** (`44` **total** UC false negatives).

---

## Verified Online & CPU Performance Benchmarks

### Online Browser (GitHub Actions Ubuntu + Chromium — `https://omkadam01.github.io/GI-Vision-XAI/`)

| Metric | Measured Online Result |
|---|---:|
| Cold page load | **`1,495.7 ms`** |
| Cached page reload | **`533.3 ms`** |
| FP32 ONNX (`42.63 MB`) download / init / infer | **`1,544 ms` / `750 ms` / `145.5 ms`** |
| Experimental INT8 (`10.71 MB`) download / init / infer | **`639 ms` / `40 ms` / `231.4 ms`** |
| Real 36-pass Occlusion Sensitivity | **`5,177 ms`** |
| Console / Page / HTTP errors | **`0 / 0 / 0`** |
| External POST / image exfiltration | **`0`** |

### Local CPU (`Outputs/Test_Results/benchmark_v2.json`, 10 runs median)

| Metric | PyTorch CPU | ONNX FP32 CPU | Comparison |
|---|---:|---:|---|
| Model file size | 42.72 MB | 42.63 MB | Exact parity (`2.03 × 10⁻⁶` max logit diff) |
| Model load time | 1,200.08 ms | **453.18 ms** | **2.65× faster load** |
| Inference latency | 124.44 ms | **44.34 ms** | **2.81× faster inference** |
| Memory (`tracemalloc` / Process RSS) | 32.03 / 366.45 MB | — | RSS captures native ML allocations |

---

## Documentation & Release Assets

- **Technical Report (PDF):** [GI_Vision_XAI_v2_Technical_Report.pdf](Documentation/GI_Vision_XAI_v2_Technical_Report.pdf)
- **16-Slide Presentation:** [PPTX](Documentation/GI_Vision_XAI_v2_Presentation.pptx) · [PDF](Documentation/GI_Vision_XAI_v2_Presentation.pdf)
- **All Release Downloads (EXE, Video, Subtitles, Checksums):** [v2.0.0 Release](https://github.com/Omkadam01/GI-Vision-XAI/releases/tag/v2.0.0)

---

## Dataset Availability, License & Disclaimer

- **Restricted Dataset:** The raw hospital-derived dataset (6,000 images; 1,500 per class) is **not redistributed**. Patient identifiers were unavailable, so **patient-level leakage cannot be ruled out**.
- **License:** Original source code authored by Om Kiran Kadam is released under the [MIT License](LICENSE). This license **does not** grant rights to the restricted hospital-derived dataset or third-party weights/assets.
- **Disclaimer:** **RESEARCH / DECISION-SUPPORT PROTOTYPE ONLY.** Not a validated cancer detection or diagnostic system, and not a substitute for professional medical assessment. Raw softmax confidence is uncalibrated unless temperature scaling is fitted on an authorized held-out calibration dataset.

---

## Repository Structure

- `Dataset/`: Restricted-data description and dataset audit report
- `Models/`: Preserved ResNet-18 checkpoint (`.pth`), config, and Kaggle v2.0 benchmark notebook
- `Evaluation/`: Zero-pickle loader, preprocessing, quality gate, uncertainty/calibration, multi-method XAI, robustness, and benchmark modules
- `Outputs/`: Verified aggregate metrics, confusion matrices, ROC/PR curves, training history, and benchmark/E2E JSON reports
- `Documentation/`: v1.0 & v2.0 technical reports, presentations, and verified screenshots
- `App/`: Upgraded PySide6 v2.0 desktop workstation
- `Web/`: React + TypeScript + Vite + ONNX Runtime Web research studio
- `tests/`: Automated `pytest` suite (`12/12` passing)

## Author

**Om Kiran Kadam** — [GitHub](https://github.com/Omkadam01/GI-Vision-XAI)
