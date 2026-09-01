<div align="center">

# GI-Vision XAI

### Four-Class Gastrointestinal Endoscopy Classification with Grad-CAM Explainability

<br>

**Research and AI Decision-Support Prototype**

<br>

|     **Status**     | **Model** | **Accuracy** | **Macro OVR AUC** |  **Platform** |
| :----------------: | :-------: | :----------: | :---------------: | :-----------: |
| Research Prototype | ResNet-18 |  **97.06%**  |     **99.87%**    | Windows 10/11 |

<br>

**ResNet-18 · Grad-CAM · PySide6 · Duplicate-Aware Evaluation**

</div>

---

## Table of Contents

* [Overview](#overview)
* [Objectives](#objectives)
* [Dataset](#dataset)

  * [Class Distribution](#class-distribution)
  * [Leakage-Aware Split](#leakage-aware-split)
* [Dataset Availability](#dataset-availability)
* [Methodology](#methodology)

  * [Preprocessing](#preprocessing)
  * [Model Inference](#model-inference)
  * [Grad-CAM](#grad-cam)
* [Model and Results](#model-and-results)

  * [Evaluation Metrics](#evaluation-metrics)
  * [Observed Confusion](#observed-confusion)
* [Explainable AI](#explainable-ai)
* [Desktop Application](#desktop-application)

  * [Application Features](#application-features)
  * [Application Workflow](#application-workflow)
* [Repository Structure](#repository-structure)
* [Installation / Source Usage](#installation--source-usage)
* [Standalone Windows Application](#standalone-windows-application)
* [Limitations](#limitations)
* [Disclaimer](#disclaimer)

---

# Overview

**GI-Vision XAI** is a research and AI decision-support prototype for four-class gastrointestinal endoscopy image classification.

The system classifies endoscopy images into four classes:

1. **Normal**
2. **Ulcerative Colitis**
3. **Polyps**
4. **Esophagitis**

The project combines:

* A frozen **ResNet-18** classifier
* Four-class probability outputs
* **Grad-CAM** model-influence visualization
* Duplicate-aware evaluation
* A **PySide6** desktop interface
* PDF and JSON export
* A standalone Windows executable

The project covers the complete research workflow:

```text
Dataset Auditing
       ↓
Duplicate-Aware Evaluation
       ↓
Model Assessment
       ↓
Explainability
       ↓
Desktop Deployment
```

The application performs inference only. **It does not retrain the model when the application runs.**

---

# Objectives

The project has four primary objectives:

| **No.** | **Objective**                                                          |
| :-----: | ---------------------------------------------------------------------- |
|  **01** | Audit the full dataset and identify leakage risks.                     |
|  **02** | Evaluate a deployable four-class model beyond accuracy alone.          |
|  **03** | Expose model-influence regions without claiming clinical localization. |
|  **04** | Provide a professional standalone research interface.                  |

---

# Dataset

The verified collection contains **6,000 images**, with **1,500 images in each class**.

## Class Distribution

| **Class**          | **Images** |
| ------------------ | ---------: |
| Normal             |      1,500 |
| Ulcerative Colitis |      1,500 |
| Polyps             |      1,500 |
| Esophagitis        |      1,500 |
| **Total**          |  **6,000** |

The dataset is evenly distributed across all four classes.

---

## Leakage-Aware Split

Duplicate and near-duplicate analysis informed a **leakage-aware grouped split**.

| **Split**  | **Images** |
| ---------- | ---------: |
| Training   |      2,391 |
| Validation |      1,804 |
| Test       |      1,805 |
| **Total**  |  **6,000** |

This approach was used to reduce leakage risks associated with duplicate and near-duplicate images across dataset splits.

> **Evaluation type:** Image-level duplicate-grouped evaluation.

This is **not patient-level validation**.

---

# Dataset Availability

> **Restricted Dataset**
>
> The raw gastrointestinal endoscopy images used in this project were obtained through a hospital-based research source and are not redistributed in this repository.
>
> Access is subject to the permissions, data-use conditions, institutional policies, and applicable ethical/privacy requirements of the original data source.

The dataset is therefore not included as publicly downloadable image data within this repository.

---

# Methodology

The GI-Vision XAI inference pipeline consists of image preprocessing, model inference, probability generation, and Grad-CAM visualization.

```text
Input Endoscopy Image
        │
        ▼
RGB Image
        │
        ▼
Resize to 224 × 224
        │
        ▼
ImageNet Normalization
        │
        ▼
Frozen ResNet-18
        │
        ├───────────────► Class Probabilities
        │
        ▼
Grad-CAM
        │
        ▼
Model-Influence Visualization
```

---

## Preprocessing

Input RGB images are:

1. Resized to **224 × 224**
2. Normalized using **ImageNet statistics**

---

## Model Inference

The final **ResNet-18 checkpoint** is loaded strictly and evaluated in **inference mode**.

The model produces class probabilities for the four gastrointestinal endoscopy categories.

The application does not perform retraining during runtime.

---

## Grad-CAM

Grad-CAM is used to visualize regions that influenced the model score.

The target layer used for Grad-CAM is:

```text
layer4[-1].conv2
```

Grad-CAM is included as a model-influence visualization and research aid.

---

# Model and Results

The final model was evaluated using the **duplicate-grouped test set**.

## Evaluation Metrics

| **Metric**        | **Duplicate-Grouped Test Result** |
| ----------------- | --------------------------------: |
| Accuracy          |                        **97.06%** |
| Macro F1          |                        **96.98%** |
| Macro Sensitivity |                        **96.98%** |
| Macro Specificity |                        **99.03%** |
| Macro OVR AUC     |                        **99.87%** |

### Performance Summary

| **Performance Measure** | **Result** |
| ----------------------- | ---------: |
| Accuracy                | **97.06%** |
| Macro F1                | **96.98%** |
| Macro Sensitivity       | **96.98%** |
| Macro Specificity       | **99.03%** |
| Macro OVR AUC           | **99.87%** |

> **Important:** These are research results, not clinical diagnostic performance.

---

## Observed Confusion

The main observed confusion was:

```text
Ulcerative Colitis
        ↓
      Polyps
```

This indicates that the primary confusion observed during the duplicate-grouped test evaluation involved **Ulcerative Colitis being predicted as Polyps**.

---

# Explainable AI

## Grad-CAM

**Grad-CAM** displays regions that influenced a model score.

It provides a visual representation of model influence that can be useful for research and model auditing.

### Interpretation

| **Grad-CAM Provides**                              | **Grad-CAM Does Not Provide** |
| -------------------------------------------------- | ----------------------------- |
| Visualization of regions influencing a model score | Lesion localization           |
| Model-influence visualization                      | Proof of disease              |
| Research and audit information                     | A clinical explanation        |

Grad-CAM should therefore not be interpreted as a clinically validated localization method.

It does not establish that a highlighted region represents a lesion or disease.

---

# Desktop Application

GI-Vision XAI includes a standalone desktop application built using **PySide6**.

The interface provides the components required to load an image, run inference, review model output, inspect probabilities, visualize Grad-CAM, and export results.

## Application Features

### Image Interface

* Fixed image viewport
* Image preview
* Prediction output

### Model Output

* Raw model confidence
* Four probability bars
* Four-class prediction output

### Explainability

* XAI view
* Grad-CAM model-influence visualization

### Export

* PDF export
* JSON export

### Transparency

* Visible medical disclaimer

---

# Application Workflow

The complete application workflow is:

```text
┌──────────┐
│  Upload  │
└────┬─────┘
     │
     ▼
┌──────────┐
│ Preview  │
└────┬─────┘
     │
     ▼
┌──────────┐
│ Analyze  │
└────┬─────┘
     │
     ▼
┌──────────────────────┐
│ Review Probabilities  │
└──────────┬───────────┘
           │
           ▼
┌──────────┐
│ View XAI │
└────┬─────┘
     │
     ▼
┌──────────┐
│   Save   │
└────┬─────┘
     │
     ▼
┌──────────┐
│  Reset   │
└──────────┘
```

### Simplified Workflow

**Upload → Preview → Analyze → Review probabilities → View XAI → Save → Reset**

---

# Repository Structure

The repository is organized into separate directories for the restricted dataset documentation, model files, evaluation pipeline, outputs, documentation, and application.

```text
GI-Vision-XAI/
│
├── Dataset/
│   └── Restricted-data description and dataset audit report
│
├── Models/
│   └── Final checkpoint and configuration
│
├── Evaluation/
│   └── Reusable loading, preprocessing, inference, and XAI code
│
├── Outputs/
│   └── Verified aggregate evaluation artifacts
│
├── Documentation/
│   └── Final project report and presentation
│
└── App/
    └── Source application and standalone Windows executable
```

## Directory Details

| **Directory**    | **Contents**                                             |
| ---------------- | -------------------------------------------------------- |
| `Dataset/`       | Restricted-data description and dataset audit report     |
| `Models/`        | Final checkpoint and configuration                       |
| `Evaluation/`    | Reusable loading, preprocessing, inference, and XAI code |
| `Outputs/`       | Verified aggregate evaluation artifacts                  |
| `Documentation/` | Final project report and presentation                    |
| `App/`           | Source application and standalone Windows executable     |

---

# Installation / Source Usage

## Install Dependencies

Install the dependencies listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Run the Application

Run the application from the repository root:

```bash
python App/app.py
```

The source application provides the same core inference and explainability workflow through the PySide6 interface.

> **Runtime behavior:** The application performs inference only. It does not retrain the model.

---

# Standalone Windows Application

A standalone Windows executable is included in the `App/` directory.

## Launch

On a compatible Windows system, double-click:

```text
App/GI-Vision-XAI.exe
```

## Compatibility

The standalone application is designed for:

* **64-bit Windows 10**
* **64-bit Windows 11**

Python and separate ML-library installation are **not required** for the standalone Windows application.

---

# Limitations

The current system and evaluation have several important limitations.

## Validation Limitations

The project did not perform:

* Patient-level validation
* External validation
* Prospective validation
* Multi-center validation
* Clinical validation

## Model Limitations

* Raw softmax confidence is uncalibrated.
* Dataset and acquisition shortcuts may influence predictions.

## Dataset Limitations

The evaluation uses an **image-level duplicate-grouped split** and is not a patient-level validation.

## Explainability Limitations

Grad-CAM provides model-influence visualization.

It should not be interpreted as:

* Lesion localization
* Proof of disease
* A clinical explanation

---

# Disclaimer

> ## **RESEARCH / DECISION-SUPPORT PROTOTYPE**
>
> This system is not a validated cancer detection or diagnostic system and is not a substitute for professional medical assessment.

---

# Project Summary

GI-Vision XAI brings together dataset auditing, duplicate-aware evaluation, deep learning classification, explainability, and desktop deployment in a single research prototype.

| **Component**         | **Implementation**                                         |
| --------------------- | ---------------------------------------------------------- |
| Classification Model  | ResNet-18                                                  |
| Classification Type   | Four-class gastrointestinal endoscopy image classification |
| Classes               | Normal, Ulcerative Colitis, Polyps, Esophagitis            |
| Explainability        | Grad-CAM                                                   |
| Grad-CAM Target Layer | `layer4[-1].conv2`                                         |
| Evaluation            | Duplicate-grouped test evaluation                          |
| Desktop Framework     | PySide6                                                    |
| Export                | PDF / JSON                                                 |
| Deployment            | Standalone Windows executable                              |
| Supported Platform    | 64-bit Windows 10/11                                       |
| Runtime Training      | None                                                       |

---

# Key Results

The duplicate-grouped test evaluation produced the following results:

```text
Accuracy             97.06%
Macro F1             96.98%
Macro Sensitivity    96.98%
Macro Specificity    99.03%
Macro OVR AUC        99.87%
```

The verified dataset contains:

```text
Total Images         6,000

Normal               1,500
Ulcerative Colitis   1,500
Polyps               1,500
Esophagitis          1,500
```

The leakage-aware grouped split contains:

```text
Training             2,391
Validation           1,804
Test                 1,805
```

---

<div align="center">

# GI-Vision XAI



<br>

**Built as a research and AI decision-support prototype.**

**Not for clinical deployment.**

</div>
