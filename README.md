# GI-Vision XAI

GI-Vision XAI is a research and AI decision-support prototype for four-class gastrointestinal endoscopy image classification: Normal, Ulcerative Colitis, Polyps, and Esophagitis. It combines a frozen ResNet-18 classifier, class probabilities, Grad-CAM model-influence visualization, and a standalone Windows desktop application.

## Overview

The project covers dataset auditing, duplicate-aware evaluation, model assessment, explainability, and deployment. It does not retrain when the application runs.

## Objectives

- Audit the full dataset and identify leakage risks.
- Evaluate a deployable four-class model beyond accuracy alone.
- Expose model-influence regions without claiming clinical localization.
- Provide a professional standalone research interface.

## Dataset

The verified collection contains 6,000 images, with 1,500 images in each class. Duplicate and near-duplicate analysis informed a leakage-aware grouped split: 2,391 training, 1,804 validation, and 1,805 test images.

## Dataset Availability

Dataset access is restricted. The raw gastrointestinal endoscopy images used in this project were obtained through a hospital-based research source and are not redistributed in this repository. Access is subject to the permissions, data-use conditions, institutional policies, and applicable ethical/privacy requirements of the original data source.

This is an image-level duplicate-grouped evaluation, not patient-level validation.

## Methodology

RGB images are resized to 224 x 224 and normalized using ImageNet statistics. The final ResNet-18 checkpoint is loaded strictly and evaluated in inference mode. Grad-CAM targets `layer4[-1].conv2`.

## Model and Results

| Metric | Duplicate-grouped test result |
|---|---:|
| Accuracy | 97.06% |
| Macro F1 | 96.98% |
| Macro sensitivity | 96.98% |
| Macro specificity | 99.03% |
| Macro OVR AUC | 99.87% |

The main confusion was Ulcerative Colitis predicted as Polyps. These are research results, not clinical diagnostic performance.

## Explainable AI

Grad-CAM displays regions that influenced a model score. It is not lesion localization, proof of disease, or a clinical explanation.

## Desktop Application

The PySide6 interface provides a fixed image viewport, prediction, raw model confidence, four probability bars, an XAI view, PDF/JSON export, and a visible medical disclaimer.

## Application Workflow

Upload -> Preview -> Analyze -> Review probabilities -> View XAI -> Save -> Reset

## Repository Structure

- `Dataset/`: restricted-data description and dataset audit report
- `Models/`: final checkpoint and configuration
- `Evaluation/`: reusable loading, preprocessing, inference, and XAI code
- `Outputs/`: verified aggregate evaluation artifacts
- `Documentation/`: final project report and presentation
- `App/`: source application and standalone Windows executable

## Installation / Source Usage

Install `requirements.txt`, then run `python App/app.py` from the repository root.

## Standalone Windows Application

Double-click `App/GI-Vision-XAI.exe` on 64-bit Windows 10/11. Python and separate ML-library installation are not required.

## Limitations

No patient-level, external, prospective, multi-center, or clinical validation was performed. Raw softmax confidence is uncalibrated. Dataset and acquisition shortcuts may influence predictions.

## Disclaimer

**RESEARCH / DECISION-SUPPORT PROTOTYPE.** This system is not a validated cancer detection or diagnostic system and is not a substitute for professional medical assessment.
