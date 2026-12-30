from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QTabWidget, QTextBrowser, QVBoxLayout


MODEL_HTML = """
<h2>ResNet-18 baseline model (v1.0 preserved)</h2>
<p><b>Task:</b> Four-class GI endoscopy classification</p>
<p><b>Input:</b> 224 × 224 RGB &nbsp; <b>Checkpoint SHA-256:</b> verified at load time</p>
<p><b>Classes:</b> Normal, Ulcerative Colitis, Polyps, Esophagitis</p>
<h3>Verified test evaluation (duplicate-grouped split, n = 1,805)</h3>
<table cellspacing='8'>
<tr><td>Test accuracy</td><td><b>97.06%</b></td></tr>
<tr><td>Macro F1</td><td><b>96.98%</b></td></tr>
<tr><td>Macro sensitivity</td><td><b>96.98%</b></td></tr>
<tr><td>Macro specificity</td><td><b>99.03%</b></td></tr>
<tr><td>Macro OVR AUC</td><td><b>99.87%</b></td></tr>
</table>
<p><b>Audit disclosure:</b> The saved checkpoint records epoch 5 (val macro F1 = 0.9682), while training_history.csv shows epoch 6 reached val macro F1 = 0.9690. The original checkpoint is preserved untouched as the historical baseline.</p>
<p>Principal error: 34 Ulcerative Colitis images predicted as Polyps (44 total UC false negatives: 34 Polyps, 9 Normal, 1 Esophagitis).</p>
"""

DATASET_HTML = """
<h2>Dataset</h2>
<p><b>Total images:</b> 6,000 &nbsp; <b>Classes:</b> 4 &nbsp; <b>Images per class:</b> 1,500</p>
<p>Duplicate and near-duplicate analysis informed a connected-component, leakage-aware grouped split:</p>
<ul><li>Training: 2,391</li><li>Validation: 1,804</li><li>Test: 1,805</li></ul>
<p>This is image-level evaluation. Patient identifiers were unavailable, so patient-level leakage cannot be ruled out. No external clinical or prospective validation has been performed.</p>
"""

LIMITS_HTML = """
<h2>Limitations and intended use</h2>
<ul>
<li>Research and decision-support prototype only — not a medical diagnosis.</li>
<li>Four-class image classification; not cancer detection.</li>
<li>No patient-level or external clinical validation.</li>
<li>Model confidence is raw softmax unless temperature scaling is fitted on a held-out calibration dataset.</li>
<li>Image-quality gate uses deterministic heuristics, not a clinically validated OOD detector.</li>
<li>Grad-CAM, Grad-CAM++, and Occlusion Sensitivity show model influence, not clinical lesion localization.</li>
</ul>
"""


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About GI-Vision XAI v2.0")
        self.resize(740, 620)
        title = QLabel("GI-Vision XAI v2.0")
        title.setObjectName("dialogTitle")
        logo = QLabel()
        logo_path = Path(__file__).resolve().parents[1] / "assets" / "logo.png"
        logo.setPixmap(
            QPixmap(str(logo_path)).scaled(
                64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )
        heading = QHBoxLayout()
        heading.addWidget(logo)
        heading.addWidget(title)
        heading.addStretch()
        tabs = QTabWidget()
        for name, html in [("Model", MODEL_HTML), ("Dataset", DATASET_HTML), ("Limitations", LIMITS_HTML)]:
            browser = QTextBrowser()
            browser.setHtml(html)
            browser.setOpenExternalLinks(True)
            tabs.addTab(browser, name)
        layout = QVBoxLayout(self)
        layout.addLayout(heading)
        layout.addWidget(tabs)
