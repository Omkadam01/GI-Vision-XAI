from pathlib import Path
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QTabWidget, QTextBrowser, QVBoxLayout


MODEL_HTML = """
<h2>ResNet-18 model</h2>
<p><b>Task:</b> Four-class GI endoscopy classification</p>
<p><b>Input:</b> 224 × 224 RGB</p>
<p><b>Classes:</b> Normal, Ulcerative Colitis, Polyps, Esophagitis</p>
<h3>Research evaluation on the duplicate-grouped test set</h3>
<table cellspacing='8'>
<tr><td>Test accuracy</td><td><b>97.06%</b></td></tr>
<tr><td>Macro F1</td><td><b>96.98%</b></td></tr>
<tr><td>Macro sensitivity</td><td><b>96.98%</b></td></tr>
<tr><td>Macro specificity</td><td><b>99.03%</b></td></tr>
<tr><td>Macro OVR AUC</td><td><b>99.87%</b></td></tr>
</table>
<p>These are research results and must not be interpreted as clinical performance.</p>
"""

DATASET_HTML = """
<h2>Dataset</h2>
<p><b>Total images:</b> 6,000 &nbsp; <b>Classes:</b> 4 &nbsp; <b>Images per class:</b> 1,500</p>
<p>The research audit detected exact and near-duplicate overlap in the supplied split. A connected-component,
duplicate-grouped leakage-aware split was therefore used:</p>
<ul><li>Training: 2,391</li><li>Validation: 1,804</li><li>Test: 1,805</li></ul>
<p>This is image-level evaluation. Patient identifiers were unavailable, so it is not patient-level validation.
No external clinical or prospective validation has been performed.</p>
"""

LIMITS_HTML = """
<h2>Limitations and intended use</h2>
<ul>
<li>Research and decision-support prototype only.</li>
<li>Four-class image classification; not cancer detection.</li>
<li>No patient-level or external clinical validation.</li>
<li>Model confidence is raw softmax confidence and not clinical certainty.</li>
<li>Grad-CAM represents model influence, not lesion localization.</li>
<li>Acquisition source, borders, text overlays, and image framing may influence predictions.</li>
</ul>
"""


class AboutDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About GI-Vision XAI")
        self.resize(720, 600)
        title = QLabel("GI-Vision XAI")
        title.setObjectName("dialogTitle")
        logo = QLabel()
        logo_path = Path(__file__).resolve().parents[1] / "assets" / "logo.png"
        logo.setPixmap(QPixmap(str(logo_path)).scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio,
                                                     Qt.TransformationMode.SmoothTransformation))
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
