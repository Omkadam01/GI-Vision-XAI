from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import QObject, QThread, Signal, Slot, Qt
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QStatusBar, QVBoxLayout, QWidget,
)

from Evaluation.inference import predict_image
from Evaluation.model_loader import ModelBundle, ModelLoadError, load_model
from Evaluation.xai import generate_gradcam
from .about_dialog import AboutDialog
from .image_panel import ImagePanel
from .result_panel import ResultPanel
from .summary_dialog import save_result
from .xai_panel import XAIWindow


class AnalysisWorker(QObject):
    finished = Signal(dict, object)
    failed = Signal(str)

    def __init__(self, path: str, bundle: ModelBundle):
        super().__init__()
        self.path, self.bundle = path, bundle

    @Slot()
    def run(self):
        try:
            result = predict_image(self.path, self.bundle, include_diagnostics=True)
            try:
                xai = generate_gradcam(self.path, self.bundle, result["predicted_index"])
            except Exception:
                xai = None
            self.finished.emit(result, xai)
        except Exception:
            self.failed.emit("Unable to analyze this image. Please try another image.")


class MainWindow(QMainWindow):
    def __init__(self, model_dir: Path | None = None):
        super().__init__()
        self.setWindowTitle("GI-Vision XAI v2.0")
        self.setMinimumSize(1120, 740)
        self.resize(1360, 880)
        self.image_path: str | None = None
        self.result: dict | None = None
        self.xai: dict | None = None
        self.bundle: ModelBundle | None = None
        self.thread: QThread | None = None
        self._build_ui()
        self._load_model(model_dir)

    def _build_ui(self):
        about_action = QAction("Model & dataset information", self)
        about_action.triggered.connect(lambda: AboutDialog(self).exec())
        self.menuBar().addMenu("Information").addAction(about_action)

        shell = QWidget()
        outer = QVBoxLayout(shell)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame()
        header.setObjectName("header")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(32, 18, 32, 18)
        logo = QLabel()
        logo_path = Path(__file__).resolve().parents[1] / "assets" / "logo.png"
        logo.setPixmap(
            QPixmap(str(logo_path)).scaled(
                64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
        )
        logo.setFixedSize(70, 70)
        header_layout.addWidget(logo)
        brand = QVBoxLayout()
        title = QLabel("GI-Vision XAI v2.0")
        title.setObjectName("appTitle")
        subtitle = QLabel("Uncertainty-Aware, Quality-Gated Gastrointestinal Endoscopy Assessment")
        subtitle.setObjectName("appSubtitle")
        brand.addWidget(title)
        brand.addWidget(subtitle)
        case_label = QLabel("Optional case ID")
        case_label.setObjectName("mutedLight")
        self.case_id = QLineEdit()
        self.case_id.setPlaceholderText("e.g., research-001")
        self.case_id.setMaximumWidth(240)
        header_layout.addLayout(brand)
        header_layout.addStretch()
        header_layout.addWidget(case_label)
        header_layout.addWidget(self.case_id)
        outer.addWidget(header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        content = QVBoxLayout(body)
        content.setContentsMargins(28, 22, 28, 22)
        content.setSpacing(18)

        disclaimer = QLabel(
            "<b>RESEARCH / DECISION-SUPPORT PROTOTYPE</b><br>"
            "Four-class GI endoscopy image assessment with heuristic quality gating, uncertainty estimation, "
            "and multi-method explainability. Not a validated diagnostic system or substitute for expert review."
        )
        disclaimer.setObjectName("disclaimer")
        disclaimer.setWordWrap(True)
        content.addWidget(disclaimer)

        main = QHBoxLayout()
        main.setSpacing(18)
        self.image_panel = ImagePanel()
        self.result_panel = ResultPanel(["Normal", "Ulcerative Colitis", "Polyps", "Esophagitis"])
        main.addWidget(self.image_panel, 3)
        main.addWidget(self.result_panel, 2)
        content.addLayout(main, 1)

        actions = QHBoxLayout()
        self.analyze_button = QPushButton("Analyze image")
        self.analyze_button.setObjectName("primaryButton")
        self.xai_button = QPushButton("Explainability Studio")
        self.save_button = QPushButton("Save report")
        self.clear_button = QPushButton("Analyze another image")
        actions.addStretch()
        for button in [self.analyze_button, self.xai_button, self.save_button, self.clear_button]:
            actions.addWidget(button)
        content.addLayout(actions)

        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self.setCentralWidget(shell)
        self.setStatusBar(QStatusBar())

        self.image_panel.image_selected.connect(self.select_image)
        self.analyze_button.clicked.connect(self.analyze)
        self.xai_button.clicked.connect(self.show_xai)
        self.save_button.clicked.connect(self.save)
        self.clear_button.clicked.connect(self.clear)
        self._set_action_state(False, False)

    def _load_model(self, model_dir):
        self.statusBar().showMessage("Loading and verifying AI model…")
        try:
            self.bundle = load_model(model_dir, verify_checksum=True)
            self.statusBar().showMessage(
                f"Ready • {self.bundle.device.type.upper()} inference • SHA-256 verified"
            )
        except ModelLoadError as exc:
            self.bundle = None
            self.statusBar().showMessage("Model unavailable")
            QMessageBox.warning(self, "Model unavailable", str(exc))

    def _set_action_state(self, image_loaded: bool, complete: bool):
        self.analyze_button.setEnabled(image_loaded and self.bundle is not None)
        self.xai_button.setEnabled(complete and self.xai is not None)
        self.save_button.setEnabled(complete)
        self.clear_button.setEnabled(image_loaded or complete)

    @Slot(str)
    def select_image(self, path: str):
        try:
            if Path(path).suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                raise ValueError
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                if min(image.size) < 32:
                    raise ValueError("The image is too small. Minimum supported dimension is 32 pixels.")
            self.image_panel.show_image(path)
            self.image_path = path
            self.result = self.xai = None
            self.result_panel.reset()
            self._set_action_state(True, False)
            self.statusBar().showMessage("Image loaded • Ready to analyze")
        except ValueError as exc:
            message = str(exc) or "Please upload a valid gastrointestinal endoscopy image."
            QMessageBox.warning(self, "Invalid image", message)
        except Exception:
            QMessageBox.warning(self, "Invalid image", "Please upload a valid gastrointestinal endoscopy image.")

    def analyze(self):
        if not self.image_path or not self.bundle:
            return
        self._set_action_state(False, False)
        self.statusBar().showMessage("Running quality gate, inference, uncertainty & Grad-CAM…")
        self.thread = QThread(self)
        worker = AnalysisWorker(self.image_path, self.bundle)
        worker.moveToThread(self.thread)
        self.thread.started.connect(worker.run)
        worker.finished.connect(self.analysis_complete)
        worker.failed.connect(self.analysis_failed)
        worker.finished.connect(self.thread.quit)
        worker.failed.connect(self.thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()
        self._worker = worker

    @Slot(dict, object)
    def analysis_complete(self, result: dict, xai):
        self.result, self.xai = result, xai
        self.result_panel.set_result(result)
        self._set_action_state(True, True)
        if xai is None:
            self.statusBar().showMessage("Analysis complete • Explanation generation failed")
            QMessageBox.information(self, "XAI unavailable", "Prediction completed, but explanation generation failed.")
        else:
            q_status = result.get("quality", {}).get("status", "pass").upper()
            d_status = result.get("uncertainty", {}).get("decision_status", "standard")
            self.statusBar().showMessage(f"Analysis complete • Quality: {q_status} • Gate: {d_status}")

    @Slot(str)
    def analysis_failed(self, message: str):
        self._set_action_state(True, False)
        self.statusBar().showMessage("Analysis failed")
        QMessageBox.warning(self, "Analysis failed", message)

    def show_xai(self):
        if self.result and self.xai:
            XAIWindow(self.result, self.xai, self, bundle=self.bundle).exec()

    def save(self):
        if self.result:
            sha = self.bundle.checkpoint_sha256 if self.bundle else ""
            save_result(self, self.result, self.case_id.text().strip(), self.xai is not None, xai=self.xai, checkpoint_sha256=sha)

    def clear(self):
        self.image_path = None
        self.result = self.xai = None
        self.image_panel.clear()
        self.result_panel.reset()
        self.case_id.clear()
        self._set_action_state(False, False)
        self.statusBar().showMessage("Ready")
