from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QVBoxLayout,
)

from Evaluation.xai_advanced import (
    generate_gradcam,
    generate_gradcam_pp,
    generate_occlusion_sensitivity,
    render_overlay,
)


def array_pixmap(array: np.ndarray) -> QPixmap:
    data = np.ascontiguousarray(array.astype(np.uint8))
    height, width, channels = data.shape
    image = QImage(data.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image)


class XAIImage(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("xaiImageCard")
        self.title_label = QLabel(title)
        self.title_label.setObjectName("sectionTitle")
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setMinimumSize(300, 260)
        layout = QVBoxLayout(self)
        layout.addWidget(self.title_label)
        layout.addWidget(self.image, 1)

    def set_array(self, array: np.ndarray):
        pixmap = array_pixmap(array)
        self.image.setPixmap(
            pixmap.scaled(
                self.image.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )


class XAIWindow(QDialog):
    def __init__(self, result: dict, xai: dict, parent=None, bundle=None):
        super().__init__(parent)
        self.setWindowTitle("GI-Vision XAI v2.0 — Explainability Studio")
        self.setMinimumSize(1020, 660)
        self.resize(1200, 760)
        self.result = result
        self.xai = xai
        self.bundle = bundle

        heading = QLabel("Explainability Studio — Model Influence Visualization")
        heading.setObjectName("dialogTitle")
        self.subtitle = QLabel(
            f"Predicted class: <b>{result['predicted_class']}</b>   •   "
            f"Model confidence: <b>{result['confidence']:.1%}</b>   •   "
            f"Method: <b>{xai.get('method', 'Grad-CAM')}</b>"
        )

        # Interactive controls
        controls = QHBoxLayout()
        controls.setSpacing(12)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Grad-CAM", "Grad-CAM++", "Occlusion Sensitivity"])
        self.class_combo = QComboBox()
        class_names = list(result["probabilities"].keys())
        self.class_combo.addItems(class_names)
        self.class_combo.setCurrentIndex(int(result.get("predicted_index", 0)))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(["jet", "turbo", "inferno", "viridis"])
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setValue(42)
        self.opacity_slider.setFixedWidth(140)
        self.opacity_label = QLabel("42%")

        recompute_btn = QPushButton("Recompute")
        recompute_btn.setObjectName("primaryButton")
        recompute_btn.setEnabled(bundle is not None and "image" in result)
        recompute_btn.clicked.connect(self._recompute)

        controls.addWidget(QLabel("Method:"))
        controls.addWidget(self.method_combo)
        controls.addWidget(QLabel("Class:"))
        controls.addWidget(self.class_combo)
        controls.addWidget(QLabel("Colormap:"))
        controls.addWidget(self.cmap_combo)
        controls.addWidget(QLabel("Opacity:"))
        controls.addWidget(self.opacity_slider)
        controls.addWidget(self.opacity_label)
        controls.addStretch()
        controls.addWidget(recompute_btn)

        self.original_card = XAIImage("Original image")
        self.heatmap_card = XAIImage(f"{xai.get('method', 'Grad-CAM')} heatmap")
        self.overlay_card = XAIImage("Influence overlay")

        grid = QGridLayout()
        grid.setSpacing(16)
        grid.addWidget(self.original_card, 0, 0)
        grid.addWidget(self.heatmap_card, 0, 1)
        grid.addWidget(self.overlay_card, 0, 2)

        explanation = QLabel(
            "Highlighted regions indicate image areas that influenced the selected class score. "
            "Saliency maps visualize model influence and are NOT validated clinical lesion localization or diagnosis."
        )
        explanation.setObjectName("xaiExplanation")
        explanation.setWordWrap(True)

        close = QPushButton("Close studio")
        close.clicked.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)
        layout.addWidget(heading)
        layout.addWidget(self.subtitle)
        layout.addLayout(controls)
        layout.addLayout(grid, 1)
        layout.addWidget(explanation)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)

        self.opacity_slider.valueChanged.connect(self._update_blend)
        self.cmap_combo.currentTextChanged.connect(self._update_blend)
        self._render_current()

    def _render_current(self):
        self.original_card.set_array(self.xai["original"])
        self.heatmap_card.title_label.setText(f"{self.xai.get('method', 'Grad-CAM')} heatmap")
        self.heatmap_card.set_array(self.xai["heatmap"])
        self.overlay_card.set_array(self.xai["overlay"])

    def _update_blend(self):
        alpha = self.opacity_slider.value() / 100.0
        self.opacity_label.setText(f"{self.opacity_slider.value()}%")
        if "cam" in self.xai:
            colored, overlay = render_overlay(
                self.xai["original"],
                self.xai["cam"],
                alpha=alpha,
                colormap=self.cmap_combo.currentText(),
            )
            self.xai["heatmap"] = colored
            self.xai["overlay"] = overlay
            self._render_current()

    def _recompute(self):
        if not self.bundle or "image" not in self.result:
            return
        method = self.method_combo.currentText()
        target_idx = self.class_combo.currentIndex()
        alpha = self.opacity_slider.value() / 100.0
        cmap = self.cmap_combo.currentText()
        if method == "Grad-CAM":
            self.xai = generate_gradcam(self.result["image"], self.bundle, target_idx, alpha=alpha, colormap=cmap)
        elif method == "Grad-CAM++":
            self.xai = generate_gradcam_pp(self.result["image"], self.bundle, target_idx, alpha=alpha, colormap=cmap)
        else:
            self.xai = generate_occlusion_sensitivity(
                self.result["image"], self.bundle, target_idx, alpha=alpha, colormap=cmap
            )
        self.subtitle.setText(
            f"Target class: <b>{self.xai['target_class']}</b>   •   "
            f"Method: <b>{self.xai['method']}</b>   •   "
            f"Layer: <b>{self.xai.get('target_layer', 'layer4[-1].conv2')}</b>"
        )
        self._render_current()
