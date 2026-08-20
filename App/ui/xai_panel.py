from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QDialog, QFrame, QGridLayout, QLabel, QPushButton, QVBoxLayout


def array_pixmap(array: np.ndarray) -> QPixmap:
    data = np.ascontiguousarray(array.astype(np.uint8))
    height, width, channels = data.shape
    image = QImage(data.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image)


class XAIImage(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setObjectName("xaiImageCard")
        label = QLabel(title)
        label.setObjectName("sectionTitle")
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image.setFixedSize(340, 300)
        layout = QVBoxLayout(self)
        layout.addWidget(label)
        layout.addWidget(self.image, 1)

    def set_array(self, array: np.ndarray):
        pixmap = array_pixmap(array)
        self.image.setPixmap(
            pixmap.scaled(self.image.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        )


class XAIWindow(QDialog):
    def __init__(self, result: dict, xai: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("GI-Vision XAI — Model explanation")
        self.setFixedSize(1180, 720)
        heading = QLabel("Model influence visualization")
        heading.setObjectName("dialogTitle")
        subtitle = QLabel(
            f"Predicted class: <b>{result['predicted_class']}</b>   •   Model confidence: <b>{result['confidence']:.1%}</b>"
        )
        original = XAIImage("Original image")
        heatmap = XAIImage("Grad-CAM heatmap")
        overlay = XAIImage("Influence overlay")
        original.set_array(xai["original"])
        heatmap.set_array(xai["heatmap"])
        overlay.set_array(xai["overlay"])
        grid = QGridLayout()
        grid.setSpacing(16)
        grid.addWidget(original, 0, 0)
        grid.addWidget(heatmap, 0, 1)
        grid.addWidget(overlay, 0, 2)
        explanation = QLabel(
            "The highlighted regions indicate image areas that contributed to the model’s prediction. "
            "Grad-CAM is a visualization of model influence and is not a clinical localization or diagnosis."
        )
        explanation.setObjectName("xaiExplanation")
        explanation.setWordWrap(True)
        close = QPushButton("Close explanation")
        close.clicked.connect(self.accept)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 24, 26, 24)
        layout.addWidget(heading)
        layout.addWidget(subtitle)
        layout.addLayout(grid, 1)
        layout.addWidget(explanation)
        layout.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)
