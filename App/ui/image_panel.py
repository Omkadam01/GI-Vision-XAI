from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent, QPixmap
from PySide6.QtWidgets import QFileDialog, QFrame, QLabel, QPushButton, QVBoxLayout


class ImagePanel(QFrame):
    image_selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("imageCard")
        self.setAcceptDrops(True)
        self._path: str | None = None
        title = QLabel("Endoscopy image")
        title.setObjectName("cardTitle")
        self.preview = QLabel("Drop an image here\n\nor choose a file from your computer")
        self.preview.setObjectName("imagePreview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Fixed viewport: source dimensions never control the window layout.
        self.preview.setFixedSize(620, 460)
        self.preview.setScaledContents(False)
        self.upload = QPushButton("Upload image")
        self.upload.setObjectName("primaryButton")
        self.upload.clicked.connect(self.choose_file)
        note = QLabel("Supported: JPG, JPEG, PNG, BMP  •  Minimum 32 × 32 px")
        note.setObjectName("muted")
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)
        layout.addWidget(title)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self.upload, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(note)

    def choose_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select GI endoscopy image", "", "Images (*.jpg *.jpeg *.png *.bmp)"
        )
        if path:
            self.image_selected.emit(path)

    def show_image(self, path: str):
        self._path = path
        pixmap = QPixmap(path)
        if pixmap.isNull():
            raise ValueError("Please upload a valid gastrointestinal endoscopy image.")
        self.preview.setPixmap(
            pixmap.scaled(
                self.preview.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def clear(self):
        self._path = None
        self.preview.clear()
        self.preview.setText("Drop an image here\n\nor choose a file from your computer")

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                self.image_selected.emit(path)
            else:
                self.image_selected.emit(path)
