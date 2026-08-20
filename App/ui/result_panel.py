from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QVBoxLayout, QWidget


class ProbabilityRow(QWidget):
    def __init__(self, name: str):
        super().__init__()
        self.name = QLabel(name)
        self.name.setMinimumWidth(145)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.value = QLabel("—")
        self.value.setMinimumWidth(54)
        self.value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.name)
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.value)

    def set_probability(self, probability: float):
        self.bar.setValue(round(probability * 1000))
        self.value.setText(f"{probability:.1%}")

    def reset(self):
        self.bar.setValue(0)
        self.value.setText("—")


class ResultPanel(QFrame):
    def __init__(self, class_names: list[str]):
        super().__init__()
        self.setObjectName("resultCard")
        title = QLabel("AI analysis")
        title.setObjectName("cardTitle")
        eyebrow = QLabel("PREDICTED FINDING")
        eyebrow.setObjectName("eyebrow")
        self.prediction = QLabel("Awaiting analysis")
        self.prediction.setObjectName("prediction")
        confidence_label = QLabel("Model confidence")
        confidence_label.setObjectName("muted")
        self.confidence = QLabel("—")
        self.confidence.setObjectName("confidence")
        confidence_note = QLabel("Model confidence is not clinical certainty.")
        confidence_note.setObjectName("confidenceNote")
        probability_title = QLabel("Class probabilities")
        probability_title.setObjectName("sectionTitle")
        self.rows = {name: ProbabilityRow(name) for name in class_names}
        self.interpretation = QLabel("Upload an image to begin.")
        self.interpretation.setObjectName("interpretation")
        self.interpretation.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(26, 22, 26, 22)
        layout.setSpacing(12)
        layout.addWidget(title)
        layout.addSpacing(8)
        layout.addWidget(eyebrow)
        layout.addWidget(self.prediction)
        layout.addWidget(confidence_label)
        layout.addWidget(self.confidence)
        layout.addWidget(confidence_note)
        layout.addSpacing(10)
        layout.addWidget(probability_title)
        for row in self.rows.values():
            layout.addWidget(row)
        layout.addSpacing(10)
        layout.addWidget(self.interpretation)
        layout.addStretch()

    def set_result(self, result: dict):
        self.prediction.setText(result["predicted_class"])
        self.confidence.setText(f"{result['confidence']:.1%}")
        for name, value in result["probabilities"].items():
            self.rows[name].set_probability(value)
        predicted = result["predicted_class"]
        finding = (
            "No abnormal finding detected by this four-class model."
            if predicted == "Normal"
            else f"The model identified visual patterns associated with {predicted}."
        )
        self.interpretation.setText(
            finding + " This output is for research/decision-support purposes and is not a medical diagnosis."
        )

    def reset(self):
        self.prediction.setText("Awaiting analysis")
        self.confidence.setText("—")
        for row in self.rows.values():
            row.reset()
        self.interpretation.setText("Upload an image to begin.")
