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
        self.value.setMinimumWidth(56)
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

        conf_row = QHBoxLayout()
        confidence_label = QLabel("Model confidence")
        confidence_label.setObjectName("muted")
        self.confidence = QLabel("—")
        self.confidence.setObjectName("confidence")
        conf_row.addWidget(confidence_label)
        conf_row.addStretch()
        conf_row.addWidget(self.confidence)

        confidence_note = QLabel("Raw softmax output is uncalibrated and is not clinical certainty.")
        confidence_note.setObjectName("confidenceNote")
        confidence_note.setWordWrap(True)

        # Quality & Uncertainty Gate summary cards (v2.0)
        gate_row = QHBoxLayout()
        gate_row.setSpacing(8)
        self.quality_badge = QLabel("Quality: —")
        self.quality_badge.setObjectName("badgeNeutral")
        self.quality_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.decision_badge = QLabel("Review: —")
        self.decision_badge.setObjectName("badgeNeutral")
        self.decision_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        gate_row.addWidget(self.quality_badge, 1)
        gate_row.addWidget(self.decision_badge, 1)

        self.uncertainty_detail = QLabel("Entropy: —   •   Top-2 margin: —")
        self.uncertainty_detail.setObjectName("muted")
        self.uncertainty_detail.setWordWrap(True)

        probability_title = QLabel("Class probabilities")
        probability_title.setObjectName("sectionTitle")
        self.rows = {name: ProbabilityRow(name) for name in class_names}

        self.interpretation = QLabel("Upload an image to begin.")
        self.interpretation.setObjectName("interpretation")
        self.interpretation.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(10)
        layout.addWidget(title)
        layout.addWidget(eyebrow)
        layout.addWidget(self.prediction)
        layout.addLayout(conf_row)
        layout.addWidget(confidence_note)
        layout.addLayout(gate_row)
        layout.addWidget(self.uncertainty_detail)
        layout.addSpacing(4)
        layout.addWidget(probability_title)
        for row in self.rows.values():
            layout.addWidget(row)
        layout.addSpacing(6)
        layout.addWidget(self.interpretation)
        layout.addStretch()

    def _style_badge(self, label: QLabel, text: str, obj_name: str):
        label.setText(text)
        label.setObjectName(obj_name)
        label.style().unpolish(label)
        label.style().polish(label)

    def set_result(self, result: dict):
        self.prediction.setText(result["predicted_class"])
        self.confidence.setText(f"{result['confidence']:.1%}")
        for name, value in result["probabilities"].items():
            self.rows[name].set_probability(value)

        quality = result.get("quality")
        if quality:
            q_status = quality["status"]
            q_score = quality["overall_score"]
            q_style = {
                "pass": "badgePass",
                "warning": "badgeWarning",
                "reject": "badgeReject",
            }.get(q_status, "badgeNeutral")
            self._style_badge(self.quality_badge, f"Quality: {q_status.upper()} ({q_score:.0f}/100)", q_style)
        else:
            self._style_badge(self.quality_badge, "Quality: N/A", "badgeNeutral")

        unc = result.get("uncertainty")
        if unc:
            d_status = unc["decision_status"]
            d_label = {
                "standard": "Standard",
                "review_recommended": "Review rec.",
                "abstain": "Abstain",
            }.get(d_status, d_status)
            d_style = {
                "standard": "badgePass",
                "review_recommended": "badgeWarning",
                "abstain": "badgeReject",
            }.get(d_status, "badgeNeutral")
            self._style_badge(self.decision_badge, f"Gate: {d_label}", d_style)
            self.uncertainty_detail.setText(
                f"Norm. entropy: {unc['normalized_entropy']:.2f}   •   "
                f"Top-2 margin: {unc['top2_margin']:.1%}"
            )
            notes = unc.get("reasons") or []
        else:
            self._style_badge(self.decision_badge, "Gate: N/A", "badgeNeutral")
            self.uncertainty_detail.setText("Entropy: —   •   Top-2 margin: —")
            notes = []

        predicted = result["predicted_class"]
        if unc and unc["decision_status"] == "abstain":
            finding = "Model abstained from automated interpretation due to high uncertainty or failed image quality. Manual expert review is required."
        else:
            finding = (
                "No abnormal finding detected by this four-class model."
                if predicted == "Normal"
                else f"The model identified visual patterns associated with {predicted}."
            )
        extra = f" {' '.join(notes)}" if notes else ""
        self.interpretation.setText(
            f"{finding}{extra} Research/decision-support output only — not a medical diagnosis."
        )

    def reset(self):
        self.prediction.setText("Awaiting analysis")
        self.confidence.setText("—")
        self._style_badge(self.quality_badge, "Quality: —", "badgeNeutral")
        self._style_badge(self.decision_badge, "Gate: —", "badgeNeutral")
        self.uncertainty_detail.setText("Entropy: —   •   Top-2 margin: —")
        for row in self.rows.values():
            row.reset()
        self.interpretation.setText("Upload an image to begin.")
