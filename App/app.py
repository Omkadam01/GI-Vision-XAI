from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFontDatabase, QIcon
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from App.ui.main_window import MainWindow


def self_test() -> int:
    """Exercise the bundled checkpoint, inference, and XAI without patient data."""
    import numpy as np
    from PIL import Image
    from Evaluation.inference import predict_image
    from Evaluation.model_loader import load_model
    from Evaluation.xai import generate_gradcam

    axis = np.linspace(24, 224, 224, dtype=np.uint8)
    grid_x, grid_y = np.meshgrid(axis, axis)
    synthetic = np.dstack((grid_y, grid_x, np.full((224, 224), 96, dtype=np.uint8)))
    image = Image.fromarray(synthetic, "RGB")
    bundle = load_model(device="cpu")
    result = predict_image(image, bundle)
    xai = generate_gradcam(image, bundle, result["predicted_index"])
    assert len(result["probabilities"]) == 4
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-5
    assert xai["overlay"].shape == (224, 224, 3)
    return 0


def main() -> int:
    application = QApplication(sys.argv)
    application.setApplicationName("GI-Vision XAI")
    # PyInstaller extracts one-file resources below sys._MEIPASS. In source
    # runs, resources live below the repository's App directory.
    bundle_root = Path(getattr(sys, "_MEIPASS", PROJECT_ROOT))
    assets_dir = bundle_root / "App" / "assets"
    icon_path = assets_dir / "logo.ico"
    if icon_path.exists():
        application.setWindowIcon(QIcon(str(icon_path)))
    windows_font = Path("C:/Windows/Fonts/segoeui.ttf")
    if windows_font.exists():
        QFontDatabase.addApplicationFont(str(windows_font))
    style_path = assets_dir / "style.qss"
    if not style_path.exists():
        raise RuntimeError(f"Application resource is missing: {style_path}")
    application.setStyleSheet(style_path.read_text(encoding="utf-8"))
    window = MainWindow()
    window.show()
    if "--gui-smoke-test" in sys.argv:
        QTimer.singleShot(3000, application.quit)
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(self_test() if "--self-test" in sys.argv else main())
