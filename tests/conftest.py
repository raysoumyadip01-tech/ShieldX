import os
import sys
import types


os.environ.setdefault("JWT_SECRET_KEY", "test-secret-key-for-shieldx-pytest")
os.environ.setdefault("SARVAM_API_KEY", "test-sarvam-key-for-pytest")


def _install_ocr_stubs_if_missing():
    """Provide lightweight import stubs only when optional OCR packages are absent."""
    if "paddleocr" not in sys.modules:
        try:
            import paddleocr  # noqa: F401
        except ImportError:
            paddleocr_mod = types.ModuleType("paddleocr")

            class _StubPaddleOCR:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, **kwargs):
                    return []

            paddleocr_mod.PaddleOCR = _StubPaddleOCR
            sys.modules["paddleocr"] = paddleocr_mod

    if "sarvamai" not in sys.modules:
        try:
            import sarvamai  # noqa: F401
        except ImportError:
            sarvamai_mod = types.ModuleType("sarvamai")

            class _StubSarvamAI:
                def __init__(self, *args, **kwargs):
                    pass

            sarvamai_mod.SarvamAI = _StubSarvamAI
            sys.modules["sarvamai"] = sarvamai_mod

    if "skimage" not in sys.modules:
        try:
            import skimage  # noqa: F401
        except ImportError:
            skimage_mod = types.ModuleType("skimage")
            skimage_metrics = types.ModuleType("skimage.metrics")
            skimage_metrics.structural_similarity = lambda *args, **kwargs: 0.0
            skimage_mod.metrics = skimage_metrics
            sys.modules["skimage"] = skimage_mod
            sys.modules["skimage.metrics"] = skimage_metrics

    try:
        import cv2
        if not hasattr(cv2, "CascadeClassifier"):
            cv2.CascadeClassifier = lambda *args, **kwargs: None
        if not hasattr(cv2, "data"):
            cv2.data = types.SimpleNamespace(haarcascades="")
    except ImportError:
        pass


_install_ocr_stubs_if_missing()
