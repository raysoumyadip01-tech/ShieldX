import os
from pathlib import Path

# Workaround for PaddlePaddle 3.x Windows CPU/oneDNN
# compatibility issue observed during local inference.
os.environ["FLAGS_enable_pir_api"] = "0"

from paddleocr import PaddleOCR


# Create the default English PaddleOCR engine once, and cache any additional
# language engines lazily if supported by the installed PaddleOCR models.
ocr_engine = PaddleOCR(
    lang="en",
    device="cpu",
    enable_mkldnn=False,
)
_PADDLE_ENGINES: dict[str, object] = {"en": ocr_engine}
SUPPORTED_PADDLE_LANGUAGES = {"en", "hi"}


def _get_paddle_engine(lang: str = "en"):
    normalized = (lang or "en").strip().lower()
    if normalized not in SUPPORTED_PADDLE_LANGUAGES:
        return None
    if normalized in _PADDLE_ENGINES:
        return _PADDLE_ENGINES[normalized]
    engine = PaddleOCR(
        lang=normalized,
        device="cpu",
        enable_mkldnn=False,
    )
    _PADDLE_ENGINES[normalized] = engine
    return engine


def run_paddle_ocr(image_path: str, lang: str = "en") -> dict:
    """
    Run PaddleOCR and return structured OCR information.

    Returns:
        success
        text
        lines
        average_confidence
        detected_text_regions
        language_used
        error
    """

    path = Path(image_path)

    if not path.exists():
        return {
            "success": False,
            "text": "",
            "lines": [],
            "average_confidence": None,
            "detected_text_regions": 0,
            "language_used": lang,
            "error": f"File not found: {image_path}",
        }

    try:
        engine = _get_paddle_engine(lang)
        if engine is None:
            return {
                "success": False,
                "text": "",
                "lines": [],
                "average_confidence": None,
                "detected_text_regions": 0,
                "language_used": lang,
                "error": f"PaddleOCR language '{lang}' is not supported by installed models.",
            }
        result = engine.predict(str(path))

        lines = []
        all_text = []
        confidence_values = []

        for page in result:
            data = page.json

            if not data:
                continue

            res = data.get("res", {})

            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            boxes = res.get("rec_boxes", [])

            for index, text in enumerate(texts):
                text = str(text).strip()

                if not text:
                    continue

                confidence = None

                if index < len(scores):
                    try:
                        confidence = float(scores[index])
                        confidence = max(
                            0.0,
                            min(1.0, confidence),
                        )

                        confidence_values.append(confidence)

                    except (ValueError, TypeError):
                        confidence = None

                box = None

                if index < len(boxes):
                    try:
                        box = [
                            int(value)
                            for value in boxes[index]
                        ]
                    except (ValueError, TypeError):
                        box = None

                lines.append(
                    {
                        "text": text,
                        "confidence": confidence,
                        "box": box,
                    }
                )

                all_text.append(text)

        average_confidence = None

        if confidence_values:
            average_confidence = (
                sum(confidence_values)
                / len(confidence_values)
            )

        return {
            "success": True,
            "text": "\n".join(all_text),
            "lines": lines,
            "average_confidence": average_confidence,
            "detected_text_regions": len(lines),
            "language_used": lang,
            "error": None,
        }

    except Exception as exc:
        return {
            "success": False,
            "text": "",
            "lines": [],
            "average_confidence": None,
            "detected_text_regions": 0,
            "language_used": lang,
            "error": str(exc),
        }