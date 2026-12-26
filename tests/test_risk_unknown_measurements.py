from backend.app.services.risk_engine import score


def test_missing_ocr_and_anomaly_remain_unknown_not_clean_measurements():
    result = score(
        ocr_confidence=None,
        anomaly_score=None,
        face_similarity=None,
    )
    explanation = result["explanations"]
    assert explanation["ocr_confidence"] is None
    assert explanation["anomaly_score"] is None
    assert explanation["ocr_measurement_status"] == "UNAVAILABLE"
    assert explanation["anomaly_measurement_status"] == "UNAVAILABLE"
    assert result["classification"] == "REVIEW_REQUIRED"
    assert not any("Low OCR" in reason or "Anomaly indicators" in reason for reason in explanation["reasons"])


def test_measured_negative_findings_still_increase_risk():
    clean = score(ocr_confidence=1.0, anomaly_score=0.0, face_similarity=None)
    suspicious = score(ocr_confidence=1.0, anomaly_score=0.8, face_similarity=None)
    assert suspicious["risk_score"] > clean["risk_score"]
    assert suspicious["explanations"]["anomaly_measurement_status"] == "AVAILABLE"
