def score(
    ocr_confidence,
    anomaly_score,
    face_similarity,
    cross_document=None,
    validation_result=None,
):
    # Unknown inputs contribute no fabricated measurement. Their absence is
    # disclosed in the explanation rather than treated as a clean finding.
    ocr = None if ocr_confidence is None else max(0, min(1, ocr_confidence))
    anomaly = None if anomaly_score is None else max(0, min(1, anomaly_score))

    risk = (anomaly * 60) if anomaly is not None else 0
    reasons = []

    if anomaly is not None and anomaly > 0.4:
        reasons.append(
            f"Anomaly indicators detected (score={anomaly:.2f})."
        )

    if ocr is not None:
        risk += (1 - ocr) * 25

    if ocr is not None and ocr < 0.6:
        reasons.append(
            f"Low OCR confidence ({ocr:.2f})."
        )

    # Face verification risk.
    if face_similarity is not None:
        face = max(0, min(1, face_similarity))

        if face < 0.4:
            risk += 50
            reasons.append(
                f"Very low face similarity ({face:.2f})."
            )
        elif face < 0.6:
            risk += 30
            reasons.append(
                f"Low face similarity ({face:.2f})."
            )
        elif face < 0.75:
            risk += 15
            reasons.append(
                f"Moderate face similarity ({face:.2f})."
            )

    # Cross-document identity consistency risk.
    if cross_document and cross_document.get("performed"):
        mismatches = cross_document.get("mismatches", [])
        mismatch_count = len(mismatches)

        cross_document_risk = min(60, mismatch_count * 15)
        risk += cross_document_risk

        if mismatch_count:
            reasons.append(
                f"Cross-document verification found "
                f"{mismatch_count} mismatch(es)."
            )

            for mismatch in mismatches[:4]:
                reasons.append(mismatch)

    # Document intelligence & validation findings (bounded; uncertainty adds 0 risk).
    validation_findings = (validation_result or {}).get("findings") or []
    high_risk_findings = [
        f for f in validation_findings if f.get("category") == "HIGH_RISK_INDICATOR"
    ]
    review_findings = [
        f for f in validation_findings if f.get("category") == "REVIEW_REQUIRED"
    ]

    if high_risk_findings:
        risk += min(30, len(high_risk_findings) * 15)
        for f in high_risk_findings[:3]:
            reasons.append(f.get("message", f.get("code", "Validation indicator")))

    if review_findings:
        risk += min(15, len(review_findings) * 5)
        for f in review_findings[:2]:
            reasons.append(f.get("message", f.get("code", "Review indicator")))

    value = int(max(0, min(100, risk)))

    has_measurement = any(value is not None for value in (ocr, anomaly, face_similarity))
    has_validation_evidence = bool(validation_findings)
    classification = (
        "REVIEW_REQUIRED"
        if not has_measurement and not has_validation_evidence
        else
        "LOW_RISK"
        if value <= 30
        else "REVIEW_REQUIRED"
        if value <= 70
        else "HIGH_RISK"
    )

    return {
        "risk_score": value,
        "classification": classification,
        "explanations": {
            "anomaly_score": anomaly_score if anomaly_score is not None else anomaly,
            "ocr_confidence": ocr,
            "ocr_measurement_status": "UNAVAILABLE" if ocr is None else "AVAILABLE",
            "anomaly_measurement_status": "UNAVAILABLE" if anomaly is None else "AVAILABLE",
            "face_similarity": face_similarity,
            "cross_document": cross_document,
            "validation_status": (validation_result or {}).get("overall_status"),
            "reasons": reasons,
            "note": (
                "Prototype heuristic score for hackathon demonstration; "
                "not a legally authoritative decision."
            ),
        },
    }
