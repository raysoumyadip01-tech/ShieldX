from pathlib import Path


def test_immediate_result_and_case_analysis_share_backend_evidence_renderer():
    source = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    assert "renderEvidenceBundle(liveEvidence)" in source
    assert "renderEvidenceBundle(evidence)" in source
    assert "r.backendResponse?.evidence" in source
    assert "Demo result" in source
    assert "Evidence unavailable." in source


def test_evidence_renderer_distinguishes_all_non_success_states():
    source = (Path(__file__).parents[1] / "frontend" / "index.html").read_text(encoding="utf-8")
    for state in ("UNAVAILABLE", "ERROR", "NOT_RUN", "NEGATIVE", "SUCCESS"):
        assert state in source

