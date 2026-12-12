import pandas as pd

from src.ghosthunt import BEHAVIOR_FIELDS, engineer_features, heuristic_review


def test_emscad_feature_engineering_has_original_twenty_signals():
    frame = engineer_features(pd.DataFrame([{
        "title": "URGENT! no experience needed", "description": "Make money fast! contact hello@example.org",
        "salary_range": "competitive", "has_company_logo": 0, "has_questions": 0,
        "employment_type": "Full-time", "required_experience": "Entry level",
        "required_education": "Bachelor's Degree", "function": "Sales", "industry": "Retail",
        "location": "US, NY"}]))
    assert len(BEHAVIOR_FIELDS) == 20
    assert frame.loc[0, "scam_keyword_count"] >= 2
    assert frame.loc[0, "has_email_in_desc"] == 1
    assert frame.loc[0, "vague_salary"] == 1


def test_heuristic_preview_returns_evidence_and_clear_disclaimer():
    report = heuristic_review({"title": "Earn money fast!!!", "description": "No experience needed. Be your own boss."})
    assert report["review_score"] > 0
    assert report["evidence"]
    assert "not a fraud determination" in report["disclaimer"]
