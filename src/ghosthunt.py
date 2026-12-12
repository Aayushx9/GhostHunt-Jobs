"""GhostHunt fake-job analysis: interpretable features + optional TF-IDF/XGBoost."""
from __future__ import annotations

import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
BEHAVIOR_FIELDS = ["has_salary", "has_company_logo", "has_questions", "telecommuting",
                   "employment_type_enc", "experience_enc", "education_enc",
                   "has_function", "has_industry", "desc_len", "title_len", "profile_len",
                   "requirements_len", "scam_keyword_count", "vague_salary", "exclamation_count",
                   "caps_word_count", "has_email_in_desc", "url_count", "is_us"]
SCAM_PHRASES = ("unlimited earning", "be your own boss", "no experience needed",
                "work from home and get rich", "wire transfer", "cash immediately",
                "make money fast", "send your bank details", "work from home", "make money",
                "earn extra", "financial freedom", "join our team today", "immediate start",
                "training provided", "weekly pay", "no degree required", "flexible hours")


def _text(value) -> str:
    return "" if pd.isna(value) else str(value)


def engineer_features(postings: pd.DataFrame) -> pd.DataFrame:
    """Build text and transparent behavioral features from EMSCAD-like rows."""
    out = postings.copy()
    for field in TEXT_FIELDS:
        if field not in out:
            out[field] = ""
        out[field] = out[field].map(_text)
    combined = out[TEXT_FIELDS].agg(" ".join, axis=1)
    description = out.description
    company_profile = out.company_profile
    requirements = out.requirements
    out["combined_text"] = combined.str.replace(r"\s+", " ", regex=True).str.strip()
    out["full_text"] = out.combined_text.str.lower()
    salary = out.get("salary_range", pd.Series("", index=out.index)).map(_text)
    out["has_salary"] = salary.str.strip().ne("").astype(int)
    out["has_company_logo"] = pd.to_numeric(out.get("has_company_logo", pd.Series(0, index=out.index)), errors="coerce").fillna(0).astype(int)
    questions = out["has_questions"] if "has_questions" in out else pd.Series(0, index=out.index)
    out["has_questions"] = pd.to_numeric(questions, errors="coerce").fillna(0).astype(int)
    out["telecommuting"] = pd.to_numeric(out.get("telecommuting", pd.Series(0, index=out.index)), errors="coerce").fillna(0).astype(int)
    employment = {"Full-time": 0, "Part-time": 1, "Contract": 2, "Temporary": 3, "Other": 4, "": 5}
    experience = {"Not Applicable": 0, "Internship": 1, "Entry level": 2, "Associate": 3,
                  "Mid-Senior level": 4, "Director": 5, "Executive": 6, "": 7}
    education = {"Unspecified": 0, "High School or equivalent": 1, "Some College Coursework Completed": 2,
                 "Vocational": 3, "Associate's Degree": 4, "Bachelor's Degree": 5,
                 "Master's Degree": 6, "Professional": 7, "Doctorate": 8, "": 9}
    out["employment_type_enc"] = out.get("employment_type", pd.Series("", index=out.index)).map(_text).map(employment).fillna(5).astype(int)
    out["experience_enc"] = out.get("required_experience", pd.Series("", index=out.index)).map(_text).map(experience).fillna(7).astype(int)
    out["education_enc"] = out.get("required_education", pd.Series("", index=out.index)).map(_text).map(education).fillna(9).astype(int)
    out["has_function"] = out.get("function", pd.Series("", index=out.index)).map(_text).str.strip().ne("").astype(int)
    out["has_industry"] = out.get("industry", pd.Series("", index=out.index)).map(_text).str.strip().ne("").astype(int)
    out["desc_len"] = description.str.len()
    out["title_len"] = out.title.str.len()
    out["profile_len"] = company_profile.str.len()
    out["requirements_len"] = requirements.str.len()
    out["exclamation_count"] = out.combined_text.str.count("!")
    out["caps_word_count"] = out.combined_text.map(lambda s: sum(w.isupper() and len(w) > 2 for w in s.split()))
    out["has_email_in_desc"] = description.str.contains(r"[\w.%+-]+@[\w.-]+\.[A-Za-z]{2,}", regex=True, na=False).astype(int)
    out["url_count"] = description.str.count(r"https?://")
    out["is_us"] = out.get("location", pd.Series("", index=out.index)).map(_text).str.contains("US", case=False).astype(int)
    out["scam_keyword_count"] = out.full_text.map(lambda s: sum(1 for term in SCAM_PHRASES if term in s))
    out["vague_salary"] = salary.map(lambda s: int(bool(re.search(r"negotiable|competitive|tbd|doe|depends", s.lower()))))
    return out


def heuristic_review(posting: Mapping[str, object]) -> dict:
    """Evidence-led preview for examples; not a trained-model fraud verdict."""
    row = engineer_features(pd.DataFrame([dict(posting)])).iloc[0]
    cues = []
    if row.scam_keyword_count:
        cues.append(("promotional / advance-payment language", int(row.scam_keyword_count)))
    if row.desc_len < 120:
        cues.append(("very short description", int(row.desc_len)))
    if not row.profile_len:
        cues.append(("company profile absent", 1))
    if not row.has_salary:
        cues.append(("salary range absent", 1))
    if row.exclamation_count >= 3:
        cues.append(("repeated exclamation marks", int(row.exclamation_count)))
    score = min(100, 18 * len(cues) + 12 * min(int(row.scam_keyword_count), 3))
    return {"review_score": score, "level": "elevated review" if score >= 45 else "limited cues",
            "evidence": cues, "disclaimer": "Rule-based preview only; not a fraud determination."}


def build_model(seed: int = 42):
    """Build TF-IDF + behavioral XGBoost pipeline from the original approach."""
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install the project requirements for TF-IDF/XGBoost training") from exc
    transformer = ColumnTransformer([
        ("text", TfidfVectorizer(max_features=300, ngram_range=(1, 2), min_df=2), "full_text"),
        ("behavior", StandardScaler(), BEHAVIOR_FIELDS),
    ], remainder="drop", sparse_threshold=0.3)
    model = Pipeline([("features", transformer), ("classifier", XGBClassifier(
        n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.85,
        colsample_bytree=0.9, objective="binary:logistic", eval_metric="logloss",
        random_state=seed, n_jobs=4, scale_pos_weight=10))])
    return model


def train_model(postings: pd.DataFrame, label: str = "fraudulent", seed: int = 42):
    """Train and evaluate using a stratified held-out split; metrics are data-dependent."""
    if label not in postings:
        raise ValueError(f"Missing target column {label!r}")
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (average_precision_score, classification_report, roc_auc_score,
                                 confusion_matrix, roc_curve, precision_recall_curve)
    features = engineer_features(postings)
    y = pd.to_numeric(postings[label], errors="raise").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(features, y, test_size=0.2,
        random_state=seed, stratify=y)
    model = build_model(seed)
    prevalence_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    model.set_params(classifier__scale_pos_weight=prevalence_weight)
    model.fit(x_train, y_train)
    probability = model.predict_proba(x_test)[:, 1]
    prediction = probability >= 0.5
    from xgboost import XGBClassifier
    behavior_model = XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.06,
        subsample=0.85, colsample_bytree=0.9, objective="binary:logistic",
        eval_metric="logloss", random_state=seed, n_jobs=4,
        scale_pos_weight=prevalence_weight)
    behavior_model.fit(x_train[BEHAVIOR_FIELDS], y_train)
    behavior_probability = behavior_model.predict_proba(x_test[BEHAVIOR_FIELDS])[:, 1]
    model.behavior_model = behavior_model
    model.behavior_fields = BEHAVIOR_FIELDS
    metrics = {"roc_auc": float(roc_auc_score(y_test, probability)),
               "average_precision": float(average_precision_score(y_test, probability)),
               "classification_report": classification_report(y_test, prediction,
                   output_dict=True, zero_division=0), "confusion_matrix": confusion_matrix(y_test, prediction).tolist(),
               "roc": [roc_curve(y_test, probability)[0].tolist(), roc_curve(y_test, probability)[1].tolist()],
               "precision_recall": [precision_recall_curve(y_test, probability)[1].tolist(),
                                    precision_recall_curve(y_test, probability)[0].tolist()],
               "behavioral_roc_auc": float(roc_auc_score(y_test, behavior_probability)),
               "behavioral_average_precision": float(average_precision_score(y_test, behavior_probability)),
               "n_train": len(x_train), "n_test": len(x_test),
               "scale_pos_weight": prevalence_weight}
    return model, metrics


def predict_posting(model, posting: Mapping[str, object]) -> dict:
    features = engineer_features(pd.DataFrame([dict(posting)]))
    probability = float(model.predict_proba(features)[:, 1][0])
    return {"fraud_probability": probability, "review_threshold": 0.5,
            "interpretation": "Screening signal for human review, not a confirmed fraud finding."}


def explain_behavioral(model, posting: Mapping[str, object], top_n: int = 10) -> list[dict]:
    """Return local SHAP contributions for the readable 20-signal model."""
    if not hasattr(model, "behavior_model"):
        raise ValueError("Train the full pipeline first; its fit includes the behavioral-only model")
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Install shap to generate local feature explanations") from exc
    features = engineer_features(pd.DataFrame([dict(posting)]))[BEHAVIOR_FIELDS]
    explainer = shap.TreeExplainer(model.behavior_model)
    values = explainer.shap_values(features)
    if isinstance(values, list):
        values = values[-1]
    contributions = np.asarray(values).reshape(-1)
    order = np.argsort(np.abs(contributions))[::-1][:top_n]
    return [{"feature": BEHAVIOR_FIELDS[i], "value": float(features.iloc[0, i]),
             "shap_value": float(contributions[i])} for i in order]
