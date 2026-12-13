"""Gradio posting-review UI backed by the fitted GhostHunt XGBoost pipeline."""
from __future__ import annotations

from functools import lru_cache
import io
import json

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests

from src.ghosthunt import (BEHAVIOR_FIELDS, engineer_features, explain_behavioral,
    heuristic_review, predict_posting, train_model)
from src.train_emscad import DATA_URL


@lru_cache(maxsize=1)
def load_model():
    """Download EMSCAD to memory and fit once for the running interface."""
    response = requests.get(DATA_URL, timeout=90)
    response.raise_for_status()
    postings = pd.read_csv(io.BytesIO(response.content))
    model, metrics = train_model(postings, seed=42)
    return model, metrics


def _review(posting: dict, model):
    prediction = predict_posting(model, posting)
    features = engineer_features(pd.DataFrame([posting])).iloc[0]
    evidence = heuristic_review(posting)
    local_shap = None
    try:
        local_shap = explain_behavioral(model, posting, top_n=8)
    except ImportError:
        pass
    feature_values = {name: float(features[name]) for name in BEHAVIOR_FIELDS}
    fig, ax = plt.subplots(figsize=(8, 4.3))
    global_importance = pd.Series(model.behavior_model.feature_importances_, index=BEHAVIOR_FIELDS).sort_values().tail(12)
    global_importance.plot.barh(ax=ax, color="#b84938")
    ax.set(title="Behavior-only global importance (not causal)", xlabel="XGBoost split importance")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    report = {"prediction": prediction, "rule_based_review_cues": evidence,
              "behavioral_features": feature_values,
              "local_shap_if_available": local_shap}
    return report, fig


def review_raw_text(raw_text: str, model):
    if not raw_text or not raw_text.strip():
        return {"error": "Paste a posting before scoring."}, None
    lines = [line.strip() for line in raw_text.splitlines() if line.strip()]
    posting = {"title": lines[0] if lines else "", "description": raw_text,
               "company_profile": "", "requirements": "", "salary_range": ""}
    try:
        return _review(posting, model)
    except Exception as exc:
        return {"error": f"Scoring failed: {type(exc).__name__}: {exc}"}, None


def review_fields(title, company_profile, description, requirements, salary_range,
                  employment_type, required_experience, required_education,
                  has_company_logo, has_questions, telecommuting, location, function_, industry, model):
    posting = {"title": title or "", "company_profile": company_profile or "",
        "description": description or "", "requirements": requirements or "",
        "salary_range": salary_range or "", "employment_type": employment_type or "",
        "required_experience": required_experience or "", "required_education": required_education or "",
        "has_company_logo": int(bool(has_company_logo)), "has_questions": int(bool(has_questions)),
        "telecommuting": int(bool(telecommuting)), "location": location or "",
        "function": function_ or "", "industry": industry or ""}
    try:
        return _review(posting, model)
    except Exception as exc:
        return {"error": f"Scoring failed: {type(exc).__name__}: {exc}"}, None


def build_demo():
    model, metrics = load_model()
    examples = json.loads((__import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "sample_jobs.json").read_text(encoding="utf8"))
    sample = examples[1]
    raw_text = "\n".join([sample.get("title", ""), sample.get("description", "")])
    with gr.Blocks(title="GhostHunt · job posting review") as demo:
        gr.Markdown(f"# GhostHunt\nFitted on EMSCAD with text + 20 posting signals. This held-out run's combined ROC-AUC is {metrics['roc_auc']:.3f}; a model score is a review cue, not a fraud finding.")
        with gr.Tab("Paste posting"):
            text = gr.Textbox(label="Job posting", value=raw_text, lines=12)
            button = gr.Button("Score with XGBoost", variant="primary")
            result = gr.JSON(label="Model score and evidence")
            importance = gr.Plot(label="Behavior-only feature importance")
            button.click(lambda value: review_raw_text(value, model), [text], [result, importance])
        with gr.Tab("Structured fields"):
            with gr.Row():
                with gr.Column():
                    title = gr.Textbox(label="Title", value=sample.get("title", ""))
                    profile = gr.Textbox(label="Company profile", value=sample.get("company_profile", ""))
                    description = gr.Textbox(label="Description", value=sample.get("description", ""), lines=5)
                    requirements = gr.Textbox(label="Requirements", value=sample.get("requirements", ""))
                    salary = gr.Textbox(label="Salary range", value=sample.get("salary_range", ""))
                    location = gr.Textbox(label="Location", value=sample.get("location", ""))
                with gr.Column():
                    employment = gr.Textbox(label="Employment type", value=sample.get("employment_type", ""))
                    experience = gr.Textbox(label="Required experience", value=sample.get("required_experience", ""))
                    education = gr.Textbox(label="Required education", value=sample.get("required_education", ""))
                    function_ = gr.Textbox(label="Function", value=sample.get("function", ""))
                    industry = gr.Textbox(label="Industry", value=sample.get("industry", ""))
                    logo = gr.Checkbox(label="Company logo", value=bool(sample.get("has_company_logo", 0)))
                    questions = gr.Checkbox(label="Screening questions", value=bool(sample.get("has_questions", 0)))
                    remote = gr.Checkbox(label="Telecommuting", value=False)
            fields_button = gr.Button("Score structured fields", variant="primary")
            fields_result = gr.JSON(label="Model score and evidence")
            fields_importance = gr.Plot(label="Behavior-only feature importance")
            fields_button.click(lambda *values: review_fields(*values, model),
                [title, profile, description, requirements, salary, employment, experience, education,
                 logo, questions, remote, location, function_, industry],
                [fields_result, fields_importance])
        gr.Markdown("EMSCAD is a historical, imbalanced corpus downloaded at app startup. Uploaded text is processed in this local/Colab session and is not sent to GitHub Pages.")
    return demo


if __name__ == "__main__":
    build_demo().launch(server_name="127.0.0.1", server_port=7860, share=False, show_error=True)
