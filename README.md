# GhostHunt — Job Posting Review

> **Project website: [GhostHunt on GitHub Pages](https://aayushx9.github.io/GhostHunt-Jobs/)** — verified live (HTTP 200; title matched on 2026-12-12).  
> Repository: [Aayushx9/GhostHunt-Jobs](https://github.com/Aayushx9/GhostHunt-Jobs)

GhostHunt combines job-posting text features with 20 behavioral and structural signals, then fits an XGBoost classifier to flag postings for human review. It addresses the challenge of triaging suspicious job listings while making the evidence and model scope visible.

![GhostHunt Gradio app after scoring a custom job-posting input](assets/screenshots/interactive-demo.png)

## Features and workflow

- Text normalization and TF-IDF representation of posting content.
- Structural signals for salary, company profile, logo, screening questions, work arrangement, and other posting fields.
- Combined and behavior-only XGBoost paths, holdout evaluation, rule-based review cues, and optional SHAP explanation for behavioral features.
- Gradio UI for pasted postings or structured fields, with model probability and supporting signals.

The UI downloads EMSCAD from the upstream source at app startup and fits the classifier in memory. No external dataset or model file is needed in the repository; first launch needs internet access and may take time.

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # offline rule-based example; no classifier score
python -m src.train_emscad         # download source CSV and reproduce training metrics
python -m src.app                  # download/train for the interactive app
python -m pytest -q
```

## Notebook

- Walkthrough: [`notebooks/demo.ipynb`](notebooks/demo.ipynb)
- Authored full reference notebook: [open in Google Colab](https://colab.research.google.com/github/Aayushx9/GhostHunt-Jobs/blob/main/notebooks/original-GhostHunt---Fake-Job-Detector.ipynb)

Colab can run the notebook pipeline; the Gradio tunnel is temporary to the active session.

## Results and evaluation

The reproduced EMSCAD run used **17,880 rows** with a stratified 14,304/3,576 split, 20 behavioral signals, a 300-term TF-IDF vocabulary, and `scale_pos_weight=19.64`. The combined model achieved ROC-AUC **0.986** and average precision **0.871**; the behavior-only model achieved ROC-AUC **0.971** and average precision **0.761**. These are results for this historical dataset split, not current-market guarantees.

## Data, limitations, credits, and license

EMSCAD is historically collected and imbalanced; scam patterns change. Predictions are screening cues, never fraud findings. The dataset source is the [Erfaniaa/fake-job-posting-detection repository](https://github.com/Erfaniaa/fake-job-posting-detection), identified upstream as GPL-3.0; review upstream dataset terms before redistribution. Source notes are in [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md). The project credits Aayush Bharadwaj and retains the repository's MIT code license. GitHub Pages presents static saved results only.
