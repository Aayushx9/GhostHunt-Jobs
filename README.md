![GhostHunt — investigative job-posting review](assets/readme/ghosthunt-banner.svg)

# GhostHunt · Job Posting Review

> **Live project site:** [aayushx9.github.io/GhostHunt-Jobs](https://aayushx9.github.io/GhostHunt-Jobs/) · **Repository:** [Aayushx9/GhostHunt-Jobs](https://github.com/Aayushx9/GhostHunt-Jobs)

GhostHunt combines job-posting text with behavioral and structural fields to prioritize listings for human review. Its score is a screening signal—not a fraud determination.

![GhostHunt app with a user-submitted posting and model review output](assets/screenshots/interactive-demo.png)

## Model workflow

![GhostHunt workflow: EMSCAD, TF-IDF and 20 features, XGBoost, review output](assets/readme/ghosthunt-workflow.svg)

The pipeline cleans posting text, extracts 20 interpretable fields, applies TF-IDF to combined text, and trains a stratified XGBoost classifier. A behavior-only classifier supplies a more readable feature-explanation path; SHAP is optional. The offline sample demo is rule-based and does not produce a trained-model probability.

## Technology stack

Python, pandas, scikit-learn (TF-IDF and pipelines), XGBoost, optional SHAP, Matplotlib, and Gradio; the Pages experience uses HTML, CSS, and vanilla JavaScript.

## Results and evaluation

The EMSCAD run used **17,880 rows**, a stratified 14,304/3,576 split, and a prevalence-adjusted positive-class weight. The combined model reached ROC-AUC **0.986** and average precision **0.871**. The behavior-only model reached ROC-AUC **0.971** and average precision **0.761**. These figures describe the historical corpus split, not today's job market.

![GhostHunt held-out ROC curve](assets/plots/ghosthunt-roc.png)

## Run locally

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m src.demo                 # offline evidence preview only
python -m src.train_emscad         # fetch source data and reproduce model metrics
python -m src.app                  # train/load data for the Gradio review UI
python -m pytest -q
```

The app downloads the historical EMSCAD CSV at startup and fits a model in memory. First launch requires network access and can take time. The interface accepts a posting or structured fields; it does not contact a job-board API.

## Notebook, data, and credits

- [Project walkthrough](notebooks/demo.ipynb) · [Open in Colab](https://colab.research.google.com/github/Aayushx9/GhostHunt-Jobs/blob/main/notebooks/demo.ipynb)
- [Authored source notebook](notebooks/original-GhostHunt---Fake-Job-Detector.ipynb)
- EMSCAD source and licensing notes: [`data/DATASET-SOURCE.md`](data/DATASET-SOURCE.md). The source corpus is third-party and is not bundled; review its upstream terms before redistributing it.

## Limitations and license

EMSCAD is historical and imbalanced; scam patterns change. A model score does not establish deception. The project credits Aayush Bharadwaj and preserves the repository's MIT code license. GitHub Pages displays static artifacts only.
