# GhostHunt · Fake job posting review

GhostHunt combines TF-IDF features from job-posting text with the original project's 20 behavioral/structural signals and an XGBoost classifier. A second behavioral-only model preserves the source project's readable explanation path. The bundled sample interaction is explicitly a rule-based preview; only `train_emscad.py` loads a fitted classifier.

**Project site:** `docs/index.html` (not published yet) · **Existing repository:** [Aayushx9/GhostHunt-Jobs](https://github.com/Aayushx9/GhostHunt-Jobs) · **Colab:** pending update of the existing repository; see `notebooks/demo.ipynb`.

![Held-out EMSCAD ROC curve](assets/plots/ghosthunt-roc.png)

## Run

```bash
python -m pip install -r requirements.txt
python -m src.demo                 # offline rule-based preview, no fraud prediction
python -m src.train_emscad         # downloads the public EMSCAD CSV to a temporary file and trains
python -m pytest -q
```

The full training file is not bundled. Its source is the dataset URL used by the original notebook, hosted in [Erfaniaa/fake-job-posting-detection](https://github.com/Erfaniaa/fake-job-posting-detection). The upstream repository is marked GPL-3.0; the corpus is third-party material and is not assumed to have the same license as this code. Review the upstream terms before redistributing it. Dataset scope and class imbalance are described in `data/DATASET-SOURCE.md`.

## Reproduced holdout

The current local run used 17,880 rows, a stratified 14,304/3,576 split, 20 behavioral signals plus a 300-term TF-IDF vocabulary, and `scale_pos_weight=19.64`. It produced ROC-AUC **0.986** and average precision **0.871** for the combined model; the behavioral-only model produced ROC-AUC **0.971** and average precision **0.761**. These are reproduced on this corpus split, not guarantees on current job-market fraud. See the confusion matrix, ROC, precision–recall, and feature-importance outputs under `assets/plots/`.

## Limitations and credits

EMSCAD is historically collected and strongly imbalanced; posting patterns and scam tactics change. Predictions are screening cues for human review, never a fraud finding. SHAP contribution code is provided for the behavioral-only model when `shap` is installed. The original authored notebook and its saved figures remain preserved. The existing project identifies Aayush Bharadwaj as author and carries an MIT license; that license is included.

Static GitHub Pages presents saved Python results; it does not serve a live classifier. See [`DEPLOYMENT.md`](DEPLOYMENT.md).
