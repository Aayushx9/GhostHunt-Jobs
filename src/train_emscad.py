"""Download (or accept a path to) EMSCAD and run the reproducible XGBoost workflow.

The third-party corpus is not committed. The raw URL follows the original
notebook's public source; review its upstream terms before redistributing data.
"""
from pathlib import Path
import argparse
import json
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import ConfusionMatrixDisplay

from src.ghosthunt import BEHAVIOR_FIELDS, train_model

DATA_URL = "https://raw.githubusercontent.com/Erfaniaa/fake-job-posting-detection/master/dataset.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="Path to an existing EMSCAD CSV; otherwise download to a temporary file")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.data:
        dataset_path = Path(args.data)
    else:
        response = requests.get(DATA_URL, timeout=90)
        response.raise_for_status()
        handle = tempfile.NamedTemporaryFile(prefix="emscad-", suffix=".csv", delete=False)
        handle.write(response.content); handle.close(); dataset_path = Path(handle.name)
    data = pd.read_csv(dataset_path)
    model, metrics = train_model(data, seed=args.seed)
    root = Path(__file__).resolve().parents[1]
    results = root / "results"; plots = root / "assets" / "plots"
    results.mkdir(exist_ok=True); plots.mkdir(parents=True, exist_ok=True)
    report = {k: v for k, v in metrics.items() if k not in {"roc", "precision_recall", "classification_report", "confusion_matrix"}}
    report.update({"rows_loaded": len(data), "positive_fraction": float(data.fraudulent.mean()),
                   "feature_count": len(BEHAVIOR_FIELDS), "dataset_source": DATA_URL,
                   "model": "TF-IDF (300 terms, unigrams/bigrams) + 20 behavioral features + XGBoost",
                   "scope": "retrained here; corpus labels and source selection limit generalization"})
    (results / "model-summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    (results / "classification-report.json").write_text(json.dumps(metrics["classification_report"], indent=2), encoding="utf8")
    matrix = np.asarray(metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.7))
    ConfusionMatrixDisplay(matrix, display_labels=["Real", "Fraudulent"]).plot(ax=ax, cmap="Reds", colorbar=False)
    ax.set_title("EMSCAD held-out classification · threshold 0.50"); fig.tight_layout()
    fig.savefig(plots / "ghosthunt-confusion-matrix.png", dpi=170); plt.close(fig)
    fpr, tpr = metrics["roc"]
    fig, ax = plt.subplots(figsize=(5.7, 4.8))
    ax.plot(fpr, tpr, color="#b84938", lw=2.4, label=f"ROC-AUC {metrics['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], color="#9f958a", ls="--")
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Held-out ROC · EMSCAD")
    ax.legend(frameon=False); ax.grid(alpha=.18); fig.tight_layout()
    fig.savefig(plots / "ghosthunt-roc.png", dpi=170); plt.close(fig)
    precision, recall = metrics["precision_recall"]
    fig, ax = plt.subplots(figsize=(5.7, 4.8))
    ax.plot(recall, precision, color="#cf755b", lw=2.4)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall · imbalanced fraud class")
    ax.grid(alpha=.18); fig.tight_layout()
    fig.savefig(plots / "ghosthunt-precision-recall.png", dpi=170); plt.close(fig)
    transformer = model.named_steps["features"]
    names = transformer.get_feature_names_out()
    importance = pd.Series(model.named_steps["classifier"].feature_importances_, index=names)
    top = importance.sort_values().tail(16)
    top.to_csv(results / "top-features.csv", header=["gain_importance"])
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    top.plot.barh(ax=ax, color="#b84938")
    ax.set(title="Top model split importances · not causal explanations", xlabel="XGBoost feature importance", ylabel="")
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(plots / "ghosthunt-feature-importance.png", dpi=170); plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__": main()
