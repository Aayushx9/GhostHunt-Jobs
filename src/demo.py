"""Run the evidence-only sample preview; it is not a fitted fraud classifier."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.ghosthunt import engineer_features, heuristic_review


def main():
    root = Path(__file__).resolve().parents[1]
    examples = json.loads((root / "data" / "sample_jobs.json").read_text(encoding="utf8"))
    features = engineer_features(pd.DataFrame(examples))
    output = []
    for posting in examples:
        result = heuristic_review(posting)
        output.append({"title": posting["title"], **result})
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "sample-review.json").write_text(json.dumps(output, indent=2), encoding="utf8")
    (root / "results" / "sample-features.csv").write_text(features[
        ["title", "has_salary", "has_company_logo", "has_questions", "scam_keyword_count",
         "vague_salary", "desc_len", "exclamation_count", "caps_word_count"]].to_csv(index=False), encoding="utf8")
    plots = root / "assets" / "plots"; plots.mkdir(parents=True, exist_ok=True)
    keys = ["salary present", "company profile", "scam phrases", "vague salary", "exclamations"]
    honest, suspicious = [], []
    for item in features.itertuples():
        vals = [item.has_salary, int(item.profile_len > 0), item.scam_keyword_count,
                item.vague_salary, item.exclamation_count]
        (suspicious if item.scam_keyword_count else honest).append(vals)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = range(len(keys)); good = honest[0]; bad = suspicious[0]
    ax.bar([i - .18 for i in x], good, width=.36, label="Complete listing", color="#4f9d80")
    ax.bar([i + .18 for i in x], bad, width=.36, label="Promotional sample", color="#d67756")
    ax.set_xticks(list(x), keys, rotation=14, ha="right"); ax.set_title("Evidence fields · two illustrative postings")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout()
    fig.savefig(plots / "ghosthunt-sample-evidence.png", dpi=170); plt.close(fig)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
