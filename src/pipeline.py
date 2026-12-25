"""Run real sentiment experiment and export reproducible outputs and charts."""

import argparse
import json
import logging
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.data.reviews import load_raw, split_data
from src.models.experiment import compare, measures, tune_escalation
from src.utils.paths import ROOT


def run(out=None, uploaded=None):
    """Fit on training only, keep validation and final test isolated; compare source metrics."""
    dest = Path(out or ROOT / "models")
    dest.mkdir(parents=True, exist_ok=True)
    charts = dest / "charts"
    charts.mkdir(exist_ok=True)
    train, val, test, q = split_data(pd.read_csv(uploaded) if uploaded else None)
    if not uploaded:
        load_raw().to_csv(ROOT / "data/processed/raw_selected.csv", index=False)
        for name, df in [("train", train), ("validation", val), ("test", test)]:
            df.to_csv(ROOT / "data/processed" / f"{name}.csv", index=False)
    baseline = DummyClassifier(strategy="most_frequent").fit(train[["text"]], train.label)
    base = measures(val.label, baseline.predict(val[["text"]]))
    rows, selected, pipe = compare(train, val)
    threshold, validation_f2 = tune_escalation(val.label, pipe.predict_proba(val.text)[:, 0])
    # No refit on validation: preserve escalation threshold and calibration artifacts.
    pred = pipe.predict(test.text)
    prob = pipe.predict_proba(test.text)[:, 0]
    metrics = measures(test.label, pred, prob)
    review = prob >= threshold
    escalation = {
        "threshold": threshold,
        "validation_negative_f2": validation_f2,
        "test_negative_recall": float((review & (test.label == 0)).sum() / max(1, (test.label == 0).sum())),
        "test_negative_precision": float((review & (test.label == 0)).sum() / max(1, review.sum())),
        "test_flagged": int(review.sum()),
        "false_negative_count": int((~review & (test.label == 0)).sum()),
    }
    by_source = {}
    for source in sorted(test.source.unique()):
        mask = test.source == source
        by_source[source] = {
            "n": int(mask.sum()),
            **measures(test.label[mask], pred[mask], prob[mask]),
        }
    ordinary = pd.concat([train, val])
    lengths = ordinary.text.str.split().str.len()
    neg = lengths[ordinary.label == 0]
    pos = lengths[ordinary.label == 1]
    u, p = mannwhitneyu(neg, pos, alternative="two-sided")
    q.update(
        {
            "mean_word_count": float(lengths.mean()),
            "median_word_count": float(lengths.median()),
            "min_words": int(lengths.min()),
            "max_words": int(lengths.max()),
            "mann_whitney_u": float(u),
            "mann_whitney_p": float(p),
            "negative_mean_words": float(neg.mean()),
            "positive_mean_words": float(pos.mean()),
        }
    )
    cm = confusion_matrix(test.label, pred, labels=[0, 1])
    result = {
        "data": q,
        "models": rows,
        "baseline": base,
        "selected": selected,
        "test": metrics,
        "escalation": escalation,
        "by_source": by_source,
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(test.label, pred, output_dict=True, zero_division=0),
    }
    joblib.dump(
        {"pipeline": pipe, "threshold": threshold},
        dest / "sentiment.joblib",
        compress=3,
    )
    (dest / "metrics.json").write_text(json.dumps(result, indent=2))
    pd.DataFrame(
        {
            "source": test.source,
            "true_label": test.label,
            "predicted_label": pred,
            "negative_probability": prob,
            "escalation_flag": review,
        }
    ).to_csv(dest / "holdout_predictions.csv", index=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    green = "#147D64"
    amber = "#D39330"

    def save(name):
        plt.tight_layout()
        plt.savefig(charts / name, dpi=160, bbox_inches="tight")
        plt.close()

    pd.crosstab(ordinary.source, ordinary.label).rename(columns={0: "Negative", 1: "Positive"}).plot.bar(
        figsize=(7, 4), color=[amber, green], rot=0
    )
    plt.ylabel("Development reviews")
    plt.title("Sentiment balance by source")
    save("source_balance.png")
    plt.figure(figsize=(7, 4))
    plt.hist(
        [neg, pos],
        bins=20,
        label=["Negative", "Positive"],
        color=[amber, green],
        alpha=0.7,
    )
    plt.xlabel("Words")
    plt.ylabel("Reviews")
    plt.legend()
    plt.title("Query length by sentiment")
    save("length_distribution.png")
    plt.figure(figsize=(7, 4))
    plt.boxplot([neg, pos], tick_labels=["Negative", "Positive"], vert=False)
    plt.xlabel("Words")
    plt.title("Length outliers retained for legitimate text")
    save("length_boxplot.png")
    plt.figure(figsize=(7, 4))
    plt.barh([r["model"] for r in rows], [r["macro_f1"] for r in rows], color=green)
    plt.xlim(0, 1)
    plt.xlabel("Validation macro F1")
    plt.title("Model selection")
    save("model_comparison.png")
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Greens")
    plt.xticks([0, 1], ["Negative", "Positive"])
    plt.yticks([0, 1], ["Negative", "Positive"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Held-out confusion matrix")
    for i in range(2):
        for j in range(2):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=15,
            )
    save("confusion_matrix.png")
    pr, re, _ = precision_recall_curve(test.label == 0, prob)
    plt.figure(figsize=(7, 4))
    plt.plot(re, pr, color=green)
    plt.xlabel("Negative recall")
    plt.ylabel("Negative precision")
    plt.title("Held-out precision-recall")
    save("precision_recall.png")
    fpr, tpr, _ = roc_curve(test.label == 0, prob)
    plt.figure(figsize=(7, 4))
    plt.plot(fpr, tpr, color=green)
    plt.plot([0, 1], [0, 1], "--", color="#999999")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Held-out ROC")
    save("roc.png")
    names = pipe.named_steps["features"].get_feature_names_out()
    est = pipe.named_steps["classifier"]
    if hasattr(est, "coef_"):
        w = abs(est.coef_[0])
    elif hasattr(est, "feature_log_prob_"):
        w = abs(est.feature_log_prob_[0] - est.feature_log_prob_[1])
    else:
        w = est.feature_importances_
    ix = np.array([i for i, n in enumerate(names) if n.startswith("word__")])
    top = ix[np.argsort(w[ix])[-12:]]
    plt.figure(figsize=(7, 4))
    plt.barh([names[i].split("__", 1)[1] for i in top], w[top], color=green)
    plt.title("Highest-strength word features")
    plt.xlabel("Model-specific importance")
    save("word_importance.png")
    (dest / "model_card.md").write_text(
        f"# SupportPulse model card\nSelected on validation macro F1: {selected}.\nHeld-out results: {metrics}.\nNegative escalation threshold: {threshold}, optimized on validation F2; separate prediction cutoff .5.\nOnly English product/restaurant review sentiment; no neutral class or true support outcome. High negative probability triggers human review, not automatic action.\n"
    )
    logging.info("Selected %s holdout %s escalation %s", selected, metrics, escalation)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--uploaded")
    a = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(a.out, a.uploaded)
