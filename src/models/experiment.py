"""Compare three classifiers, choose with validation only, tune escalation threshold."""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from src.features.sentiment import feature_union
from src.utils.paths import config


def measures(y, p, negative_probability=None):
    """Compute macro classification metrics and negative-class operational metrics."""
    m = {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
        "negative_precision": float(precision_score(y, p, pos_label=0, zero_division=0)),
        "negative_recall": float(recall_score(y, p, pos_label=0, zero_division=0)),
    }
    if negative_probability is not None:
        m.update(
            roc_auc=float(roc_auc_score(np.asarray(y) == 0, negative_probability)),
            average_precision=float(average_precision_score(np.asarray(y) == 0, negative_probability)),
        )
    return m


def compare(train, val):
    """Grid search with 3 folds on training; select by validation macro F1."""
    seed = config()["seed"]
    specs = [
        (
            "Complement Naive Bayes",
            ComplementNB(),
            {"classifier__alpha": [0.05, 0.25, 1.0]},
        ),
        (
            "SGD Logistic Classifier",
            SGDClassifier(loss="log_loss", random_state=seed, max_iter=1000, tol=1e-4),
            {"classifier__alpha": [0.0001, 0.001, 0.01]},
        ),
        (
            "Extra Trees",
            ExtraTreesClassifier(n_estimators=100, random_state=seed, n_jobs=1),
            {"classifier__max_features": ["sqrt", 0.15]},
        ),
    ]
    rows = []
    models = {}
    for name, est, grid in specs:
        pipe = Pipeline([("features", feature_union()), ("classifier", est)])
        fit = GridSearchCV(
            pipe,
            grid,
            scoring="f1_macro",
            cv=StratifiedKFold(3, shuffle=True, random_state=seed),
            n_jobs=1,
        ).fit(train.text, train.label)
        best = fit.best_estimator_
        p = best.predict(val.text)
        prob = best.predict_proba(val.text)[:, 0]
        row = measures(val.label, p, prob) | {
            "model": name,
            "cv_f1": float(fit.best_score_),
            "cv_sd": float(fit.cv_results_["std_test_score"][fit.best_index_]),
            "params": fit.best_params_,
            "train_f1": float(f1_score(train.label, best.predict(train.text), average="macro")),
        }
        rows.append(row)
        models[name] = best
    selected = max(rows, key=lambda x: x["macro_f1"])["model"]
    return rows, selected, models[selected]


def tune_escalation(y, p):
    """Set high-recall screening threshold using validation negative F2; no holdout tuning."""
    from sklearn.metrics import fbeta_score

    scores = [
        (
            float(fbeta_score(np.asarray(y) == 0, p >= threshold, beta=2, zero_division=0)),
            float(threshold),
        )
        for threshold in np.arange(0.2, 0.81, 0.05)
    ]
    best = max(scores, key=lambda r: (r[0], r[1]))
    return round(best[1], 2), best[0]


def predict_one(pipe, text, threshold):
    """Classify sentiment and derive human-review routing from probability and vocabulary."""
    v = pipe.named_steps["features"].transform([text])
    p = float(pipe.predict_proba([text])[0, 0])
    label = "Negative" if p >= 0.5 else "Positive"
    if v.nnz == 0:
        route = "Human review - unfamiliar wording"
    elif p >= threshold:
        route = "Escalation review"
    elif p >= max(0, threshold - config()["review_band"]):
        route = "Monitor / human review"
    else:
        route = "Routine queue"
    feature_names = pipe.named_steps["features"].get_feature_names_out()
    est = pipe.named_steps["classifier"]
    w = None
    if hasattr(est, "coef_"):
        w = -est.coef_[0] if label == "Negative" else est.coef_[0]
    elif hasattr(est, "feature_log_prob_"):
        i = 0 if label == "Negative" else 1
        w = est.feature_log_prob_[i] - est.feature_log_prob_[1 - i]
    elif hasattr(est, "feature_importances_"):
        w = est.feature_importances_
    scores = [
        (
            float(a) * (float(w[j]) if w is not None else 1),
            str(feature_names[j]).split("__", 1)[-1],
        )
        for j, a in zip(v.indices, v.data)
        if str(feature_names[j]).startswith("word__")
    ]
    terms = [s for score, s in sorted(scores, reverse=True)[:6] if score > 0]
    return {
        "sentiment": label,
        "negative_probability": p,
        "route": route,
        "terms": terms,
    }
