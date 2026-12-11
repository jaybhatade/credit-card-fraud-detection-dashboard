"""Train two fraud classifiers and build a self-contained HTML evaluation dashboard.

Usage: python fraud_dashboard.py   (downloads creditcard.csv on first run)
"""
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_URL = ("https://raw.githubusercontent.com/nsethi31/"
            "Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv")
DATA_PATH = Path("creditcard.csv")
SEED = 42
THRESHOLDS = np.linspace(0.01, 0.99, 99)


def load_splits():
    """Return stratified 60/20/20 train, validation and test splits."""
    if not DATA_PATH.exists():
        urlretrieve(DATA_URL, DATA_PATH)
    data = pd.read_csv(DATA_PATH).drop_duplicates()  # prevents train/test leakage
    X, y = data.drop(columns="Class"), data["Class"].astype(int)
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=SEED)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def build_models():
    """Both models handle imbalance by up-weighting the fraud class."""
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random forest": RandomForestClassifier(
            n_estimators=100, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED),
    }


def best_f1_threshold(y_true, scores):
    """Pick the grid threshold with the highest F1 (validation data only)."""
    def f1(t):
        _, fp, fn, tp = confusion_matrix(y_true, scores >= t).ravel()
        return 2 * tp / (2 * tp + fp + fn)
    return float(max(THRESHOLDS, key=f1))


def evaluate(model, validation, test):
    """Collect everything the dashboard needs for one fitted model."""
    X_val, y_val = validation
    X_test, y_test = test
    scores = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, scores)
    precision, recall, _ = precision_recall_curve(y_test, scores)

    def thin(x, y):  # keep the HTML small
        idx = np.unique(np.linspace(0, len(x) - 1, 250).astype(int))
        return np.round(np.c_[x[idx], y[idx]], 4).tolist()

    return {
        "roc_auc": roc_auc_score(y_test, scores),
        "pr_auc": average_precision_score(y_test, scores),
        "chosen": round(best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1]), 2),
        # tn, fp, fn, tp at each threshold
        "cm": [confusion_matrix(y_test, scores >= t).ravel().tolist() for t in THRESHOLDS],
        "roc": thin(fpr, tpr),
        "pr": thin(recall, precision),
    }


def main():
    train, validation, test = load_splits()
    results = {name: evaluate(model.fit(*train), validation, test)
               for name, model in build_models().items()}
    for name, r in results.items():
        tn, fp, fn, tp = r["cm"][round(r["chosen"] * 100) - 1]
        print(f"{name}: threshold={r['chosen']} precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f} "
              f"f1={2*tp/(2*tp+fp+fn):.3f} roc_auc={r['roc_auc']:.4f} pr_auc={r['pr_auc']:.3f} "
              f"fp={fp} fn={fn}")
    payload = {"models": results, "n_test": len(test[1]), "fraud_test": int(test[1].sum())}
    html = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    Path("dashboard.html").write_text(html.replace("__DATA__", json.dumps(payload)), encoding="utf-8")


if __name__ == "__main__":
    main()
