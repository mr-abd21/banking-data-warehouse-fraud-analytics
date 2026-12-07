"""Task A: supervised fraud detection (Logistic Regression and Random Forest).

* Chronological split: train on Jan-Sep, test on Oct-Dec.
* Class imbalance (~1.7% fraud) handled with class_weight='balanced', and
  evaluated with precision, recall, F1 and the confusion matrix (accuracy alone
  would be ~98% for a model that never predicts fraud).
"""
from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dwfraud import config
from dwfraud.features import chronological_split, model_matrix


def build_models(seed: int = config.RANDOM_SEED) -> dict:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed),
    }


def evaluate(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def run(features_df: pd.DataFrame) -> tuple[dict, pd.Series, pd.Series]:
    """Trains both models. Returns (metrics, RF test-period probabilities, RF feature importances)."""
    train, test = chronological_split(features_df)
    x_train, y_train = model_matrix(train), train["is_fraud"]
    x_test, y_test = model_matrix(test), test["is_fraud"]

    results = {
        "split": {
            "train_rows": len(train), "train_fraud": int(y_train.sum()),
            "test_rows": len(test), "test_fraud": int(y_test.sum()),
            "train_period": f"{config.PERIOD_START} to day before {config.TEST_PERIOD_START}",
            "test_period": f"{config.TEST_PERIOD_START} to {config.PERIOD_END}",
        },
        "models": {},
    }
    rf_proba = None
    importances = None
    for name, model in build_models().items():
        model.fit(x_train, y_train)
        proba = model.predict_proba(x_test)[:, 1]
        results["models"][name] = evaluate(y_test, proba)
        if name == "random_forest":
            rf_proba = pd.Series(proba, index=test.index, name="fraud_probability")
            importances = pd.Series(model.feature_importances_, index=x_train.columns).sort_values(ascending=False)
    return results, rf_proba, importances
