import pandas as pd

from dwfraud import anomaly_detection, features, fraud_detection, risk_scores, segmentation


def test_history_features_use_only_previous_transactions():
    df = pd.DataFrame({
        "transaction_key": [1, 2, 3],
        "customer_key": [1, 1, 1],
        "transaction_datetime": pd.to_datetime(["2023-01-01 10:00", "2023-01-01 12:00", "2023-01-03 12:00"]),
        "transaction_hour": [10, 12, 12],
        "transaction_amount": [100.0, 300.0, 1000.0],
        "transaction_type": ["PURCHASE"] * 3, "channel": ["POS"] * 3,
        "transaction_status": ["COMPLETED"] * 3, "is_fraud": [0, 0, 1],
        "weekday_number": [7, 7, 2], "is_weekend": [1, 1, 0], "month": [1, 1, 1], "quarter": [1, 1, 1],
        "branch_city": ["Lahore"] * 3, "home_city": ["Lahore"] * 3,
    })
    out = features.add_features(df)
    assert out["amount_vs_history"].tolist() == [1.0, 3.0, 5.0]   # 1000 / mean(100, 300)
    assert out["txns_prev_24h"].tolist() == [0, 1, 0]


def test_chronological_split_has_no_overlap(feats):
    train, test = features.chronological_split(feats)
    assert train["transaction_datetime"].max() < test["transaction_datetime"].min()
    assert len(train) + len(test) == len(feats)


def test_fraud_models_train_and_report_metrics(feats):
    results, proba, importances = fraud_detection.run(feats)
    for name in ("logistic_regression", "random_forest"):
        m = results["models"][name]
        for key in ("precision", "recall", "f1", "roc_auc", "pr_auc"):
            assert 0.0 <= m[key] <= 1.0
        cm = m["confusion_matrix"]
        assert sum(cm.values()) == results["split"]["test_rows"]
    assert proba.between(0, 1).all()
    assert abs(importances.sum() - 1.0) < 1e-6


def test_anomaly_flags_are_binary_and_summarised(feats):
    flags, summary = anomaly_detection.run(feats)
    assert set(flags["is_statistical_outlier"].unique()) <= {0, 1}
    assert 0 < flags["is_isolation_outlier"].mean() < 0.05
    assert summary["base_fraud_rate"] > 0


def test_segmentation_assigns_every_customer(feats):
    segs, summary = segmentation.run(feats)
    assert segs["customer_key"].is_unique
    assert segs["cluster_id"].nunique() == summary["chosen_k"]
    assert segs["segment_name"].nunique() == summary["chosen_k"]


def test_risk_scores_in_range(feats):
    _, proba, _ = fraud_detection.run(feats)
    flags, _ = anomaly_detection.run(feats)
    risk = risk_scores.run(feats, proba, flags)
    assert risk["risk_score"].between(0, 100).all()
    assert set(risk["risk_band"]) <= {"LOW", "MEDIUM", "HIGH"}
    assert risk_scores.band(29.9) == "LOW" and risk_scores.band(30) == "MEDIUM" and risk_scores.band(60) == "HIGH"
