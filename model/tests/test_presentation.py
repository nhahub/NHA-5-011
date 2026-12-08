import json

import pandas as pd
import pytest

from src.integration.workflow import AnalysisReview, MODEL_IDS
from src.integration.presentation import customer_view, headline_metrics, risk_bands
from src.inference.benchmarks import performance_table


def test_risk_bands_are_explicit_and_keep_missing():
    values = risk_bands(pd.Series([0.1, 0.3, 0.7, None]), 0.45)
    assert values.tolist() == ["Low", "Medium", "High", "Unavailable"]


def test_no_churn_fallback_when_only_portfolio_results_exist():
    review = AnalysisReview(json.dumps({"features": [{"Customer ID": "001", "recency": 10,
        "frequency": 2, "monetary": 20}], "results": [{"customer_id": "001",
        "model_id": "bgnbd_improved", "status": "available", "p_alive": 0.9,
        "expected_purchases": 2, "bgnbd_no_purchase_probability": 0.2}]}))
    frame = customer_view(review, "random_forest")
    assert frame.loc[0, "customer_id"] == "001"
    assert pd.isna(frame.loc[0, "churn_probability"])
    assert frame.loc[0, "risk_band"] == "Unavailable"
    assert frame.loc[0, "p_alive"] == 0.9
    assert headline_metrics(frame)["churn_rate"] is None


def test_summary_counts_only_scored_rows():
    frame = pd.DataFrame({"customer_id": ["1", "2", "3"], "churn_predicted": [1, 0, None],
        "risk_band": ["High", "Low", "Unavailable"], "orders_last_90d": [1, 0, 3]})
    result = headline_metrics(frame)
    assert result["customers"] == 3
    assert result["scored"] == 2
    assert result["churn_rate"] == 0.5
    assert result["active"] == 2


def test_performance_has_four_models_and_no_classifier_metrics_for_other_roles(tmp_path):
    table = performance_table(tmp_path, [])
    assert list(table.columns) == ["Measure", "Random Forest", "Deep Learning", "Segmentation", "BG/NBD"]
    for metric in ["Accuracy", "ROC-AUC", "Brier", "Threshold", "True positives"]:
        row = table.loc[table["Measure"].eq(metric)].iloc[0]
        assert row["Segmentation"] == "Not applicable"
        assert row["BG/NBD"] == "Not applicable"
        assert row["Random Forest"] == "Unavailable"


def test_primary_model_rejects_segmentation_and_portfolio():
    from src.inference.settings import save_settings, WorkspaceSettings
    for model in ["kmeans", "bgnbd_improved", "deep_learning_mlp_best"]:
        with pytest.raises(ValueError):
            save_settings(WorkspaceSettings(primary_churn_model=model))
