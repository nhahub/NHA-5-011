from pathlib import Path

import numpy as np
import pandas as pd

from src.features.customer_features import build_customer_features
from src.inference.registry import ModelRegistry
from src.integration.workflow import MODEL_IDS


def test_existing_four_artifacts_infer_without_training(invoice_frame):
    registry = ModelRegistry(Path(__file__).resolve().parents[1])
    statuses = registry.statuses()
    assert {row["model_id"] for row in statuses} == set(MODEL_IDS)
    features = build_customer_features(invoice_frame, "2026-11-29").features
    result = registry.compare(features, MODEL_IDS)
    assert len(result) == 4
    assert result["status"].eq("available").all(), result[["model_id", "error"]].to_dict("records")
    for row in result.to_dict("records"):
        if row["status"] != "available":
            assert row["error"]
            continue
        if row["model_id"] == "bgnbd_improved":
            assert pd.isna(row["churn_probability"])
            assert pd.isna(row["churn_prediction"])
            assert 0 <= row["p_alive"] <= 1
            assert row["expected_purchases"] >= 0
        elif row["model_id"] in MODEL_IDS[:2]:
            assert 0 <= row["churn_probability"] <= 1


def test_missing_artifacts_return_reasons_not_scores(tmp_path, invoice_frame):
    registry = ModelRegistry(tmp_path)
    features = build_customer_features(invoice_frame, "2026-11-29").features
    result = registry.compare(features, MODEL_IDS)
    assert result["status"].eq("unavailable").all()
    assert result["error"].notna().all()
    assert result["churn_probability"].isna().all()
    assert result["p_alive"].isna().all()
