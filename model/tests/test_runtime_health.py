"""Real artifacts must run in compatible runtimes without disguising failures."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.inference.adapters.bgnbd import ImprovedBGNBDAdapter
from src.inference.adapters.random_forest import RandomForestAdapter
from src.inference.registry import ModelRegistry

ROOT = Path(__file__).resolve().parents[1]


def test_four_runtime_statuses_are_healthy_with_visible_provenance_notes():
    statuses = {row["model_id"]: row for row in ModelRegistry(ROOT).statuses()}
    for row in statuses.values():
        assert row["health"] == "healthy", row
        assert row["warning"] is None
        assert row["error"] is None
    assert "1.7.2" in statuses["random_forest"]["info"]
    assert "isolated" in statuses["deep_learning_ftt"]["info"]
    assert "not" in statuses["bgnbd_improved"]["info"]


@pytest.mark.parametrize("horizon", [30, 60, 90])
def test_bgnbd_matches_preserved_helper_on_all_training_rows(horizon):
    adapter = ImprovedBGNBDAdapter(ROOT)
    assert adapter.status == "available", adapter.error
    spec = importlib.util.spec_from_file_location("reference_bgnbd", adapter.artifact_dir / "bgnbd/bgnbd_features.py")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    frame = pd.read_csv(ROOT / "data/processed/full_train.csv")
    prepared = helper.bgnbd_inputs(frame)
    actual = adapter.predict_many(frame, horizon)
    np.testing.assert_allclose(actual["p_alive"], adapter.model.conditional_probability_alive(prepared.x, prepared.t_x, prepared["T"]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual["bgnbd_no_purchase_probability"], helper.bg_churn_probability(adapter.model, prepared, t=horizon), rtol=0, atol=1e-12)
    expected, _ = helper.bg_features(adapter.model, prepared)
    np.testing.assert_allclose(actual["expected_purchases"], expected[f"bg_e{horizon}"], rtol=0, atol=1e-12)


def test_rf_uses_matching_isolated_runtime_and_preserves_batch_results():
    adapter = RandomForestAdapter(ROOT)
    assert adapter.status == "available", adapter.error
    assert adapter.isolated
    assert adapter.warning is None
    frame = pd.read_csv(ROOT / "data/processed/full_train.csv").head(3)
    batch = adapter.predict_many(frame, 90)
    one = adapter.predict_one(frame.iloc[[0]], 90)
    # Parallel tree reductions may differ by a few floating-point ulps.
    assert batch.iloc[0]["churn_probability"] == pytest.approx(one["churn_probability"], rel=0, abs=1e-12)
    assert len(batch) == 3


def test_missing_rf_runtime_stays_unavailable_instead_of_loading_incompatible_artifact(monkeypatch):
    def missing(*args, **kwargs):
        raise RuntimeError("isolated model interpreter is unavailable")

    monkeypatch.setattr("src.inference.adapters.random_forest.invoke_model_worker", missing)
    adapter = RandomForestAdapter(ROOT)
    assert adapter.status == "unavailable"
    assert "interpreter is unavailable" in adapter.error
