"""Rebuild the preserved training snapshots, not a hand-written approximation."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.customer_features import FEATURE_COLUMNS, build_customer_features

ROOT = Path(__file__).resolve().parents[1]


def test_retail_profile_does_not_restrict_generic_skus_or_use_future_rows():
    common = {"Customer ID": "A", "Invoice": "I1", "InvoiceDate": "2026-01-03", "Quantity": 1, "Price": 2}
    retail = pd.DataFrame([{**common, "StockCode": code} for code in ("12345", "POST", "SP1002")])
    future = {**common, "InvoiceDate": "2026-02-01", "StockCode": "CUSTOM-FUTURE"}
    snapshot = build_customer_features(pd.concat([retail, pd.DataFrame([future])], ignore_index=True), "2026-01-10")
    assert snapshot.features.loc[0, "monetary"] == 2
    assert snapshot.diagnostics["product_policy"] == "online-retail-ii"
    retail["StockCode"] = ["12345", "CUSTOM-PRODUCT", "SKU01"]
    snapshot = build_customer_features(retail, "2026-01-10")
    assert snapshot.features.loc[0, "monetary"] == 6
    assert snapshot.diagnostics["product_policy"] == "generic"


def test_training_formulas_cutoff_duplicates_and_generic_skus():
    rows = [
        {"Customer ID": "A", "Invoice": "I1", "InvoiceDate": "2026-01-03", "Quantity": 10, "Price": 2, "StockCode": "SKU01", "Country": "UK"},
        {"Customer ID": "A", "Invoice": "I1", "InvoiceDate": "2026-01-03", "Quantity": 1, "Price": 8, "StockCode": "SKU02", "Country": "UK"},
        {"Customer ID": "A", "Invoice": "I2", "InvoiceDate": "2026-01-05", "Quantity": 1, "Price": 4, "StockCode": "SKU01", "Country": "UK"},
        {"Customer ID": "A", "Invoice": "C1", "InvoiceDate": "2026-01-06", "Quantity": -2, "Price": 4, "StockCode": "SKU01", "Country": "UK"},
        {"Customer ID": "B", "Invoice": "I3", "InvoiceDate": "2026-01-04", "Quantity": 1, "Price": 1, "StockCode": "SKU-1004", "Country": "UK"},
        {"Customer ID": "A", "Invoice": "I4", "InvoiceDate": "2026-01-10", "Quantity": 1, "Price": 100, "StockCode": "SKU01", "Country": "UK"},
    ]
    snapshot = build_customer_features(pd.DataFrame([*rows, rows[0]]), "2026-01-10")
    features = snapshot.features.set_index("Customer ID")
    assert features.loc["A", "frequency"] == 2
    assert features.loc["A", "monetary"] == 32
    assert features.loc["A", "avg_unit_price"] == pytest.approx(14 / 3)
    assert features.loc["A", "weekend_share"] == pytest.approx(2 / 3)
    assert features.loc["A", "return_rate"] == pytest.approx(8 / 32)
    assert features.loc["B", "avg_days_between_orders"] == 2
    assert snapshot.diagnostics["duplicate_rows"] == 1


def test_verified_pipeline_exposes_reference_scope_without_certifying_uploads():
    snapshot = build_customer_features([], "2026-01-10")
    assert snapshot.feature_version == "training-aligned-v2"
    assert snapshot.diagnostics["training_parity_verified"] is True
    assert "17119" in snapshot.diagnostics["training_parity_scope"]
    assert "not" in snapshot.diagnostics["training_parity_scope"]


@pytest.fixture(scope="module")
def reference_data():
    sheets = pd.read_excel(ROOT / "data/raw/online_retail_II/online_retail_II.xlsx", sheet_name=None)
    raw = pd.concat(sheets.values(), ignore_index=True)
    expected = pd.read_csv(ROOT / "data/processed/full_train.csv")
    return raw, expected


@pytest.mark.parametrize("snapshot,count", [
    ("2010-09-09", 3337), ("2010-12-09", 4282),
    ("2011-03-09", 4559), ("2011-06-09", 4941),
])
def test_all_22_features_match_preserved_training_data(reference_data, snapshot, count):
    raw, expected = reference_data
    actual = build_customer_features(raw, snapshot).features.set_index("Customer ID").sort_index()
    target = expected.loc[expected["snapshot"].eq(snapshot)].set_index("Customer ID").sort_index()
    assert len(actual) == len(target) == count
    assert actual.index.tolist() == target.index.tolist()
    for column in FEATURE_COLUMNS:
        np.testing.assert_allclose(actual[column].to_numpy(dtype=float),
                                   target[column].to_numpy(dtype=float),
                                   rtol=0, atol=1e-9, err_msg=f"{snapshot}: {column}")
