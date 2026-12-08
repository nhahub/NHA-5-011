"""Every database test gets its own SQLite file; never use the copied warehouse."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    path = tmp_path / "test.sqlite"
    monkeypatch.setenv("CIRP_DB_PATH", str(path))
    monkeypatch.setenv("CIRP_SETTINGS_PATH", str(tmp_path / "settings.json"))
    import db
    monkeypatch.setattr(db, "DB_PATH", path)
    db.init_history(path)
    return path


@pytest.fixture
def invoice_frame():
    import pandas as pd
    return pd.DataFrame([
        {"Invoice": "00001", "Customer ID": "00127", "InvoiceDate": "2026-11-01",
         "Quantity": "2", "Price": "3.25", "StockCode": "SKU01", "Country": "UK",
         "Currency": "GBP", "Line ID": "01", "Reference": "keep me"},
        {"Invoice": "00002", "Customer ID": "00127", "InvoiceDate": "2026-11-10",
         "Quantity": "1", "Price": "4.50", "StockCode": "SKU02", "Country": "UK",
         "Currency": "GBP", "Line ID": "01", "Reference": "also keep"},
    ])
