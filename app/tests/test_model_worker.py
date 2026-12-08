import hashlib
import io
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from workers.model_worker import UploadRequestError, process_invoice_upload

MODEL_ROOT = Path(__file__).resolve().parents[2] / "model"
SAMPLE_FILE = MODEL_ROOT / "data" / "samples" / "sample_invoice_input.xlsx"
MODEL_IDS = {"random_forest", "deep_learning_ftt", "kmeans", "bgnbd_improved"}


@pytest.fixture(scope="module")
def sample_response():
    before = hashlib.sha256((MODEL_ROOT / "data" / "cirp.db").read_bytes()).hexdigest()
    response = process_invoice_upload(
        SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name, model_root=MODEL_ROOT
    )
    after = hashlib.sha256((MODEL_ROOT / "data" / "cirp.db").read_bytes()).hexdigest()

    assert before == after
    return response


def test_invoice_workbook_runs_the_four_existing_artifacts_without_writes(sample_response):
    response = sample_response
    assert response["ok"] is True
    assert {item["model_id"] for item in response["model_statuses"]} == MODEL_IDS
    assert len(response["customers"]) == 10
    models_by_id = {
        item["model_id"]: item
        for item in response["customers"][0]["models"]
    }
    assert set(models_by_id) == MODEL_IDS
    for model_id in ("random_forest", "deep_learning_ftt"):
        result = models_by_id[model_id]
        assert result["status"] == "available"
        assert "input_policy" not in result
        assert "country_scenarios" not in result
        assert "equal-weight" not in (result["warning"] or "")
        assert 0 <= result["churn_probability"] <= 1
        assert result["churn_prediction"] == int(result["churn_probability"] >= result["threshold"])
    assert models_by_id["kmeans"]["status"] == "available"
    bgnbd = models_by_id["bgnbd_improved"]
    assert bgnbd["status"] == "available"
    assert "churn_probability" not in bgnbd
    assert 0 <= bgnbd["p_alive"] <= 1
    horizons = bgnbd["expected_purchases_by_horizon"]
    assert set(horizons) == {"30", "60", "90"}
    for value in horizons.values():
        assert isinstance(value, (int, float)) and value >= 0
    assert horizons["90"] == bgnbd["expected_purchases"]


def test_explicit_analysis_date_controls_the_snapshot_without_writes():
    before = hashlib.sha256((MODEL_ROOT / "data" / "cirp.db").read_bytes()).hexdigest()
    response = process_invoice_upload(
        SAMPLE_FILE.read_bytes(),
        SAMPLE_FILE.name,
        model_root=MODEL_ROOT,
        analysis_date="2026-11-01",
    )
    after = hashlib.sha256((MODEL_ROOT / "data" / "cirp.db").read_bytes()).hexdigest()

    assert before == after
    assert response["analysis_date"].startswith("2026-11-01")
    assert response["customer_count"] == 9
    assert response["diagnostics"]["future_rows"] == 11


def test_invalid_analysis_date_is_a_request_error():
    with pytest.raises(UploadRequestError) as exc:
        process_invoice_upload(
            SAMPLE_FILE.read_bytes(),
            SAMPLE_FILE.name,
            model_root=MODEL_ROOT,
            analysis_date="2026-02-30",
        )
    assert exc.value.code == "invalid_analysis_date"


def test_missing_country_uses_zero_flag_silently_and_displays_none(sample_response):
    from workers.model_worker import _source_modules

    build_features, Registry, _, _, read_upload, validate = _source_modules(MODEL_ROOT)
    frame = build_features(validate(read_upload(SAMPLE_FILE.read_bytes(), SAMPLE_FILE.name).frame).accepted).features
    zero = frame.copy(deep=True)
    zero["is_uk"] = zero["is_uk"].fillna(0)
    registry = Registry(MODEL_ROOT)
    expected = {
        (str(row["customer_id"]), row["model_id"]): row
        for row in registry.compare(zero, model_ids=("random_forest", "deep_learning_ftt")).to_dict("records")
    }
    assert sample_response["diagnostics"]["training_parity_verified"] is True
    assert "17119" in sample_response["diagnostics"]["training_parity_scope"]
    for key in ("country_policy", "country_unknown_customers", "scenario_averaged_predictions"):
        assert key not in sample_response["diagnostics"]
    for customer in sample_response["customers"]:
        assert customer["features"]["country"] == "none"
        assert "is_uk" not in customer["features"]
        assert len(customer["features"]) == 22
        for result in customer["models"]:
            if result["model_id"] not in ("random_forest", "deep_learning_ftt"):
                continue
            key = (customer["customer_id"], result["model_id"])
            assert math.isclose(result["churn_probability"], expected[key]["churn_probability"])
            assert "input_policy" not in result
            assert "country_scenarios" not in result


def workbook_with_country(*, omit_product=False):
    import openpyxl

    workbook = openpyxl.load_workbook(io.BytesIO(SAMPLE_FILE.read_bytes()))
    sheet = workbook.active
    if omit_product:
        headers = [cell.value for cell in sheet[1]]
        sheet.delete_cols(headers.index("StockCode") + 1)
    column = sheet.max_column + 1
    sheet.cell(1, column, "Country")
    for row in range(2, sheet.max_row + 1):
        sheet.cell(row, column, "United Kingdom")
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def test_known_country_displays_uk_and_uses_its_own_prediction():
    from workers.model_worker import _source_modules

    workbook = workbook_with_country()
    response = process_invoice_upload(workbook, "known.xlsx", model_root=MODEL_ROOT)
    build_features, Registry, _, _, read_upload, validate = _source_modules(MODEL_ROOT)
    frame = build_features(validate(read_upload(workbook, "known.xlsx").frame).accepted).features
    expected = {
        (str(row["customer_id"]), row["model_id"]): row
        for row in Registry(MODEL_ROOT).compare(frame, model_ids=("random_forest", "deep_learning_ftt")).to_dict("records")
    }
    for customer in response["customers"]:
        assert customer["features"]["country"] == "UK"
        assert "is_uk" not in customer["features"]
        for result in customer["models"]:
            if result["model_id"] in ("random_forest", "deep_learning_ftt"):
                key = (customer["customer_id"], result["model_id"])
                assert result["churn_probability"] == pytest.approx(expected[key]["churn_probability"])
                assert "input_policy" not in result
                assert "country_scenarios" not in result


def test_other_missing_features_are_not_filled_to_force_predictions():
    response = process_invoice_upload(workbook_with_country(omit_product=True), "no-products.xlsx", model_root=MODEL_ROOT)
    for customer in response["customers"]:
        for result in customer["models"]:
            if result["model_id"] in ("random_forest", "deep_learning_ftt", "kmeans"):
                assert result["status"] == "error"
                assert "n_unique_products" in result["error"]
            else:
                assert result["status"] == "available"


def test_invoice_upload_rejects_non_excel_without_inference():
    with pytest.raises(UploadRequestError, match="Excel"):
        process_invoice_upload(b"not Excel", "customers.csv", model_root=MODEL_ROOT)


def test_invalid_invoice_rows_are_rejected_instead_of_partially_scored():
    import io
    import openpyxl

    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.append(["Invoice", "Customer ID", "InvoiceDate", "Quantity", "Price", "StockCode"])
    sheet.append(["A001", "C001", "2026-01-01", "bad", "12.00", "SKU-1"])
    buffer = io.BytesIO()
    workbook.save(buffer)

    with pytest.raises(UploadRequestError, match="Correct invoice errors") as error:
        process_invoice_upload(buffer.getvalue(), "invalid.xlsx", model_root=MODEL_ROOT)
    assert error.value.code == "invalid_invoice_rows"
    assert error.value.details
