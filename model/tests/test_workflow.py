import io
import json

import pandas as pd
import pytest

from src.invoices import IngestionError, read_upload
from src.integration.workflow import (
    export_csv, export_json, load_analysis, prepare_features, review_invoices,
    run_comparison, save_analysis, save_invoices,
)


@pytest.mark.parametrize("extension", ["xlsx", "xls"])
def test_excel_ids_and_extra_fields(extension, invoice_frame):
    buffer = io.BytesIO()
    if extension == "xlsx":
        import openpyxl
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.append(list(invoice_frame.columns))
        for row in invoice_frame.itertuples(index=False, name=None):
            sheet.append(list(row))
        book.save(buffer)
    else:
        import xlwt
        book = xlwt.Workbook()
        sheet = book.add_sheet("Invoices")
        for r, values in enumerate([list(invoice_frame.columns), *invoice_frame.values.tolist()]):
            for c, value in enumerate(values):
                sheet.write(r, c, value)
        book.save(buffer)
    upload = read_upload(buffer.getvalue(), filename=f"sales.{extension}")
    assert upload.frame.loc[0, "customer_id"] == "00127"
    assert upload.frame.loc[0, "invoice_id"] == "00001"
    assert upload.frame.loc[0, "reference"] == "keep me"


def test_excel_displayed_zero_padding_is_preserved():
    import openpyxl
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(["Invoice", "Customer ID", "InvoiceDate", "Quantity", "Price", "Product"])
    sheet.append([1, 127, "2026-11-01", 2, 3.25, "Tea"])
    sheet["A2"].number_format = "00000"
    sheet["B2"].number_format = "00000"
    buffer = io.BytesIO()
    book.save(buffer)
    frame = read_upload(buffer.getvalue(), filename="padded.xlsx").frame
    assert frame.loc[0, "invoice_id"] == "00001"
    assert frame.loc[0, "customer_id"] == "00127"


@pytest.mark.parametrize("name", ["scan.pdf", "photo.png", "scan.jpg", "data.csv", "input.json", "data.xlsm"])
def test_non_excel_rejected(name):
    with pytest.raises(IngestionError, match="Excel"):
        read_upload(b"not an excel file", filename=name)


def test_missing_required_column_rejected(invoice_frame):
    review = review_invoices(invoice_frame.drop(columns="Price"), "sales.xlsx")
    assert not review.ok


def test_line_id_is_not_a_product(invoice_frame):
    review = review_invoices(invoice_frame.drop(columns="StockCode"), "sales.xlsx")
    assert not review.ok


def test_upload_review_and_features_do_not_save(invoice_frame, isolated_database):
    import db
    before = isolated_database.read_bytes()
    review = review_invoices(invoice_frame, "sales.xlsx")
    assert review.ok
    assert before == isolated_database.read_bytes()
    with pytest.raises(ValueError, match="Explicit"):
        save_invoices(review)
    assert db.list_import_batches().empty


def test_correct_review_then_explicit_save(invoice_frame, isolated_database):
    broken = invoice_frame.copy()
    broken.loc[0, "Quantity"] = "bad"
    assert not review_invoices(broken, "sales.xlsx").ok
    with pytest.raises(ValueError):
        save_invoices(review_invoices(broken, "sales.xlsx"), confirmed=True)
    review = review_invoices(invoice_frame, "sales.xlsx")
    batch = save_invoices(review, confirmed=True)
    import db
    loaded = db.load_invoice_lines(batch)
    assert loaded.loc[0, "customer_id"] == "00127"
    assert loaded.loc[0, "invoice_id"] == "00001"
    assert loaded.loc[0, "reference"] == "keep me"
    assert loaded.loc[0, "currency"] == "GBP"


def test_duplicate_invoice_does_not_create_another_batch(invoice_frame):
    import db
    save_invoices(review_invoices(invoice_frame, "sales.xlsx"), confirmed=True)
    repeated = review_invoices(invoice_frame, "renamed.xlsx")
    assert not repeated.ok
    with pytest.raises(ValueError):
        save_invoices(repeated, confirmed=True)
    assert len(db.list_import_batches()) == 1


def test_mutating_validated_review_requires_revalidation(invoice_frame):
    review = review_invoices(invoice_frame, "sales.xlsx")
    review.frame.loc[0, "quantity"] = "changed"
    with pytest.raises(ValueError, match="review"):
        save_invoices(review, confirmed=True)


def test_feature_preparation_and_missing_country(invoice_frame):
    batch = save_invoices(review_invoices(invoice_frame.drop(columns="Country"), "sales.xlsx"), confirmed=True)
    prepared = prepare_features(batch, analysis_date="2026-11-29")
    assert prepared.features.loc[0, "Customer ID"] == "00127"
    assert prepared.features.loc[0, "frequency"] == 2
    assert prepared.features.loc[0, "monetary"] == 11
    assert pd.isna(prepared.features.loc[0, "is_uk"])


class PortfolioRegistry:
    def compare(self, frame, model_ids, horizon_days):
        assert model_ids == ["bgnbd_improved"]
        return pd.DataFrame([{
            "customer_id": "00127", "model_id": "bgnbd_improved", "status": "available",
            "model_version": "test", "p_alive": 0.81, "expected_purchases": 1.25,
            "bgnbd_no_purchase_probability": 0.31, "churn_probability": None,
            "churn_prediction": None, "horizon_days": horizon_days,
        }])


def portfolio_review(invoice_frame):
    batch = save_invoices(review_invoices(invoice_frame, "sales.xlsx"), confirmed=True)
    prepared = prepare_features(batch, analysis_date="2026-11-29")
    return run_comparison(prepared, ["bgnbd_improved"], registry=PortfolioRegistry())


def test_bgnbd_only_has_separate_outputs_and_does_not_save(invoice_frame, isolated_database):
    import db
    review = portfolio_review(invoice_frame)
    result = json.loads(review.payload_json)["results"][0]
    assert "churn_probability" not in result
    assert "churn_prediction" not in result
    assert result["p_alive"] == 0.81
    assert db.list_analysis_runs().empty
    before = isolated_database.read_bytes()
    export_json(review)
    export_csv(review)
    assert before == isolated_database.read_bytes()


def test_exact_exports_and_history_without_inference(invoice_frame):
    review = portfolio_review(invoice_frame)
    expected_json, expected_csv = export_json(review), export_csv(review)
    with pytest.raises(ValueError, match="Explicit"):
        save_analysis(review)
    run = save_analysis(review, confirmed=True)
    restored = load_analysis(run)
    assert export_json(restored) == expected_json
    assert export_csv(restored) == expected_csv
    assert b"0.81" in expected_csv
    assert save_analysis(review, confirmed=True) == run


def test_unknown_or_empty_model_selection_rejected(invoice_frame):
    batch = save_invoices(review_invoices(invoice_frame, "sales.xlsx"), confirmed=True)
    prepared = prepare_features(batch, analysis_date="2026-11-29")
    for models in [[], ["deep_learning_mlp_best"], ["kmeans", "kmeans"]]:
        with pytest.raises(ValueError):
            run_comparison(prepared, models, registry=PortfolioRegistry())
