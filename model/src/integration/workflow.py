"""Reviewed Excel -> explicit import -> features -> inference -> explicit history.

No function with a read/prepare/run/export name performs a database write.
"""
from dataclasses import dataclass
import hashlib
import json

import pandas as pd

import db
from src.features.customer_features import build_customer_features
from src.invoices.validation import normalize_columns, validate_lines

MODEL_IDS = ("random_forest", "deep_learning_ftt", "kmeans", "bgnbd_improved")
CHURN_IDS = MODEL_IDS[:2]
MODEL_LABELS = dict(zip(MODEL_IDS, ("Random Forest", "Deep Learning", "Segmentation", "BG/NBD")))
ROLE_FIELDS = {
    "random_forest": ("churn_probability", "churn_prediction"),
    "deep_learning_ftt": ("churn_probability", "churn_prediction"),
    "kmeans": ("cluster", "cluster_name"),
    "bgnbd_improved": ("p_alive", "expected_purchases", "bgnbd_no_purchase_probability"),
}
COMMON_FIELDS = ("customer_id", "model_id", "model_version", "status", "health",
                 "warning", "error", "threshold", "horizon_days")


def _json(value):
    return db._json(value)


def read_table(name, *, db_path=None, limit=None):
    """Internal allowlisted tables/views; parameterized values, read-only connection."""
    allowed = {"import_batch", "import_invoice", "import_line", "analysis_run", "model_run",
               "v_customer_360", "v_latest_snapshot", "v_latest_prediction", "segment"}
    if name not in allowed:
        raise ValueError("Unsupported table")
    try:
        present = db.query("SELECT name FROM sqlite_master WHERE name=?", (name,), db_path)
        if present.empty:
            return pd.DataFrame()
        return db.query(f'SELECT * FROM "{name}"' + (" LIMIT ?" if limit else ""),
                        (int(limit),) if limit else (), db_path)
    except (FileNotFoundError, OSError):
        return pd.DataFrame()


def _known_invoices(db_path=None):
    return set(read_table("import_invoice", db_path=db_path).get("invoice_id", []))


def _signature(frame):
    return hashlib.sha256(_json(frame.to_dict("records")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class InvoiceReview:
    frame: pd.DataFrame
    accepted: pd.DataFrame
    errors: pd.DataFrame
    source_name: str
    signature: str
    date_format: str | None = None

    @property
    def ok(self):
        return not self.accepted.empty and self.errors.empty


def review_invoices(frame, source_name, *, date_format=None, db_path=None):
    normalized = normalize_columns(frame)
    checked = validate_lines(normalized, known_invoice_ids=_known_invoices(db_path), date_format=date_format)
    return InvoiceReview(normalized.copy(deep=True), checked.accepted, checked.errors,
                         str(source_name), _signature(normalized), date_format)


def save_invoices(review, *, confirmed=False, db_path=None):
    if confirmed is not True:
        raise ValueError("Explicit invoice save is required.")
    if review.signature != _signature(review.frame):
        raise ValueError("Invoice review changed. Validate the review again.")
    verified = review_invoices(review.frame, review.source_name, date_format=review.date_format, db_path=db_path)
    if not verified.ok:
        raise ValueError("Correct all invoice errors before saving.")
    rows = [{**raw, **accepted, "source_file": review.source_name}
            for raw, accepted in zip(verified.frame.to_dict("records"), verified.accepted.to_dict("records"))]
    return db.save_import_batch(rows, review.source_name, file_hash=review.signature, db_path=db_path)


@dataclass(frozen=True)
class PreparedFeatures:
    features: pd.DataFrame
    analysis_date: object
    feature_version: str
    diagnostics: dict
    batch_id: int


def prepare_features(batch_id, *, analysis_date, db_path=None):
    batch = db.load_invoice_lines(int(batch_id), db_path)
    if batch.empty:
        raise ValueError("This import has no invoice lines.")
    history = db.load_invoice_lines(db_path=db_path)
    lines = history.loc[history["customer_id"].isin(batch["customer_id"])].copy()
    snapshot = build_customer_features(lines, analysis_date=analysis_date)
    if snapshot.features.empty:
        raise ValueError("No purchase customers exist on this analysis date.")
    return PreparedFeatures(snapshot.features, snapshot.analysis_date, snapshot.feature_version,
                            snapshot.diagnostics, int(batch_id))


@dataclass(frozen=True)
class AnalysisReview:
    payload_json: str

    @property
    def payload(self):
        return json.loads(self.payload_json)

    @property
    def results(self):
        return pd.DataFrame(self.payload["results"])

    @property
    def features(self):
        return pd.DataFrame(self.payload["features"])


def run_comparison(prepared, model_ids, *, registry=None, horizon_days=90):
    selected = list(model_ids)
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(MODEL_IDS):
        raise ValueError("Choose one or more of the four registered models.")
    if registry is None:
        from src.inference.registry import ModelRegistry
        registry = ModelRegistry()
    raw = registry.compare(prepared.features, model_ids=selected, horizon_days=horizon_days)
    results = []
    for record in raw.to_dict("records"):
        model_id = record["model_id"]
        row = {key: record.get(key) for key in (*COMMON_FIELDS, *ROLE_FIELDS[model_id])}
        if row["status"] != "available":
            for key in ROLE_FIELDS[model_id]:
                row[key] = None
        results.append(row)
    review = AnalysisReview(_json({
        "contract_version": "cirp-web-v1", "batch_id": prepared.batch_id,
        "analysis_date": prepared.analysis_date, "feature_version": prepared.feature_version,
        "diagnostics": prepared.diagnostics, "selected_models": selected,
        "features": prepared.features.to_dict("records"), "results": results,
    }))
    _validate_analysis(review)
    return review


def _validate_analysis(review):
    import math
    payload = review.payload
    selected = payload["selected_models"]
    if not selected or set(selected) - set(MODEL_IDS) or len(selected) != len(set(selected)):
        raise ValueError("Invalid selected models.")
    customers = {str(row.get("Customer ID", row.get("customer_id"))) for row in payload["features"]}
    expected = {(customer, model) for customer in customers for model in selected}
    seen = set()
    for row in payload["results"]:
        model = row["model_id"]
        key = str(row["customer_id"]), model
        if key not in expected or key in seen:
            raise ValueError("Results do not match the prepared customers and models.")
        seen.add(key)
        if set(row) - set((*COMMON_FIELDS, *ROLE_FIELDS[model])):
            raise ValueError("Model output fields do not match its role.")
        if row["status"] not in {"available", "unavailable", "error"}:
            raise ValueError("Invalid result status.")
        if row["status"] != "available":
            if not row.get("error"):
                raise ValueError("Unavailable results need a reason.")
            continue
        for field in ROLE_FIELDS[model]:
            value = row.get(field)
            if field == "cluster_name":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid model result: {field}.")
            if field not in {"expected_purchases", "cluster"} and value > 1:
                raise ValueError(f"Invalid probability: {field}.")
    if seen != expected:
        raise ValueError("Missing customer/model results.")


def export_json(review):
    _validate_analysis(review)
    return review.payload_json.encode("utf-8")


def export_csv(review):
    _validate_analysis(review)
    return review.results.to_csv(index=False, lineterminator="\n").encode("utf-8-sig")


def save_analysis(review, *, confirmed=False, db_path=None):
    if confirmed is not True:
        raise ValueError("Explicit analysis save is required.")
    _validate_analysis(review)
    payload = review.payload
    results = [{**row, "model_name": row["model_id"]} for row in payload["results"]]
    return db.save_analysis_run(payload["features"], results, payload["analysis_date"],
        feature_version=payload["feature_version"], batch_id=payload["batch_id"],
        diagnostics={"cirp_web_payload": review.payload_json}, db_path=db_path)


def load_analysis(run_id, *, db_path=None):
    saved = db.load_run(int(run_id), db_path)
    if saved is None:
        raise ValueError("Analysis not found.")
    text = saved["diagnostics"].get("cirp_web_payload")
    if text is None:
        raise ValueError("This history entry predates CIRP Web; its original data are preserved.")
    review = AnalysisReview(text)
    _validate_analysis(review)
    return review
