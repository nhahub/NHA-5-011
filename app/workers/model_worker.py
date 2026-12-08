"""Read-only bridge to the existing CIRP invoice and model runtime."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Import the source runtime without creating bytecode in its read-only tree.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

MODEL_IDS = ("random_forest", "deep_learning_ftt", "kmeans", "bgnbd_improved")
BGNBD_HORIZONS = (30, 60, 90)
DISPLAY_FEATURES = (
    "recency", "frequency", "monetary", "avg_order_value", "tenure",
    "avg_days_between_orders", "return_rate", "n_unique_products",
    "orders_last_90d", "spend_trend", "frequency_trend", "weekend_share",
    "std_order_value", "std_days_between_orders", "recency_to_gap_ratio",
    "is_single_order", "avg_basket_size", "avg_unit_price", "orders_last_30d",
    "orders_last_60d", "spend_last_90d",
)
COMMON_RESULT_FIELDS = (
    "customer_id", "model_id", "model_version", "status", "health", "warning",
    "error", "threshold", "horizon_days",
)
MODEL_OUTPUT_FIELDS = {
    "random_forest": ("churn_probability", "churn_prediction"),
    "deep_learning_ftt": ("churn_probability", "churn_prediction"),
    "kmeans": ("cluster", "cluster_name"),
    "bgnbd_improved": ("p_alive", "expected_purchases", "bgnbd_no_purchase_probability", "expected_purchases_by_horizon"),
}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
INFERENCE_REVISION = json.loads((Path(__file__).resolve().parents[1] / "inference-runtime.json").read_text(encoding="utf-8"))["revision"]


class UploadRequestError(ValueError):
    def __init__(self, code: str, message: str, details: list[dict] | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or []


def _source_modules(model_root: Path):
    root = model_root.resolve()
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    from src.features.customer_features import build_customer_features
    from src.inference.registry import ModelRegistry
    from src.invoices.models import IngestionError, OptionalDependencyError
    from src.invoices.readers import read_upload
    from src.invoices.validation import validate_lines

    return build_customer_features, ModelRegistry, IngestionError, OptionalDependencyError, read_upload, validate_lines


def _json_safe(value: Any):
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    if hasattr(value, "isoformat") and callable(value.isoformat):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _country_display(value: Any) -> str:
    clean = _json_safe(value)
    if clean is None:
        return "none"
    try:
        return "UK" if float(clean) == 1 else "non-UK"
    except (TypeError, ValueError):
        return "none"


def _clean_reason(value: Any, model_root: Path) -> str | None:
    if not value:
        return None
    reason = str(value)
    for root_form in {str(model_root.resolve()), model_root.resolve().as_posix()}:
        reason = reason.replace(root_form, "<model-root>")
    return reason


def _model_statuses(registry, model_root: Path) -> list[dict]:
    statuses = []
    for row in registry.statuses():
        statuses.append({
            "model_id": row["model_id"],
            "model_version": row["model_version"],
            "status": row["status"],
            "health": row["health"],
            "threshold": _json_safe(row.get("threshold")),
            "horizon_days": _json_safe(row.get("horizon_days")),
            "warning": _clean_reason(row.get("warning"), model_root),
            "info": _clean_reason(row.get("info"), model_root),
            "error": _clean_reason(row.get("error"), model_root),
        })
    return statuses


def get_model_status(*, model_root: str | Path) -> dict:
    root = Path(model_root).resolve()
    _, ModelRegistry, _, _, _, _ = _source_modules(root)
    registry = ModelRegistry(root)
    return {"ok": True, "model_statuses": _model_statuses(registry, root)}


def _attach_bgnbd_horizon_estimates(registry, features, raw_results: list[dict]) -> None:
    """Add real 30/60/90-day BG/NBD purchase expectations to the sidecar result.

    P(alive) is horizon-independent in the source adapter. The registry is called
    read-only for each horizon; a failed horizon is exposed as null, never filled.
    """
    bgnbd_results = [row for row in raw_results if row.get("model_id") == "bgnbd_improved"]
    if not bgnbd_results:
        return

    by_horizon: dict[str, dict[str, dict]] = {}
    for horizon in BGNBD_HORIZONS:
        key = str(horizon)
        try:
            frame = registry.score_bgnbd(features, horizon_days=horizon)
        except Exception:
            by_horizon[key] = {}
            continue
        by_horizon[key] = {
            str(_json_safe(row.get("customer_id"))): row
            for row in frame.to_dict("records")
        }

    for result in bgnbd_results:
        customer_id = str(_json_safe(result.get("customer_id")))
        estimates: dict[str, float | None] = {}
        for horizon in BGNBD_HORIZONS:
            key = str(horizon)
            row = by_horizon[key].get(customer_id)
            estimates[key] = _json_safe(row.get("expected_purchases")) if row else None
            if horizon == 90 and estimates[key] is not None and row is not None:
                # Keep the legacy scalar aligned with the explicit 90-day horizon.
                result["expected_purchases"] = estimates[key]
                result["horizon_days"] = horizon
                result["p_alive"] = _json_safe(row.get("p_alive"))
                result["bgnbd_no_purchase_probability"] = _json_safe(
                    row.get("bgnbd_no_purchase_probability")
                )
        result["expected_purchases_by_horizon"] = estimates


def process_invoice_upload(
    data: bytes,
    filename: str,
    *,
    model_root: str | Path,
    analysis_date: str | None = None,
) -> dict:
    root = Path(model_root).resolve()
    (
        build_customer_features,
        ModelRegistry,
        IngestionError,
        OptionalDependencyError,
        read_upload,
        validate_lines,
    ) = _source_modules(root)

    if not isinstance(data, bytes) or not data:
        raise UploadRequestError("empty_upload", "Choose an Excel invoice file first.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadRequestError("upload_too_large", "Excel files must be 25 MB or smaller.")

    try:
        upload = read_upload(data, filename)
    except (IngestionError, OptionalDependencyError) as exc:
        raise UploadRequestError("invalid_upload", str(exc)) from exc

    validated = validate_lines(upload.frame)
    if not validated.errors.empty:
        errors = [
            {key: _json_safe(item.get(key)) for key in ("row", "field", "code", "message")}
            for item in validated.errors.head(200).to_dict("records")
        ]
        raise UploadRequestError(
            "invalid_invoice_rows",
            "Correct invoice errors before running the models.",
            details=errors,
        )
    if validated.accepted.empty:
        raise UploadRequestError("no_invoice_rows", "No valid invoice rows were found.")

    try:
        snapshot = build_customer_features(validated.accepted, analysis_date=analysis_date)
    except ValueError as exc:
        raise UploadRequestError(
            "invalid_analysis_date",
            "Choose a valid analysis date in YYYY-MM-DD format.",
        ) from exc
    if snapshot.features.empty:
        raise UploadRequestError(
            "no_purchase_customers",
            "No purchase customers exist for the selected analysis date.",
        )

    registry = ModelRegistry(root)
    model_statuses = _model_statuses(registry, root)
    scoring_features = snapshot.features.copy(deep=True)
    scoring_features["is_uk"] = scoring_features["is_uk"].fillna(0)
    raw_results = registry.compare(scoring_features, model_ids=MODEL_IDS).to_dict("records")
    _attach_bgnbd_horizon_estimates(registry, scoring_features, raw_results)

    customers: dict[str, dict] = {}
    for row in snapshot.features.to_dict("records"):
        raw_id = row.get("Customer ID")
        customer_id = str(_json_safe(raw_id) if raw_id is not None else "")
        features = {name: _json_safe(row.get(name)) for name in DISPLAY_FEATURES}
        features["country"] = _country_display(row.get("is_uk"))
        customers[customer_id] = {
            "customer_id": customer_id,
            "features": features,
            "models": [],
        }

    for raw in raw_results:
        customer_id = str(_json_safe(raw.get("customer_id")))
        customer = customers.get(customer_id)
        if customer is None:
            raise RuntimeError("The inference registry returned an unknown customer ID.")
        model_id = raw.get("model_id")
        result = {
            name: _json_safe(raw.get(name))
            for name in (*COMMON_RESULT_FIELDS, *MODEL_OUTPUT_FIELDS[model_id])
        }
        result["error"] = _clean_reason(result["error"], root)
        result["warning"] = _clean_reason(result["warning"], root)
        customer["models"].append(result)

    diagnostics = snapshot.diagnostics
    public_diagnostics = {
        "feature_version": snapshot.feature_version,
        "training_parity_verified": bool(diagnostics.get("training_parity_verified", False)),
        "training_parity_scope": diagnostics.get("training_parity_scope"),
        "missing_required_fields": list(diagnostics.get("missing_required_fields", [])),
        "unavailable_features": list(diagnostics.get("unavailable_features", [])),
        "currency_conflicts": len(diagnostics.get("currency_conflicts", [])),
        "invalid_rows": int(diagnostics.get("invalid_rows", 0)),
        "future_rows": int(diagnostics.get("future_rows", 0)),
        "purchase_rows": int(diagnostics.get("purchase_rows", 0)),
        "return_rows": int(diagnostics.get("return_rows", 0)),
    }
    return {
        "ok": True,
        "inference_revision": INFERENCE_REVISION,
        "source_file": Path(filename).name,
        "analysis_date": snapshot.analysis_date.isoformat() if snapshot.analysis_date is not None else None,
        "feature_version": snapshot.feature_version,
        "invoice_rows": int(len(validated.accepted)),
        "customer_count": len(customers),
        "model_statuses": model_statuses,
        "customers": list(customers.values()),
        "diagnostics": public_diagnostics,
    }


def _main() -> int:
    operation = sys.argv[1] if len(sys.argv) > 1 else ""
    model_root = Path(os.environ.get("CIRP_MODEL_ROOT") or (Path(__file__).resolve().parents[2] / "model"))
    try:
        if operation == "status":
            response = get_model_status(model_root=model_root)
        elif operation == "score":
            filename = os.environ.get("CIRP_UPLOAD_NAME", "")
            data = sys.stdin.buffer.read(MAX_UPLOAD_BYTES + 1)
            analysis_date = os.environ.get("CIRP_ANALYSIS_DATE") or None
            response = process_invoice_upload(
                data, filename, model_root=model_root, analysis_date=analysis_date
            )
        else:
            raise UploadRequestError("invalid_operation", "Unsupported model operation.")
    except UploadRequestError as exc:
        response = {
            "ok": False,
            "error": {"code": exc.code, "message": str(exc), "details": exc.details},
        }
    except Exception as exc:
        message = str(exc).strip() or type(exc).__name__
        response = {
            "ok": False,
            "error": {"code": "model_runtime_error", "message": _clean_reason(message, model_root), "details": []},
        }
    sys.stdout.write(json.dumps(response, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
