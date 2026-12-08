"""Build customer snapshots using only invoice lines observed at an as-of instant.

The original 22 names come from data/data_dictionary.csv. Training semantics are
regression-tested against the preserved snapshots. All times are UTC (naive inputs mean UTC),
and fractional days are retained. Purchases have positive quantity and, when
known, positive price. Negative quantities, C-prefixed invoices, and explicit
return/cancellation statuses are returns: they affect return_rate only. Customers
without a purchase are omitted. Revenue is gross purchase revenue, not net of
returns. Each (customer, invoice) is one order, timestamped at its earliest line.

Windows are (as_of - N days, as_of), with no future data. Trends compare the last
90 days with the preceding 90 days using (recent - prior)/(recent + prior), or
zero for an empty denominator. Standard deviations use ddof=1, defaulting to zero
for fewer than two observations. recency_to_gap_ratio divides by max(mean gap, 1).
Unit price is the purchase-line mean. Return rate is absolute returned value
divided by purchase value, capped at one. Missing optional fields produce NaN and diagnostics, never
an imputed model input. This function does not create future churn labels.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FEATURE_VERSION = "training-aligned-v2"
FEATURE_DEFINITIONS = {
    "recency": "Fractional days since last purchase order.",
    "frequency": "Distinct historical purchase invoices per customer.",
    "monetary": "Gross purchase quantity times unit price, excluding returns.",
    "avg_order_value": "Mean purchase invoice value.",
    "std_order_value": "Sample standard deviation of purchase invoice values; singleton=0.",
    "tenure": "Fractional days since first purchase order.",
    "avg_days_between_orders": "Mean invoice gap; singleton uses snapshot median of multi-order means, or 0 if none exist.",
    "std_days_between_orders": "Sample standard deviation of gaps; fewer than two gaps=0.",
    "recency_to_gap_ratio": "recency / max(avg_days_between_orders, 1 day).",
    "is_single_order": "1 for exactly one purchase invoice, otherwise 0.",
    "n_unique_products": "Distinct nonmissing product IDs on purchase lines; unknown if incomplete.",
    "avg_basket_size": "Total purchased units / purchase invoice count.",
    "avg_unit_price": "Unweighted mean unit price over purchase lines.",
    "return_rate": "min(1, absolute returned value / gross purchase value).",
    "orders_last_30d": "Purchase invoices in (as_of - 30 days, as_of).",
    "orders_last_60d": "Purchase invoices in (as_of - 60 days, as_of).",
    "orders_last_90d": "Purchase invoices in (as_of - 90 days, as_of).",
    "spend_last_90d": "Gross purchase invoice value in the last 90 days.",
    "spend_trend": "(last-90d spend - preceding-90d spend) / their sum; empty=0.",
    "frequency_trend": "(last-90d orders - preceding-90d orders) / their sum; empty=0.",
    "is_uk": "Latest purchase country is United Kingdom or UK; missing latest country=unknown.",
    "weekend_share": "Share of purchase lines on Saturday or Sunday in UTC.",
}
FEATURE_COLUMNS = tuple(FEATURE_DEFINITIONS)
_REQUIRED = ("customer_id", "invoice_id", "invoice_date", "quantity")
_ALIASES = {
    "customer_id": ("customer_id", "Customer ID", "CustomerID"),
    "invoice_id": ("invoice_id", "Invoice", "InvoiceNo", "invoice"),
    "invoice_date": ("invoice_date", "InvoiceDate"),
    "quantity": ("quantity", "Quantity"),
    "unit_price": ("unit_price", "UnitPrice", "Price"),
    "product_id": ("product_id", "StockCode", "stock_code"),
    "country": ("country", "Country"),
    "status": ("status", "Status"),
    "currency": ("currency", "Currency", "CurrencyCode", "currency_code"),
}
_PRICE_FEATURES = ("monetary", "avg_order_value", "std_order_value",
                   "avg_unit_price", "spend_last_90d", "spend_trend", "return_rate")
_RETAIL_PRODUCT = r"\d{5}[A-Za-z]{0,2}"
# Corpus-specific exclusions, including a real product excluded by training.
# This historical convention must not restrict unrelated SKU catalogues.
_RETAIL_SPECIAL = r"(?i:POST|DOT|M|D|C2|C3|S|B|BANK CHARGES|ADJUST2?|AMAZONFEE|CRUK|PADS|GIFT|TEST\d+|gift_.*|DCGS.*|SP1002)"


@dataclass
class FeatureSnapshot:
    features: pd.DataFrame
    analysis_date: pd.Timestamp | None
    diagnostics: dict
    feature_version: str = FEATURE_VERSION


def _utc(value):
    """Use a single UTC-naive representation for scalar timestamps."""
    try:
        result = pd.to_datetime(value, utc=True, errors="raise")
        if pd.isna(result):
            raise ValueError("missing timestamp")
        return result.tz_convert(None)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("analysis_date must be a valid timestamp") from exc


def _blank(series):
    return series.isna() | series.astype("string").str.strip().eq("").fillna(False)


def _std(series):
    return float(series.std(ddof=1)) if len(series) > 1 else 0.0


def _trend(recent, prior):
    return float((recent - prior) / (recent + prior)) if recent + prior else 0.0


def build_customer_features(lines, analysis_date=None, *, product_policy="auto"):
    """Return a FeatureSnapshot, retaining the exact original 22 feature names.

    ``lines`` is a DataFrame or iterable of mappings in normalized ingestion or
    Online Retail format. Diagnostics report missing columns/values, invalid and
    future row counts, and unavailable features by customer. Invalid required
    rows and explicitly nonpositive prices are excluded; unknown prices retain
    purchase counts but make that customer's money-derived features unavailable.
    Exact duplicate source rows are removed; distinct line IDs remain distinct.
    The online-retail-ii profile applies the training corpus stock-code regex.
    Generic uploads retain their own product IDs, including SKUs. Auto selects
    the retail profile only if all known codes follow its documented convention
    and at least one product exists. Future rows never affect this selection.
    An omitted analysis date means midnight after the latest observed day.
    """
    source = pd.DataFrame(lines).copy(deep=True).reset_index(drop=True)
    if product_policy not in ("auto", "generic", "online-retail-ii"):
        raise ValueError("unsupported product_policy")
    identity = [name for name in source if name not in
                ("source_row", "source_file", "parser", "confidence")]
    duplicate = source.duplicated(subset=identity) if identity else pd.Series(False, index=source.index)
    source = source.loc[~duplicate].copy()
    renamed = {}
    for canonical, aliases in _ALIASES.items():
        found = next((name for name in aliases if name in source.columns), None)
        if found is not None:
            renamed[found] = canonical
    frame = source.rename(columns=renamed)
    missing = [name for name in _ALIASES if name not in ("status", "currency") and name not in frame]
    diagnostics = {
        "feature_version": FEATURE_VERSION,
        "missing_fields": missing,
        "missing_required_fields": [name for name in _REQUIRED if name not in frame],
        "missing_values": {}, "invalid_values": {}, "invalid_rows": 0, "future_rows": 0,
        "return_rows": 0, "purchase_rows": 0, "unavailable_features": [],
        "customer_missing_features": [], "currency_conflicts": [],
        "currency_assumption": "Unspecified currencies are assumed consistent only when all purchase currencies are unspecified.",
        "formula_assumptions": {name: FEATURE_DEFINITIONS[name] for name in (
            "std_order_value", "std_days_between_orders", "recency_to_gap_ratio",
            "avg_unit_price", "return_rate", "spend_trend", "frequency_trend")},
        # Enabled only after rebuilding all four preserved snapshots in
        # tests/test_feature_parity.py (17,119 rows; all 22 columns; atol=1e-9).
        "training_parity_verified": True,
        "training_parity_scope": "22 features; 17119 rows; four full_train.csv snapshots; online-retail-ii product profile; atol=1e-9. This verifies the reference pipeline, not individual uploads or the complete historical environment. Generic product IDs are retained, not certified as training-corpus IDs.",
        "duplicate_rows": int(duplicate.sum()),
        "product_policy": product_policy,
        "excluded_product_rows": 0,
    }
    as_of = _utc(analysis_date) if analysis_date is not None else None

    def finish(rows=()):
        features = pd.DataFrame(rows, columns=["Customer ID", "snapshot", *FEATURE_COLUMNS])
        features.attrs["feature_version"] = FEATURE_VERSION
        features.attrs["diagnostics"] = diagnostics
        return FeatureSnapshot(features, as_of, diagnostics)

    if diagnostics["missing_required_fields"]:
        return finish()
    for name in ("unit_price", "product_id", "country"):
        if name not in frame:
            frame[name] = np.nan
    for name in (*_REQUIRED, "unit_price", "product_id", "country"):
        diagnostics["missing_values"][name] = int(_blank(frame[name]).sum())
    # format='mixed' avoids inferring a single format from the first row.
    frame["invoice_date"] = pd.to_datetime(frame["invoice_date"], errors="coerce",
                                           utc=True, format="mixed").dt.tz_convert(None)
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce")
    raw_prices = frame["unit_price"].copy()
    frame["unit_price"] = pd.to_numeric(raw_prices, errors="coerce")
    diagnostics["invalid_values"]["unit_price"] = int(
        (~_blank(raw_prices) & (frame["unit_price"].isna()
                               | ~np.isfinite(frame["unit_price"])
                               | frame["unit_price"].le(0))).sum())
    valid = (~_blank(frame["customer_id"]) & ~_blank(frame["invoice_id"])
             & frame["invoice_date"].notna() & np.isfinite(frame["quantity"])
             & frame["quantity"].ne(0))
    known_price = frame["unit_price"].notna()
    valid &= ~known_price | (np.isfinite(frame["unit_price"]) & frame["unit_price"].gt(0))
    diagnostics["invalid_rows"] = int((~valid).sum())
    if as_of is None and valid.any():
        as_of = frame.loc[valid, "invoice_date"].max().normalize() + pd.Timedelta(days=1)
    if as_of is None:
        return finish()
    future = frame["invoice_date"].ge(as_of)
    diagnostics["future_rows"] = int((valid & future).sum())
    frame = frame.loc[valid & ~future].copy()
    if product_policy == "auto":
        codes = frame.loc[~_blank(frame["product_id"]), "product_id"].astype("string")
        products = codes.str.fullmatch(_RETAIL_PRODUCT, na=False)
        recognized = products | codes.str.strip().str.fullmatch(_RETAIL_PRODUCT, na=False) | codes.str.fullmatch(_RETAIL_SPECIAL, na=False)
        product_policy = "online-retail-ii" if products.any() and recognized.all() else "generic"
        diagnostics["product_policy"] = product_policy
    if product_policy == "online-retail-ii":
        # Missing IDs must invalidate features, not disappear to force a score.
        product = _blank(frame["product_id"]) | frame["product_id"].astype("string").str.fullmatch(_RETAIL_PRODUCT, na=False)
        diagnostics["excluded_product_rows"] = int((~product).sum())
        frame = frame.loc[product].copy()
    if frame.empty:
        return finish()
    status = (frame["status"].astype("string").str.strip().str.lower()
              if "status" in frame else pd.Series("", index=frame.index))
    returned = (frame["quantity"].lt(0)
                | frame["invoice_id"].astype("string").str.strip().str.upper().str.startswith("C")
                | status.isin(["cancelled", "canceled", "cancel", "returned", "return", "refund", "refunded"]))
    for flag in ("is_return", "is_cancelled"):
        if flag in frame:
            returned |= frame[flag].astype("string").str.strip().str.lower().isin(
                ("true", "1", "1.0", "yes", "y"))
    frame["_returned"] = returned.fillna(False)
    diagnostics["return_rows"] = int(frame["_returned"].sum())
    purchases = frame.loc[~frame["_returned"]].copy()
    diagnostics["purchase_rows"] = len(purchases)
    purchases["_value"] = purchases["quantity"] * purchases["unit_price"]
    frame["_value"] = frame["quantity"] * frame["unit_price"]
    returned_items = frame.loc[frame["_returned"]]
    returns_by_customer = returned_items.groupby(
        "customer_id", sort=False)["_value"].agg(lambda values: values.abs().sum())
    unknown_returns = set(returned_items.loc[returned_items["unit_price"].isna(), "customer_id"])
    rows = []
    for customer_id, items in purchases.groupby("customer_id", sort=False):
        orders = items.groupby("invoice_id", sort=False).agg(
            date=("invoice_date", "min"), value=("_value", "sum"))
        orders = orders.sort_values("date", kind="stable")
        count = len(orders)
        days = (as_of - orders["date"]).dt.total_seconds() / 86400
        gaps = orders["date"].diff().dt.total_seconds().dropna() / 86400
        gap = float(gaps.mean()) if len(gaps) else np.nan
        recent = days.lt(90)
        prior = days.ge(90) & days.lt(180)
        revenue = float(orders["value"].sum())
        units = float(items["quantity"].sum())
        return_value = float(returns_by_customer.get(customer_id, 0.0))
        latest_country = items.sort_values("invoice_date", kind="stable")["country"].iloc[-1]
        row = {
            "Customer ID": customer_id, "snapshot": as_of,
            "recency": float(days.iloc[-1]), "frequency": count,
            "monetary": revenue, "avg_order_value": revenue / count,
            "std_order_value": _std(orders["value"]), "tenure": float(days.iloc[0]),
            "avg_days_between_orders": gap, "std_days_between_orders": _std(gaps),
            "recency_to_gap_ratio": float(days.iloc[-1]) / max(gap, 1),
            "is_single_order": int(count == 1), "n_unique_products": items["product_id"].nunique(),
            "avg_basket_size": units / count, "avg_unit_price": float(items["unit_price"].mean()),
            "return_rate": min(1.0, return_value / revenue) if revenue > 0 else np.nan,
            "orders_last_30d": int(days.lt(30).sum()),
            "orders_last_60d": int(days.lt(60).sum()),
            "orders_last_90d": int(recent.sum()),
            "spend_last_90d": float(orders.loc[recent, "value"].sum()),
            "spend_trend": _trend(orders.loc[recent, "value"].sum(), orders.loc[prior, "value"].sum()),
            "frequency_trend": _trend(int(recent.sum()), int(prior.sum())),
            "is_uk": int(str(latest_country).strip().lower() in ("united kingdom", "uk")),
            "weekend_share": float(items["invoice_date"].dt.day_of_week.ge(5).mean()),
        }
        unavailable = []
        if "currency" in items:
            currencies = items["currency"].astype("string").str.strip().str.upper()
            known_currencies = sorted(currencies.loc[~_blank(currencies)].unique().tolist())
            if len(known_currencies) > 1 or (known_currencies and _blank(currencies).any()):
                diagnostics["currency_conflicts"].append({
                    "customer_id": customer_id, "currencies": known_currencies,
                    "missing_currency_rows": int(_blank(currencies).sum())})
                unavailable.extend(_PRICE_FEATURES)
        if items["unit_price"].isna().any():
            unavailable.extend(_PRICE_FEATURES)
        if customer_id in unknown_returns:
            unavailable.append("return_rate")
        if _blank(items["product_id"]).any():
            unavailable.append("n_unique_products")
        if pd.isna(latest_country) or not str(latest_country).strip():
            unavailable.append("is_uk")
        for feature in unavailable:
            row[feature] = np.nan
        if unavailable:
            diagnostics["customer_missing_features"].append(
                {"customer_id": customer_id, "features": unavailable})
        diagnostics["unavailable_features"] = list(dict.fromkeys(
            [*diagnostics["unavailable_features"], *unavailable]))
        rows.append(row)
    observed_gaps = [row["avg_days_between_orders"] for row in rows
                     if np.isfinite(row["avg_days_between_orders"])]
    median_gap = float(np.median(observed_gaps)) if observed_gaps else 0.0
    for row in rows:
        if not np.isfinite(row["avg_days_between_orders"]):
            row["avg_days_between_orders"] = median_gap
        row["recency_to_gap_ratio"] = row["recency"] / max(row["avg_days_between_orders"], 1)
    return finish(rows)
