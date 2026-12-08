"""Small, pure presentation transforms. Never substitute a model or missing score."""
import pandas as pd


def risk_bands(probabilities, threshold):
    values = pd.to_numeric(probabilities, errors="coerce")
    result = pd.Series("Unavailable", index=values.index)
    if threshold is None or pd.isna(threshold):
        return result
    result.loc[values.notna() & values.lt(threshold / 2)] = "Low"
    result.loc[values.ge(threshold / 2) & values.lt(threshold)] = "Medium"
    result.loc[values.ge(threshold)] = "High"
    return result


def customer_view(analysis, primary_model, warehouse=None):
    if analysis is None:
        frame = warehouse.copy() if warehouse is not None else pd.DataFrame()
        if "risk_band" in frame:
            frame["risk_band"] = frame["risk_band"].fillna("Unavailable").str.title()
    else:
        frame = analysis.features.copy()
        frame = frame.rename(columns={"Customer ID": "customer_id"}).drop(columns=["snapshot"], errors="ignore")
        frame["customer_id"] = frame["customer_id"].astype(str)
        results = analysis.results
        for model_id, fields in [
            (primary_model, ["churn_probability", "churn_prediction", "threshold"]),
            ("kmeans", ["cluster", "cluster_name"]),
            ("bgnbd_improved", ["p_alive", "expected_purchases", "bgnbd_no_purchase_probability"]),
        ]:
            scored = results.loc[results["model_id"].eq(model_id) & results["status"].eq("available")].copy()
            columns = [name for name in fields if name in scored]
            if not scored.empty:
                scored["customer_id"] = scored["customer_id"].astype(str)
                frame = frame.merge(scored[["customer_id", *columns]], on="customer_id", how="left", validate="one_to_one")
        frame = frame.rename(columns={"churn_prediction": "churn_predicted", "cluster": "cluster_id", "cluster_name": "segment_name"})
        threshold = frame["threshold"].dropna().iloc[0] if "threshold" in frame and frame["threshold"].notna().any() else None
        frame["risk_band"] = risk_bands(frame.get("churn_probability", pd.Series(None, index=frame.index)), threshold)
    for column in ["customer_id", "churn_probability", "churn_predicted", "risk_band", "segment_name",
                   "recency", "frequency", "monetary", "orders_last_90d"]:
        if column not in frame:
            frame[column] = "Unavailable" if column in {"risk_band", "segment_name"} else None
    if not frame.empty:
        frame["customer_id"] = frame["customer_id"].astype(str)
    return frame


def headline_metrics(frame):
    predicted = pd.to_numeric(frame.get("churn_predicted", pd.Series(dtype=float)), errors="coerce")
    active = pd.to_numeric(frame.get("orders_last_90d", pd.Series(dtype=float)), errors="coerce")
    return {
        "customers": len(frame), "scored": int(predicted.notna().sum()),
        "churn_rate": float(predicted.mean()) if predicted.notna().any() else None,
        "high_risk": int(frame["risk_band"].eq("High").sum()) if predicted.notna().any() else None,
        "active": int(active.gt(0).sum()) if active.notna().any() else None,
    }
