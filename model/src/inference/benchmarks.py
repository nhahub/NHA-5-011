"""Historical evaluation evidence, not a benchmark run or a classifier league table."""
import json
from pathlib import Path

import pandas as pd

from src.integration.workflow import CHURN_IDS, MODEL_IDS, MODEL_LABELS

METRICS = (
    ("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"),
    ("F1", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Brier", "brier"),
    ("Threshold", "threshold"), ("Threshold policy", "policy"),
    ("Recall at top 10%", "recall@10%"), ("Precision at top 10%", "precision@10%"),
    ("Predicted positive share", "predicted_positive_share"),
    ("True negatives", "tn"), ("False positives", "fp"),
    ("False negatives", "fn"), ("True positives", "tp"),
)


def load_evidence(root):
    path = Path(root) / "deep learning" / "results" / "final_test_metrics.csv"
    records = {}
    if path.is_file():
        try:
            table = pd.read_csv(path)
            for model, key in [("random_forest", "rf_production"), ("deep_learning_ftt", "ftt_val")]:
                matches = table.loc[table["model"].eq(key)]
                if len(matches) == 1:
                    row = matches.iloc[0].where(pd.notna(matches.iloc[0]), None).to_dict()
                    row["source"] = "deep learning/results/final_test_metrics.csv"
                    row["split"] = "Reported test set"
                    counts = [row.get(name) for name in ("tn", "fp", "fn", "tp")]
                    row["rows"] = int(sum(counts)) if all(isinstance(v, (int, float)) and pd.notna(v) for v in counts) else None
                    records[model] = row
        except (KeyError, ValueError, OSError, pd.errors.ParserError):
            pass
    return records


def performance_table(root, statuses, segmentation_metrics=None):
    records = load_evidence(root)
    runtime = {row["model_id"]: row for row in statuses}
    result = []

    def add(label, values):
        result.append({"Measure": label, **{MODEL_LABELS[key]: values.get(key, "Unavailable") for key in MODEL_IDS}})

    for label, key in METRICS:
        values = {}
        for model in MODEL_IDS:
            value = records.get(model, {}).get(key)
            if model not in CHURN_IDS:
                values[model] = "Not applicable"
            elif value is None or pd.isna(value):
                values[model] = "Unavailable"
            elif isinstance(value, str):
                values[model] = value
            elif key in {"tn", "fp", "fn", "tp"}:
                values[model] = f"{int(value):,}"
            else:
                values[model] = f"{float(value):.4f}"
        add(label, values)
    for label, key in [("Evaluation source", "source"), ("Evaluation split", "split"), ("Evaluation rows", "rows")]:
        add(label, {model: str(records.get(model, {}).get(key) or "Unavailable") for model in MODEL_IDS})
    add("Runtime status", {model: runtime.get(model, {}).get("status", "unavailable").title() for model in MODEL_IDS})
    specifics = {model: "Not applicable" if model in CHURN_IDS else "Unavailable" for model in MODEL_IDS}
    if segmentation_metrics:
        specifics["kmeans"] = "; ".join(f"{key}: {value}" for key, value in segmentation_metrics.items()
            if key in {"k", "silhouette", "inertia", "davies_bouldin"}) or "Unavailable"
    add("Model-specific metrics", specifics)
    return pd.DataFrame(result, columns=["Measure", *[MODEL_LABELS[key] for key in MODEL_IDS]])
