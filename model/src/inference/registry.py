from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .adapters import (
    DeepLearningAdapter,
    ImprovedBGNBDAdapter,
    KMeansAdapter,
    RandomForestAdapter,
)
from .types import OUTPUT_COLUMNS, ModelAdapter, validate_feature_row


class ModelRegistry:
    """Load and compare the project's existing inference artifacts, without training."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[2]
        self._adapter_factories: dict[str, Callable[[], ModelAdapter]] = {
            "random_forest": lambda: RandomForestAdapter(self.root),
            "kmeans": lambda: KMeansAdapter(self.root),
            "deep_learning_ftt": lambda: DeepLearningAdapter(self.root),
            "bgnbd_improved": lambda: ImprovedBGNBDAdapter(self.root),
        }
        self._adapters_by_key: dict[str, ModelAdapter] = {}
        self._adapters_by_id: dict[str, ModelAdapter] = {}

    def _load_adapter(self, key: str) -> ModelAdapter:
        if key not in self._adapters_by_key:
            adapter = self._adapter_factories[key]()
            self._adapters_by_key[key] = adapter
            self._adapters_by_id[adapter.model_id] = adapter
        return self._adapters_by_key[key]

    def _resolve_adapter(self, model_id: str) -> ModelAdapter | None:
        adapter = self._adapters_by_id.get(model_id)
        if adapter is not None:
            return adapter
        if model_id in self._adapter_factories:
            return self._load_adapter(model_id)
        if model_id.startswith("deep_learning_"):
            final_adapter = self._load_adapter("deep_learning_ftt")
            if final_adapter.model_id == model_id:
                return final_adapter
        return None

    def _all_adapters(self) -> list[ModelAdapter]:
        adapters = []
        seen = set()
        for key in self._adapter_factories:
            adapter = self._load_adapter(key)
            if adapter.model_id not in seen:
                adapters.append(adapter)
                seen.add(adapter.model_id)
        return adapters

    def statuses(self) -> list[dict]:
        """Return one diagnostic record per registered model artifact."""
        return [adapter.status_record() for adapter in self._all_adapters()]

    def segment_profiles(self) -> pd.DataFrame:
        """Return current segmentation profile records with cluster as a column."""
        adapter = self._load_adapter("kmeans")
        profiles = getattr(adapter, "profiles", None)
        if adapter.status != "available" or not isinstance(profiles, pd.DataFrame):
            detail = adapter.error or "segmentation artifact has no profile table"
            raise RuntimeError(f"Segmentation profiles unavailable: {detail}")
        result = profiles.copy()
        if "cluster" not in result.columns:
            result = result.reset_index()
            if "cluster" not in result.columns:
                result = result.rename(columns={result.columns[0]: "cluster"})
        return result.reset_index(drop=True)

    def compare(
        self,
        frame: pd.DataFrame,
        model_ids: Iterable[str] | None = None,
        horizon_days: float = 90,
    ) -> pd.DataFrame:
        """Score each input customer with each selected adapter, preserving row-local errors."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        try:
            horizon = float(horizon_days)
        except (TypeError, ValueError) as exc:
            raise ValueError("horizon_days must be a positive finite number") from exc
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("horizon_days must be a positive finite number")

        if model_ids is None:
            selected_adapters = self._all_adapters()
        else:
            if isinstance(model_ids, str):
                selected = [model_ids]
            else:
                selected = list(model_ids)
            if len(set(selected)) != len(selected):
                raise ValueError("model_ids must not contain duplicates")
            selected_adapters = []
            unknown = []
            for model_id in selected:
                adapter = self._resolve_adapter(model_id)
                if adapter is None:
                    unknown.append(model_id)
                else:
                    selected_adapters.append(adapter)
            if unknown:
                raise ValueError(f"Unknown model id(s): {unknown}")
            resolved_ids = [adapter.model_id for adapter in selected_adapters]
            if len(set(resolved_ids)) != len(resolved_ids):
                raise ValueError("model_ids must not resolve to duplicate models")

        if "customer_id" in frame.columns:
            customer_ids = frame["customer_id"].tolist()
        elif "Customer ID" in frame.columns:
            customer_ids = frame["Customer ID"].tolist()
        else:
            customer_ids = frame.index.tolist()

        records = []
        for adapter in selected_adapters:
            reported_horizon = (
                horizon if adapter.uses_request_horizon else adapter.horizon_days
            )
            prediction_horizon = reported_horizon if reported_horizon is not None else horizon
            batch_results = None
            if adapter.status == "available" and getattr(adapter, "supports_batch_prediction", False):
                batch_results = {}
                valid_positions = []
                for position in range(len(frame)):
                    try:
                        validate_feature_row(frame.iloc[[position]], adapter.features)
                        valid_positions.append(position)
                    except Exception as exc:
                        batch_results[position] = exc
                if valid_positions:
                    try:
                        predictions = adapter.predict_many(frame.iloc[valid_positions], prediction_horizon)
                        if len(predictions) != len(valid_positions):
                            raise ValueError("model batch returned an unexpected prediction shape")
                        batch_results.update(zip(valid_positions, predictions.to_dict("records")))
                    except Exception as exc:
                        # A runtime failure is not retried once per customer and
                        # never invokes a different model or a simulated score.
                        batch_results.update((position, exc) for position in valid_positions)
            for position in range(len(frame)):
                record = {
                    "customer_id": customer_ids[position],
                    "model_id": adapter.model_id,
                    "model_version": adapter.version,
                    "status": adapter.status,
                    "health": (
                        "unavailable" if adapter.status != "available"
                        else "warning" if adapter.warning
                        else "healthy"
                    ),
                    "warning": adapter.warning,
                    "error": adapter.error,
                    "threshold": adapter.threshold,
                    "horizon_days": reported_horizon,
                    "churn_probability": np.nan,
                    "churn_prediction": np.nan,
                    "cluster": np.nan,
                    "cluster_name": None,
                    "p_alive": np.nan,
                    "expected_purchases": np.nan,
                    "bgnbd_no_purchase_probability": np.nan,
                }
                if adapter.status == "available":
                    try:
                        prediction = (
                            batch_results[position] if batch_results is not None
                            else adapter.predict_one(frame.iloc[[position]], prediction_horizon)
                        )
                        if isinstance(prediction, Exception):
                            raise prediction
                        record.update(prediction)
                        record["status"] = "available"
                        record["error"] = None
                    except Exception as exc:
                        record["status"] = "error"
                        record["health"] = "error"
                        record["error"] = str(exc)
                records.append(record)
        return pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS)

    def score_bgnbd(self, frame: pd.DataFrame, horizon_days: float = 90) -> pd.DataFrame:
        """Score every customer with BG/NBD as a separate portfolio sidecar."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        try:
            horizon = float(horizon_days)
        except (TypeError, ValueError) as exc:
            raise ValueError("horizon_days must be a positive finite number") from exc
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError("horizon_days must be a positive finite number")

        adapter = self._resolve_adapter("bgnbd_improved")
        if adapter is None:
            raise ValueError("Unknown model id: bgnbd_improved")
        if "customer_id" in frame.columns:
            customer_ids = frame["customer_id"].tolist()
        elif "Customer ID" in frame.columns:
            customer_ids = frame["Customer ID"].tolist()
        else:
            customer_ids = frame.index.tolist()

        records = []
        batch_predictions = None
        if adapter.status == "available":
            try:
                batch_predictions = adapter.predict_many(frame, horizon)
            except Exception:
                # Preserve the registry's row-local error contract when one row
                # is malformed, while keeping the valid path vectorized.
                batch_predictions = None

        for position in range(len(frame)):
            record = {
                "customer_id": customer_ids[position],
                "model_id": adapter.model_id,
                "model_version": adapter.version,
                "status": adapter.status,
                "health": (
                    "unavailable" if adapter.status != "available"
                    else "warning" if adapter.warning else "healthy"
                ),
                "warning": adapter.warning,
                "error": adapter.error,
                "threshold": adapter.threshold,
                "horizon_days": horizon if adapter.uses_request_horizon else adapter.horizon_days,
                "churn_probability": np.nan,
                "churn_prediction": np.nan,
                "cluster": np.nan,
                "cluster_name": None,
                "p_alive": np.nan,
                "expected_purchases": np.nan,
                "bgnbd_no_purchase_probability": np.nan,
            }
            if adapter.status == "available":
                try:
                    prediction = (
                        batch_predictions.iloc[position].to_dict()
                        if batch_predictions is not None
                        else adapter.predict_one(frame.iloc[[position]], horizon)
                    )
                    record.update(prediction)
                    record["status"] = "available"
                    record["health"] = "warning" if adapter.warning else "healthy"
                    record["error"] = None
                except Exception as exc:
                    record["status"] = "error"
                    record["health"] = "error"
                    record["error"] = str(exc)
            records.append(record)
        return pd.DataFrame.from_records(records, columns=OUTPUT_COLUMNS)


def to_csv(frame: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    """Write comparison results to CSV and return the destination path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False, **kwargs)
    return destination


def to_json(frame: pd.DataFrame, path: str | Path, **kwargs) -> Path:
    """Write comparison results to JSON records and return the destination path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("orient", "records")
    kwargs.setdefault("force_ascii", False)
    frame.to_json(destination, **kwargs)
    return destination
