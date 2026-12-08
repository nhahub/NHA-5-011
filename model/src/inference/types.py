from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable
import hashlib
import json

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "customer_id",
    "model_id",
    "model_version",
    "status",
    "health",
    "warning",
    "error",
    "threshold",
    "horizon_days",
    "churn_probability",
    "churn_prediction",
    "cluster",
    "cluster_name",
    "p_alive",
    "expected_purchases",
    "bgnbd_no_purchase_probability",
]


@dataclass
class ModelStatus:
    model_id: str
    model_version: str
    status: str
    error: str | None = None
    threshold: float | None = None
    warning: str | None = None
    horizon_days: float | None = None
    artifact_paths: list[str] | None = None
    info: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "status": self.status,
            "health": (
                "unavailable" if self.status != "available"
                else "warning" if self.warning
                else "healthy"
            ),
            "error": self.error,
            "threshold": self.threshold,
            "warning": self.warning,
            "info": self.info,
            "horizon_days": self.horizon_days,
            "artifact_paths": list(self.artifact_paths or []),
        }


def fingerprint(paths: Iterable[Path], *, extra: str = "") -> str:
    """Hash model, preprocessing, and metadata files into a stable version id."""
    digest = hashlib.sha256()
    digest.update(extra.encode("utf-8"))
    for path in sorted((Path(p) for p in paths), key=lambda p: str(p)):
        digest.update(str(path.name).encode("utf-8"))
        if not path.is_file():
            digest.update(b"<missing>")
            continue
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return f"sha256:{digest.hexdigest()}"


def validate_feature_row(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select model features in their persisted training order and validate one row."""
    if frame.shape[0] != 1:
        raise ValueError("adapter expects exactly one customer row")
    if not frame.columns.is_unique:
        raise ValueError("input contains duplicate column names")
    missing = [name for name in features if name not in frame.columns]
    if missing:
        raise ValueError(f"missing required features: {missing}")
    try:
        ordered = frame.loc[:, features].apply(pd.to_numeric, errors="raise")
        values = ordered.to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"model features must be numeric: {exc}") from exc
    if not np.isfinite(values).all():
        unavailable = [name for position, name in enumerate(features)
                       if not np.isfinite(values[:, position]).all()]
        raise ValueError("Unavailable customer features: " + ", ".join(unavailable) + ". Supply the source data; missing values are not guessed.")
    return ordered


class ModelAdapter:
    def __init__(self, model_id: str, version: str):
        self.model_id = model_id
        self.version = version
        self.status = "unavailable"
        self.error: str | None = None
        self.warning: str | None = None
        self.info: str | None = None
        self.threshold: float | None = None
        self.horizon_days: float | None = None
        self.uses_request_horizon = False
        self.artifact_paths: list[str] = []
        self.features: list[str] = []

    def status_record(self) -> dict[str, Any]:
        return ModelStatus(
            model_id=self.model_id,
            model_version=self.version,
            status=self.status,
            error=self.error,
            threshold=self.threshold,
            warning=self.warning,
            horizon_days=self.horizon_days,
            artifact_paths=self.artifact_paths,
            info=self.info,
        ).as_dict()

    def unavailable(self, reason: str) -> None:
        self.status = "unavailable"
        self.error = reason

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict[str, Any]:
        raise NotImplementedError


class UnavailableAdapter(ModelAdapter):
    def __init__(
        self,
        model_id: str,
        version: str,
        reason: str,
        *,
        threshold: float | None = None,
    ):
        super().__init__(model_id, version)
        self.threshold = threshold
        self.unavailable(reason)

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict[str, Any]:
        raise RuntimeError(self.error or "model is unavailable")


def read_json(path: Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"metadata must be a JSON object: {path}")
    return value
