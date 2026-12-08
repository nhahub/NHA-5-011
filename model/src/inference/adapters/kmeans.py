from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from ..types import ModelAdapter, fingerprint, validate_feature_row


class KMeansAdapter(ModelAdapter):
    def __init__(self, root: Path):
        path = Path(root) / "models" / "segmentation" / "segmentation_model.joblib"
        super().__init__("kmeans", fingerprint([path]))
        self.artifact_paths = [str(path.resolve())]
        self.profiles = None
        if not path.is_file():
            self.unavailable(f"Current segmentation artifact not found: {path}")
            return
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", InconsistentVersionWarning)
                package = joblib.load(path)
            self.warning = "; ".join(str(w.message) for w in caught) or None
            required = {"kmeans", "scaler", "features", "log_cols", "cluster_names", "profiles"}
            missing = sorted(required.difference(package))
            if missing:
                raise ValueError(f"artifact is missing keys: {missing}")
            self.model = package["kmeans"]
            self.scaler = package["scaler"]
            self.features = list(package["features"])
            self.log_cols = list(package["log_cols"])
            self.cluster_names = package["cluster_names"]
            self.profiles = package["profiles"]
            if not self.features or len(set(self.features)) != len(self.features):
                raise ValueError("artifact features must be a non-empty unique list")
            if not set(self.log_cols).issubset(self.features):
                raise ValueError("artifact log_cols must be a subset of features")
            n_clusters = int(self.model.n_clusters)
            for cluster in range(n_clusters):
                if cluster not in self.cluster_names and str(cluster) not in self.cluster_names:
                    raise ValueError(f"cluster_names has no label for cluster {cluster}")
            self.status = "available"
            self.error = None
        except Exception as exc:
            self.unavailable(f"Unable to load current segmentation artifact: {exc}")

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict:
        data = validate_feature_row(row, self.features).astype(np.float64).copy()
        if self.log_cols:
            logged = data.loc[:, self.log_cols].to_numpy(dtype=np.float64)
            if (logged < 0).any():
                raise ValueError(f"negative values are not allowed in log_cols: {self.log_cols}")
            data.loc[:, self.log_cols] = np.log1p(data.loc[:, self.log_cols])
        scaled = np.asarray(self.scaler.transform(data), dtype=np.float64)
        if not np.isfinite(scaled).all():
            raise ValueError("segmentation preprocessing returned non-finite values")
        cluster_values = np.asarray(self.model.predict(scaled))
        if cluster_values.shape != (1,) or not np.isfinite(cluster_values.astype(float)).all():
            raise ValueError("KMeans returned an invalid cluster value")
        cluster = int(cluster_values[0])
        if cluster < 0 or cluster >= int(self.model.n_clusters):
            raise ValueError(f"KMeans returned cluster outside model range: {cluster}")
        name = self.cluster_names.get(cluster, self.cluster_names.get(str(cluster)))
        if name is None:
            raise ValueError(f"cluster_names has no label for cluster {cluster}")
        return {"cluster": cluster, "cluster_name": str(name)}
