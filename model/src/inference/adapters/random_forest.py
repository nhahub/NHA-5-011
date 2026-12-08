from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import InconsistentVersionWarning

from ..types import ModelAdapter, fingerprint, validate_feature_row
from ..model_runtime import invoke_model_worker


class RandomForestAdapter(ModelAdapter):
    supports_batch_prediction = True
    sklearn_version = "1.7.2"

    def __init__(self, root: Path, *, allow_isolated: bool = True):
        self.root = Path(root)
        self.isolated = False
        path = Path(root) / "models" / "prediction" / "churn_model.joblib"
        super().__init__("random_forest", fingerprint([path]))
        self.artifact_paths = [str(path.resolve())]
        self.horizon_days = 90.0
        if not path.is_file():
            self.unavailable(f"Random Forest artifact not found: {path}")
            return
        try:
            if sklearn.__version__ != self.sklearn_version:
                if not allow_isolated:
                    raise RuntimeError(f"Random Forest requires scikit-learn {self.sklearn_version}; found {sklearn.__version__}")
                response = invoke_model_worker(self.root, {"operation": "status"}, model_id=self.model_id)
                if response.get("model_version") != self.version:
                    raise ValueError("isolated runtime artifact version does not match the registry")
                self.features = response["features"]
                self.threshold = float(response["threshold"])
                if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
                    raise ValueError("artifact threshold must be finite and within [0, 1]")
                self.warning = "; ".join(response["warnings"]) or None
                self.isolated = True
                self.info = f"Inference uses isolated .venv-rf with scikit-learn {self.sklearn_version}, matching the artifact's recorded version. Other historical training dependencies are not fully certified."
                self.status = "available"
                return
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", InconsistentVersionWarning)
                package = joblib.load(path)
            self.warning = "; ".join(dict.fromkeys(str(w.message) for w in caught)) or None
            required = {"model", "feature_columns", "threshold", "positive_class"}
            missing = sorted(required.difference(package))
            if missing:
                raise ValueError(f"artifact is missing keys: {missing}")
            self.model = package["model"]
            self.features = list(package["feature_columns"])
            if not self.features or len(set(self.features)) != len(self.features):
                raise ValueError("artifact feature_columns must be a non-empty unique list")
            self.threshold = float(package["threshold"])
            if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
                raise ValueError("artifact threshold must be finite and within [0, 1]")
            classes = list(self.model.classes_)
            if package["positive_class"] not in classes:
                raise ValueError("positive_class is not present in model.classes_")
            self.positive_index = classes.index(package["positive_class"])
            self.status = "available"
            self.error = None
        except Exception as exc:
            self.unavailable(f"Unable to load Random Forest artifact: {exc}")

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict:
        data = validate_feature_row(row, self.features)
        return self.predict_many(data, horizon_days).iloc[0].to_dict()

    def predict_many(self, frame: pd.DataFrame, horizon_days: float) -> pd.DataFrame:
        if not frame.columns.is_unique:
            raise ValueError("input contains duplicate column names")
        missing = [name for name in self.features if name not in frame]
        if missing:
            raise ValueError(f"missing required features: {missing}")
        data = frame.loc[:, self.features].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError("model features must contain only finite numeric values")
        if self.isolated:
            response = invoke_model_worker(self.root, {
                "operation": "predict", "model_version": self.version,
                "columns": self.features, "rows": data.to_numpy(dtype=float).tolist(),
            }, model_id=self.model_id)
            if response.get("model_version") != self.version:
                raise ValueError("isolated runtime artifact version changed during inference")
            probabilities = np.asarray([row["churn_probability"] for row in response["predictions"]], dtype=float)
            if response.get("warnings"):
                raise RuntimeError("Random Forest inference produced warnings: " + "; ".join(response["warnings"]))
        else:
            output = np.asarray(self.model.predict_proba(data), dtype=np.float64)
            if output.shape != (len(frame), len(self.model.classes_)):
                raise ValueError("Random Forest returned an unexpected probability shape")
            probabilities = output[:, self.positive_index]
        if probabilities.shape != (len(frame),):
            raise ValueError("Random Forest returned an unexpected probability shape")
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("Random Forest returned a non-finite or out-of-range probability")
        return pd.DataFrame({
            "churn_probability": probabilities,
            "churn_prediction": (probabilities >= self.threshold).astype(int),
        }, index=frame.index)
