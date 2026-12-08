from __future__ import annotations

import hashlib
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

from ..types import ModelAdapter, fingerprint, read_json, validate_feature_row
from ..model_runtime import invoke_model_worker


class DeepLearningAdapter(ModelAdapter):
    """Use the project's existing ChurnDLPredictor for the final selected model."""

    supports_batch_prediction = True

    def __init__(self, root: Path, *, allow_isolated: bool = True):
        self.root = Path(root)
        self.model_dir = self.root / "deep learning" / "models"
        self.meta_path = self.model_dir / "final_dl.json"
        self.predict_path = self.root / "deep learning" / "src" / "predict.py"
        self.meta: dict = {}
        self.family = "ftt"
        self.predictor = None
        self.isolated = False
        version_files = [
            self.meta_path,
            self.model_dir / "final_dl.pt",
            self.model_dir / "final_tabnet.zip",
            self.model_dir / "preprocessor.joblib",
            self.predict_path,
            self.predict_path.parent / "preprocess.py",
            self.predict_path.parent / "models.py",
        ]
        super().__init__("deep_learning_ftt", fingerprint(version_files))
        self.artifact_paths = [str(path.resolve()) for path in version_files]
        self.horizon_days = 90.0
        if not self.meta_path.is_file():
            self.unavailable(f"Final DL metadata not found: {self.meta_path}")
            return
        try:
            self.meta = read_json(self.meta_path)
            self.family = str(self.meta["family"]).lower()
            if self.family not in {"ftt", "mlp", "tabnet"}:
                raise ValueError(f"unsupported final DL family: {self.family}")
            self.model_id = f"deep_learning_{self.family}"
            self.threshold = float(self.meta["threshold"])
            if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
                raise ValueError("final DL threshold must be finite and within [0, 1]")
            prep_name = self.meta.get("preprocessor")
            if not prep_name:
                raise ValueError("final DL metadata has no preprocessor path")
            prep_path = self.model_dir / prep_name
            if not prep_path.is_file():
                raise FileNotFoundError(f"serialized preprocessor not found: {prep_path}")
            checkpoint_name = "final_tabnet.zip" if self.family == "tabnet" else "final_dl.pt"
            checkpoint = self.model_dir / checkpoint_name
            if not checkpoint.is_file():
                raise FileNotFoundError(f"final DL checkpoint not found: {checkpoint}")
            if not self.predict_path.is_file():
                raise FileNotFoundError(f"DL predictor source not found: {self.predict_path}")

            requirements = ["torch"]
            if self.family == "tabnet":
                requirements.append("pytorch_tabnet")
            missing = [name for name in requirements if importlib.util.find_spec(name) is None]
            if missing:
                if not allow_isolated:
                    raise ModuleNotFoundError(f"missing optional dependencies: {', '.join(missing)}")
                response = invoke_model_worker(self.root, {"operation": "status"})
                if response.get("model_version") != self.version:
                    raise ValueError("isolated runtime artifact version does not match the registry")
                self.features = response.get("features", [])
                self.isolated = True
                self.info = (
                    "Inference runs in the isolated .venv-models CPU runtime; "
                    "the app remains in .venv without importing PyTorch."
                )
                if response.get("warnings"):
                    self.warning = "; ".join(response["warnings"])
            else:
                self.predictor = self._load_existing_predictor()
                self.features = list(self.predictor.features)
            if (not isinstance(self.features, list) or not self.features
                    or any(not isinstance(name, str) for name in self.features)
                    or len(set(self.features)) != len(self.features)):
                raise ValueError("serialized DL preprocessor has no feature order")
            self.status = "available"
            self.error = None
        except Exception as exc:
            self.unavailable(f"Final deep-learning model unavailable: {exc}")

    def _load_existing_predictor(self):
        source_dir = self.predict_path.parent.resolve()
        namespace = "_cirp_dl_src_" + hashlib.sha256(
            str(source_dir).encode("utf-8")
        ).hexdigest()[:12]
        if namespace not in sys.modules:
            package = types.ModuleType(namespace)
            package.__path__ = [str(source_dir)]
            package.__package__ = namespace
            sys.modules[namespace] = package

        module_name = f"{namespace}.predict"
        spec = importlib.util.spec_from_file_location(module_name, self.predict_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Unable to load DL predictor source: {self.predict_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(module_name, None)
            raise

        preprocess_module = importlib.import_module(f"{namespace}.preprocess")
        previous_preprocess = sys.modules.get("preprocess")
        sys.modules["preprocess"] = preprocess_module
        try:
            return module.ChurnDLPredictor(model_dir=self.model_dir)
        finally:
            if previous_preprocess is None:
                sys.modules.pop("preprocess", None)
            else:
                sys.modules["preprocess"] = previous_preprocess

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict:
        data = validate_feature_row(row, self.features)
        return self.predict_many(data, horizon_days).iloc[0].to_dict()

    def predict_many(self, frame: pd.DataFrame, horizon_days: float) -> pd.DataFrame:
        if not frame.columns.is_unique:
            raise ValueError("input contains duplicate column names")
        missing = [name for name in self.features if name not in frame.columns]
        if missing:
            raise ValueError(f"missing required features: {missing}")
        data = frame.loc[:, self.features].apply(pd.to_numeric, errors="raise")
        if not np.isfinite(data.to_numpy(dtype=float)).all():
            raise ValueError("model features must contain only finite numeric values")
        if self.isolated:
            response = invoke_model_worker(self.root, {
                "operation": "predict", "model_version": self.version,
                "columns": self.features, "rows": data.to_numpy(dtype=float).tolist(),
            })
            if response.get("model_version") != self.version:
                raise ValueError("isolated runtime artifact version changed during inference")
            if response.get("warnings"):
                raise RuntimeError("Deep-learning inference produced warnings: " + "; ".join(response["warnings"]))
            predictions = response.get("predictions")
            if not isinstance(predictions, list) or len(predictions) != len(frame):
                raise ValueError("isolated model protocol returned an unexpected prediction shape")
            probabilities = np.asarray([row["churn_probability"] for row in predictions], dtype=float)
        else:
            probabilities = np.asarray(self.predictor.predict_proba(data), dtype=np.float64).reshape(-1)
        if probabilities.shape != (len(frame),):
            raise ValueError("deep-learning predictor returned an unexpected probability shape")
        if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
            raise ValueError("deep-learning predictor returned a non-finite or out-of-range probability")
        return pd.DataFrame({
            "churn_probability": probabilities,
            "churn_prediction": (probabilities >= self.threshold).astype(int),
        }, index=frame.index)


class BestCandidateUnavailableAdapter(ModelAdapter):
    """Expose exploratory checkpoints as unavailable until promoted to final_dl.json."""

    def __init__(self, root: Path, family: str):
        base = Path(root) / "deep learning" / "models"
        prep = base / "preprocessor.joblib"
        if family == "mlp":
            checkpoint = base / "mlp_best.pt"
            metadata = Path(root) / "deep learning" / "results" / "search_summary.json"
            model_id = "deep_learning_mlp_best"
        else:
            checkpoint = base / "tabnet_best.zip"
            metadata = base / "tabnet_best_config.json"
            model_id = "deep_learning_tabnet_best"
        super().__init__(model_id, fingerprint([checkpoint, metadata, prep]))
        self.artifact_paths = [str(path.resolve()) for path in (checkpoint, metadata, prep)]
        self.horizon_days = 90.0
        missing = [str(path) for path in (checkpoint, metadata, prep) if not path.is_file()]
        if missing:
            self.unavailable(f"Best {family.upper()} candidate is incomplete; missing: {', '.join(missing)}")
            return
        try:
            data = read_json(metadata)
            if family == "mlp":
                candidate = data.get("mlp", {})
                if not candidate.get("best_config") or "threshold" not in candidate:
                    raise ValueError("search summary lacks the best MLP config or threshold")
                self.threshold = float(candidate["threshold"])
            else:
                if not data.get("config") or "threshold" not in data:
                    raise ValueError("TabNet metadata lacks config or threshold")
                self.threshold = float(data["threshold"])
            if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
                raise ValueError("candidate threshold must be finite and within [0, 1]")
            self.unavailable(
                f"Best {family.upper()} candidate is not selected by final_dl.json; "
                "the registry scores only the production model supported by ChurnDLPredictor."
            )
        except Exception as exc:
            self.unavailable(f"Best {family.upper()} candidate metadata is incomplete: {exc}")

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict:
        raise RuntimeError(self.error or "candidate model is unavailable")
