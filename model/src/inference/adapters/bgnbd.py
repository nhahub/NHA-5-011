from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..types import ModelAdapter, fingerprint, read_json


# This is an explicit opt-in for the user-confirmed imported artifact.  A
# different pickle/dill file must not become loadable merely because it has a
# matching filename or happens to be in the imported-artifacts directory.
TRUSTED_BGNBD_ARTIFACT_SHA256 = frozenset({
    "bb783f97fc6ab40eebe52a7ddc364edcaea31d8f22a16209c9800cdf2619e96b",
})


def _load_trusted_bgnbd_model(model_path: Path):
    """Deserialize only the exact user-approved BG/NBD artifact."""
    model_bytes = Path(model_path).read_bytes()
    digest = hashlib.sha256(model_bytes).hexdigest()
    if digest not in TRUSTED_BGNBD_ARTIFACT_SHA256:
        raise RuntimeError(
            "BG/NBD artifact digest is not in the configured trusted allowlist"
        )

    missing = []
    try:
        import dill
    except ImportError:
        missing.append("dill")
        dill = None
    try:
        from lifetimes import ModifiedBetaGeoFitter
    except ImportError:
        missing.append("lifetimes")
        ModifiedBetaGeoFitter = None
    if missing:
        raise RuntimeError(
            "BG/NBD dependencies unavailable: " + ", ".join(missing)
        )

    try:
        model = dill.loads(model_bytes)
    except Exception as exc:
        raise RuntimeError(
            f"BG/NBD trusted artifact failed to deserialize: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(model, ModifiedBetaGeoFitter):
        raise RuntimeError(
            "BG/NBD artifact contains an unexpected model type; expected "
            "lifetimes.ModifiedBetaGeoFitter"
        )
    params = getattr(model, "params_", None)
    required_params = ("r", "alpha", "a", "b")
    if params is None or any(name not in params for name in required_params):
        raise RuntimeError(
            "BG/NBD artifact is missing required fitted parameters: "
            + ", ".join(required_params)
        )
    try:
        parameter_values = np.asarray(
            [float(params[name]) for name in required_params], dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("BG/NBD artifact parameters are not numeric") from exc
    if not np.isfinite(parameter_values).all() or (parameter_values <= 0).any():
        raise RuntimeError("BG/NBD artifact parameters must be positive and finite")
    for method_name in (
        "conditional_probability_alive",
        "conditional_expected_number_of_purchases_up_to_time",
    ):
        if not callable(getattr(model, method_name, None)):
            raise RuntimeError(f"BG/NBD artifact is missing {method_name}()")
    return model


def bgnbd_inputs(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert validated summaries to repeat-frequency BG/NBD inputs (x, t_x, T)."""
    required = ["frequency", "recency", "tenure"]
    if not frame.columns.is_unique:
        raise ValueError("input contains duplicate column names")
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"missing BG/NBD inputs: {missing}")
    try:
        values = frame.loc[:, required].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"BG/NBD inputs must be numeric: {exc}") from exc
    if not np.isfinite(values).all():
        raise ValueError("BG/NBD inputs must contain only finite numeric values")
    frequency, recency, tenure = (frame[column].astype(float) for column in required)
    if (frequency < 0).any() or (recency < 0).any() or (tenure < 0).any():
        raise ValueError("frequency, recency, and tenure must be non-negative")
    if not np.equal(frequency, np.floor(frequency)).all():
        raise ValueError("frequency must contain integer counts")
    if (recency > tenure).any():
        raise ValueError("recency cannot exceed tenure")

    x = (frequency - 1.0).clip(lower=0.0)
    total_tenure = tenure.clip(lower=1e-3)
    last_purchase = tenure - recency
    last_purchase = last_purchase.where(x != 0, 0.0)
    return pd.DataFrame({"x": x, "t_x": last_purchase, "T": total_tenure}, index=frame.index)


def bg_no_purchase_probability(model, prepared: pd.DataFrame, horizon_days: float):
    """Return P(alive) and the probability of no purchases in the future horizon."""
    horizon = float(horizon_days)
    if not np.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon_days must be a positive finite number")
    alive = np.asarray(
        model.conditional_probability_alive(prepared["x"], prepared["t_x"], prepared["T"]),
        dtype=np.float64,
    ).reshape(-1)
    try:
        params = model.params_
        r = float(params["r"])
        alpha = float(params["alpha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("BG/NBD model must expose finite r and alpha parameters") from exc
    if not np.isfinite(alive).all() or ((alive < 0) | (alive > 1)).any():
        raise ValueError("BG/NBD model returned invalid P(alive) values")
    if not np.isfinite([r, alpha]).all() or r <= 0 or alpha <= 0:
        raise ValueError("BG/NBD model returned invalid r or alpha parameters")
    probability_zero_given_alive = (
        (alpha + prepared["T"].to_numpy(dtype=float)) /
        (alpha + prepared["T"].to_numpy(dtype=float) + horizon)
    ) ** (r + prepared["x"].to_numpy(dtype=float))
    churn = 1.0 - alive + alive * probability_zero_given_alive
    if not np.isfinite(churn).all() or ((churn < 0) | (churn > 1)).any():
        raise ValueError("BG/NBD formula returned invalid future no-purchase probabilities")
    return alive, churn


def bg_churn_probability(model, prepared: pd.DataFrame, horizon_days: float):
    """Compatibility alias; the second result is no-purchase probability, not churn."""
    return bg_no_purchase_probability(model, prepared, horizon_days)


class ImprovedBGNBDAdapter(ModelAdapter):
    def __init__(self, root: Path):
        root = Path(root)
        import_dirs = sorted((root / "data" / "imported_artifacts").glob("bgnbd_*"))
        self.artifact_dir = import_dirs[-1] if import_dirs else None
        model_path = (self.artifact_dir / "bgnbd" / "bgnbd_models" / "bgnbd_unified_new.pkl"
                      if self.artifact_dir else root / "data" / "imported_artifacts" / "bgnbd_unified_new.pkl")
        metadata_path = (self.artifact_dir / "bgnbd" / "bgnbd_models" / "bgnbd_new_params.json"
                         if self.artifact_dir else root / "data" / "imported_artifacts" / "bgnbd_new_params.json")
        features_path = (self.artifact_dir / "bgnbd" / "bgnbd_features.py"
                         if self.artifact_dir else root / "data" / "imported_artifacts" / "bgnbd_features.py")
        super().__init__("bgnbd_improved", fingerprint([model_path, metadata_path, features_path]))
        self.artifact_paths = [
            str(path.resolve()) for path in (model_path, metadata_path, features_path)
        ]
        self.uses_request_horizon = True
        self.features = ["frequency", "recency", "tenure"]
        if not model_path.is_file():
            self.unavailable(f"Improved BG/NBD model artifact not found: {model_path}")
            return
        if not metadata_path.is_file():
            self.unavailable(f"Improved BG/NBD model metadata not found: {metadata_path}")
            return
        try:
            metadata = read_json(metadata_path)
            if not metadata:
                raise ValueError("BG/NBD parameter metadata is empty")
            self.model = _load_trusted_bgnbd_model(model_path)
            self.status = "available"
            self.info = (
                "Imported BG/NBD artifact passed the configured SHA-256 allowlist; "
                "adapter outputs are regression-tested against the preserved helper "
                "on 17,119 training rows for 30/60/90 days. This does not certify "
                "reproduction of the complete historical training environment."
            )
        except Exception as exc:
            self.unavailable(f"Improved BG/NBD model unavailable: {exc}")

    def predict_one(self, row: pd.DataFrame, horizon_days: float) -> dict:
        if row.shape[0] != 1:
            raise ValueError("adapter expects exactly one customer row")
        return self.predict_many(row, horizon_days).iloc[0].to_dict()

    def predict_many(self, frame: pd.DataFrame, horizon_days: float) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")
        prepared = bgnbd_inputs(frame)
        alive, no_purchase = bg_no_purchase_probability(self.model, prepared, horizon_days)
        expected = np.asarray(
            self.model.conditional_expected_number_of_purchases_up_to_time(
                float(horizon_days), prepared["x"], prepared["t_x"], prepared["T"]
            ),
            dtype=np.float64,
        ).reshape(-1)
        if expected.shape != (len(frame),) or not np.isfinite(expected).all() or (expected < 0).any():
            raise ValueError("BG/NBD model returned invalid expected purchases")
        return pd.DataFrame({
            "p_alive": alive.astype(float),
            "expected_purchases": expected,
            "bgnbd_no_purchase_probability": no_purchase.astype(float),
        }, index=frame.index)
