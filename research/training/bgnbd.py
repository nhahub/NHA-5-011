"""BG/NBD - a probabilistic customer-base model (Fader, Hardie & Lee, 2005).

Unlike the churn classifier (a discriminative model), BG/NBD describes *how*
customers buy: it assumes each customer has a hidden purchase rate and a hidden
probability of dropping out after any purchase.  From just frequency / recency /
tenure it estimates two useful numbers:

  * P(active)          - probability the customer is still "alive"
  * expected purchases - expected repeat purchases in a future time window

The model was fitted by maximum likelihood on the latest snapshot of the 5,253
customers in ``data/processed/churn_dataset.csv``.  The formulas are the
published ones (section 7 and equations 9/10 of the paper); the fit was checked
against the reference ``lifetimes`` implementation.

Run ``python bgnbd.py`` for a short report, or import the functions below.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, gammaln, hyp2f1

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "processed" / "churn_dataset.csv"

# Maximum-likelihood estimates fitted 2026-11-19 on 5,253 customer snapshots.
FITTED_PARAMS = {"r": 0.729781, "alpha": 53.213680, "a": 0.058382, "b": 3.391048}

# Mapping used throughout: the dataset "frequency" counts ALL orders, while the
# BG/NBD literature's x counts REPEAT orders (first purchase is time 0).
#   x    = frequency - 1
#   t_x  = tenure - recency   (time of last purchase, measured from the first)
#   T    = tenure             (total observation period)


def _history(frequency, recency, tenure):
    """Convert app/dataset columns to the (x, t_x, T) notation of the model."""
    freq = np.maximum(np.asarray(frequency, dtype=float), 1.0)
    T = np.maximum(np.asarray(tenure, dtype=float), 0.001)
    t_x = np.clip(T - np.asarray(recency, dtype=float), 0.0, T)
    return freq - 1.0, t_x, T


def prepare_data(df=None):
    """Return (x, t_x, T) for the latest snapshot of every customer."""
    if df is None:
        df = pd.read_csv(DATA_PATH, sep=";")
    latest = df.sort_values("snapshot").groupby("Customer ID", as_index=False).last()
    return _history(latest["frequency"], latest["recency"], latest["tenure"])


def _negative_log_likelihood(log_params, x, t_x, T):
    """Sample-average negative log-likelihood (Fader et al., section 7)."""
    r, alpha, a, b = np.exp(log_params)
    A1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    A3 = -(r + x) * np.log(alpha + T)
    A4 = np.log(a) - np.log(b + np.maximum(x, 1.0) - 1.0) - (r + x) * np.log(t_x + alpha)
    m = np.maximum(A3, A4)
    ll = A1 + A2 + np.log(np.exp(A3 - m) + np.exp(A4 - m) * (x > 0)) + m
    return -float(np.mean(ll))


def fit(df=None, verbose=False):
    """Re-estimate r, alpha, a and b by maximum likelihood; return a dict."""
    x, t_x, T = prepare_data(df)
    result = minimize(
        _negative_log_likelihood,
        np.log([0.7, 50.0, 0.1, 3.0]),
        args=(x, t_x, T),
        method="L-BFGS-B",
        options={"maxiter": 5000, "ftol": 1e-12},
    )
    params = dict(zip(["r", "alpha", "a", "b"], np.exp(result.x)))
    if verbose:
        print("converged:", result.success, "| negative log-likelihood:", round(result.fun, 4))
    return params


def probability_alive(frequency, recency, tenure, params=FITTED_PARAMS):
    """P(customer is still active) given their purchase history."""
    r, alpha, a, b = (params[k] for k in ("r", "alpha", "a", "b"))
    x, t_x, T = _history(frequency, recency, tenure)
    log_div = (r + x) * np.log((alpha + T) / (alpha + t_x)) + np.log(a / (b + np.maximum(x, 1.0) - 1.0))
    value = expit(-log_div)
    return float(np.where(x == 0, 1.0, value)) if np.ndim(value) == 0 else np.where(x == 0, 1.0, value)


def expected_purchases(horizon, frequency, recency, tenure, params=FITTED_PARAMS):
    """Expected number of REPEAT purchases in the next ``horizon`` days."""
    r, alpha, a, b = (params[k] for k in ("r", "alpha", "a", "b"))
    x, t_x, T = _history(frequency, recency, tenure)
    t = np.asarray(horizon, dtype=float)

    pa, pb, pc = r + x, b + x, a + b + x - 1.0
    z = t / (alpha + T + t)
    ln_h = np.log(hyp2f1(pa, pb, pc, z))
    ln_alt = np.log(hyp2f1(pc - pa, pc - pb, pc, z)) + (pc - pa - pb) * np.log(1.0 - z)
    ln_h = np.where(np.isfinite(ln_h), ln_h, ln_alt)

    numerator = (pc / (a - 1.0)) * (1.0 - np.exp(ln_h + (r + x) * np.log((alpha + T) / (alpha + t + T))))
    denominator = 1.0 + (x > 0) * (a / (b + x - 1.0)) * ((alpha + T) / (alpha + t_x)) ** (r + x)
    value = numerator / denominator
    return float(value) if np.ndim(value) == 0 else value


def customer_view(frequency, recency, tenure, horizon=90, params=FITTED_PARAMS):
    """Convenience summary used by the Streamlit app."""
    p_alive = probability_alive(frequency, recency, tenure, params)
    expected = expected_purchases(horizon, frequency, recency, tenure, params)
    if p_alive >= 0.70:
        label = "Likely active"
    elif p_alive >= 0.30:
        label = "At-risk / cooling down"
    else:
        label = "Likely inactive"
    return {
        "p_alive": p_alive,
        "expected_purchases": expected,
        "horizon_days": horizon,
        "state_label": label,
    }


def portfolio_summary(df=None, horizon=90, params=FITTED_PARAMS):
    """Score every customer on their latest snapshot (one row per customer)."""
    if df is None:
        df = pd.read_csv(DATA_PATH, sep=";")
    latest = df.sort_values("snapshot").groupby("Customer ID", as_index=False).last()
    p = probability_alive(latest["frequency"], latest["recency"], latest["tenure"], params)
    e = expected_purchases(horizon, latest["frequency"], latest["recency"], latest["tenure"], params)
    return pd.DataFrame({
        "customer_id": latest["Customer ID"].to_numpy(),
        "frequency": latest["frequency"].to_numpy(),
        "recency": latest["recency"].to_numpy(),
        "tenure": latest["tenure"].to_numpy(),
        "p_alive": np.asarray(p),
        f"expected_purchases_{horizon}d": np.asarray(e),
    }).sort_values("p_alive")


if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH, sep=";")
    scores = portfolio_summary(df)
    print("BG/NBD fitted parameters:", {k: round(v, 6) for k, v in FITTED_PARAMS.items()})
    print("Customers scored:", len(scores))
    print("Mean P(active):", round(scores["p_alive"].mean(), 4))
    print("Mean expected repeat purchases (90d):", round(scores["expected_purchases_90d"].mean(), 4))
    print("\nMost likely inactive (first 10):")
    print(scores.head(10).round(4).to_string(index=False))
    print("\nMost likely active (first 10):")
    print(scores.tail(10).round(4).iloc[::-1].to_string(index=False))
