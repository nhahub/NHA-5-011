"""
=============================================================================
🛡️ BGNBD & CIRP Feature Engineering Module (Production Version)
=============================================================================
Computes leak-free probabilistic customer lifetime & churn features:
  1. bg_p_alive      : Probability customer is currently alive (active)
  2. bg_e30          : Expected orders in the next 30 days
  3. bg_e60          : Expected orders in the next 60 days
  4. bg_e90          : Expected orders in the next 90 days
  5. bg_p_churn_90d  : Direct probability of 0 orders in next 90 days (Target alignment)
  6. exp_avg_order_value (Optional, if monetary available): Expected spend per order
  7. exp_clv_90d         (Optional, if monetary available): Expected 90-day Customer Lifetime Value
  8. revenue_at_risk_90d (Optional, if monetary available): Expected monetary churn exposure
=============================================================================
"""
import os
import dill
import numpy as np
import pandas as pd
import mpmath as mp
from lifetimes import ModifiedBetaGeoFitter, GammaGammaFitter

mp.mp.dps = 40


def bgnbd_inputs(df):
    """
    Transform customer summary data into BG/NBD standard inputs:
      x   : Number of repeat purchases = max(0, frequency - 1)
      T   : Customer tenure at snapshot date (days)
      t_x : Time from first to last purchase = tenure - recency
    """
    o = pd.DataFrame(index=df.index)
    o["x"] = (df["frequency"] - 1).clip(lower=0).astype(float)
    o["T"] = df["tenure"].clip(lower=1e-3).astype(float)
    o["t_x"] = np.minimum((df["tenure"] - df["recency"]).clip(lower=0), o["T"]).astype(float)
    o.loc[o.x == 0, "t_x"] = 0.0
    return o


def load_bgnbd_model(model_path):
    """Load a saved model using dill."""
    with open(model_path, "rb") as f:
        model = dill.load(f)
    return model


def _exp_mp(t, x, tx, T, p):
    """High-precision fallback for hypergeometric function if ever needed."""
    r, al, a, b = (mp.mpf(p[k]) for k in ("r", "alpha", "a", "b"))
    x, tx, T, t = map(mp.mpf, (x, tx, T, t))
    z = t / (al + T + t)
    num = (a + b + x - 1) / (a - 1) * (1 - ((al + T) / (al + T + t)) ** (r + x) * mp.hyp2f1(r + x, b + x, a + b + x - 1, z))
    den = 1 + ((a / (b + x - 1)) * ((al + T) / (al + tx)) ** (r + x) if x > 0 else 0)
    return float(num / den)


def bg_churn_probability(m, d, t=90):
    """
    Direct CIRP-aligned conditional churn probability over the next t days:
      P(churn_t) = P(0 orders in next t days)
                 = (1 - P(alive)) + P(alive) * ((alpha + T) / (alpha + T + t))^(r + x)
    """
    p_alive = np.asarray(m.conditional_probability_alive(d.x, d.t_x, d["T"]), dtype=float)
    r = float(m.params_["r"])
    alpha = float(m.params_["alpha"])
    prob_zero_given_alive = ((alpha + d["T"]) / (alpha + d["T"] + t)) ** (r + d.x)
    p_churn = (1.0 - p_alive) + (p_alive * prob_zero_given_alive)
    return np.clip(p_churn, 0.0, 1.0)


def bg_features(m, d, df_raw=None, gg_model=None, include_churn_prob=True):
    """
    Generate all BG and CLV features:
    - m: Trained ModifiedBetaGeoFitter model
    - d: Prepared inputs from bgnbd_inputs(df)
    - df_raw: (Optional) original dataframe containing monetary columns
    - gg_model: (Optional) trained GammaGammaFitter model
    - include_churn_prob: include bg_p_churn_90d (Default: True)
    """
    # 1. P(Alive)
    p_alive = np.asarray(m.conditional_probability_alive(d.x, d.t_x, d["T"]), dtype=float)
    out = {"bg_p_alive": np.clip(p_alive, 0.0, 1.0)}

    # 2. Expected purchases for 30, 60, 90 days
    n_fixed = 0
    for h in (30, 60, 90):
        e = np.asarray(m.conditional_expected_number_of_purchases_up_to_time(h, d.x, d.t_x, d["T"]), dtype=float)
        bad = ~np.isfinite(e)
        if bad.any():
            xs, txs, Ts = d.x.values[bad], d.t_x.values[bad], d["T"].values[bad]
            e[bad] = [max(_exp_mp(h, a, b, c, m.params_), 0.0) for a, b, c in zip(xs, txs, Ts)]
            n_fixed += int(bad.sum())
        out[f"bg_e{h}"] = np.clip(e, 0.0, None)

    # 3. Direct 90-Day Churn Probability
    if include_churn_prob:
        out["bg_p_churn_90d"] = bg_churn_probability(m, d, t=90)

    # 4. Optional Monetary CLV & Revenue at Risk
    if df_raw is not None and gg_model is not None and "avg_order_value" in df_raw.columns:
        aov = df_raw["avg_order_value"].fillna(0.0).clip(lower=0.0).values
        # Expected average order value
        exp_aov = np.asarray(gg_model.conditional_expected_average_profit(d.x, np.maximum(aov, 1.0)), dtype=float)
        # If customer had 0 repeat orders, use population / raw order value
        exp_aov = np.where(d.x == 0, aov, exp_aov)
        out["exp_avg_order_value"] = np.clip(exp_aov, 0.0, None)
        out["exp_clv_90d"] = np.clip(out["bg_e90"] * out["exp_avg_order_value"], 0.0, None)
        if include_churn_prob:
            out["revenue_at_risk_90d"] = np.clip(out["bg_p_churn_90d"] * out["exp_clv_90d"], 0.0, None)

    return pd.DataFrame(out, index=d.index), n_fixed
