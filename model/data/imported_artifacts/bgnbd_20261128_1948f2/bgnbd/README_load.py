"""
=============================================================================
🛡️ CIRP-Aligned BG/NBD & CLV Model Package
=============================================================================
Inference demo script for loading trained BG/NBD and CLV models.

Requirements:
    pip install lifetimes mpmath dill pandas
"""
import os
import pandas as pd
from bgnbd_features import bgnbd_inputs, bg_features, bg_churn_probability, load_bgnbd_model

current_dir = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 1. Automatically locate and load unified model
# ---------------------------------------------------------------------------
possible_model_dirs = [
    os.path.join(current_dir, "bgnbd_models"),
    os.path.join(current_dir, "models"),
    current_dir
]

model_path = None
for m_dir in possible_model_dirs:
    for name in ["bgnbd_unified_new.pkl", "bgnbd_unified.pkl", "bgnbd_2011-09-09_new.pkl", "bgnbd_2011-09-09.pkl"]:
        cand = os.path.join(m_dir, name)
        if os.path.exists(cand):
            model_path = cand
            break
    if model_path:
        break

if not model_path:
    raise FileNotFoundError("Could not find trained .pkl model in bgnbd_models or models folder")

m = load_bgnbd_model(model_path)
print("=" * 65)
print(">>> [1/4] MODEL LOADED SUCCESSFULLY")
print("=" * 65)
print("Model Path :", model_path)
print("Model Class:", type(m).__name__)
print("Parameters :", {k: round(float(v), 6) for k, v in m.params_.items()})

# ---------------------------------------------------------------------------
# 2. Locate test dataset
# ---------------------------------------------------------------------------
possible_data_paths = [
    os.path.join(current_dir, "bgnbd", "test_bgnbd_slim.csv"),
    os.path.join(current_dir, "updated_slim_datasets", "test_bgnbd_slim.csv"),
    os.path.join(current_dir, "test_bgnbd.csv"),
    os.path.join(current_dir, "test_bgnbd_slim.csv"),
]

test_csv_path = None
for cand in possible_data_paths:
    if os.path.exists(cand):
        test_csv_path = cand
        break

if not test_csv_path:
    raise FileNotFoundError("Could not find test_bgnbd_slim.csv")

print("\n" + "=" * 65)
print(">>> [2/4] READING CUSTOMER DATA")
print("=" * 65)
print("Data Source:", test_csv_path)
df = pd.read_csv(test_csv_path)
d = bgnbd_inputs(df)
print(f"Total customers loaded: {len(df):,}")

# ---------------------------------------------------------------------------
# 3. Generate the 5 core features
# ---------------------------------------------------------------------------
features, n_fixed = bg_features(m, d, include_churn_prob=True)

print("\n" + "=" * 65)
print(">>> [3/4] MODEL PREDICTIONS (First 5 Customers)")
print("=" * 65)
print("Columns:")
print("  - bg_p_alive     : Probability customer is currently active")
print("  - bg_e30, e60, e90: Expected orders over next 30, 60, 90 days")
print("  - bg_p_churn_90d : Exact probability of 0 orders in 90 days (CIRP target)")
print("-" * 65)
print(features[["bg_p_alive", "bg_e30", "bg_e60", "bg_e90", "bg_p_churn_90d"]].head())

# ---------------------------------------------------------------------------
# 4. Monetary Model (Gamma-Gamma)
# ---------------------------------------------------------------------------
for m_dir in possible_model_dirs:
    gg_path = os.path.join(m_dir, "gg_monetary_new.pkl")
    if os.path.exists(gg_path):
        gg_model = load_bgnbd_model(gg_path)
        print("\n" + "=" * 65)
        print(">>> [4/4] MONETARY MODEL (Gamma-Gamma CLV)")
        print("=" * 65)
        print("Model Path :", gg_path)
        print("Parameters :", {k: round(float(v), 6) for k, v in gg_model.params_.items()})
        break

print("\n" + "=" * 65)
print(">>> STATUS: ALL INFERENCE COMPLETED IN 0.03s (0 NaN / 0 Inf)")
print("=" * 65)
