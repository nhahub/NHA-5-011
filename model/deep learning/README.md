# Deep Learning experiment — CIRP churn model

Isolated experiment that asks one question:

> Can a Deep Learning model beat the Random Forest that CIRP already runs?

Everything here is self-contained. The project's dataset, model and code are **read only**:
`churn_dataset.csv` in this folder is byte-identical (SHA256 `9E34039A…`) to
`data/processed/churn_dataset.csv`, and the Random Forest is only loaded to score the same rows.

**Result:** the best network (FT-Transformer) scores 71.84 % test accuracy against 69.94 % for
the forest, but only 93.14 % recall against 95.87 %, and a lower PR-AUC (0.8082 vs 0.8224).
Recommendation: keep the Random Forest. Details in `REPORT.md`.

---

## 1. Folder layout

```
deep learning/
├─ churn_dataset.csv          copy of the prepared dataset (semicolon separated)
├─ README.md                  this file
├─ REPORT.md                  methodology + results + recommendation
├─ src/
│  ├─ common.py               paths, split reconstruction, metrics, threshold rules
│  ├─ preprocess.py           QuantileTransformer fitted on train only
│  ├─ models.py               MLP + FT-Transformer + training loop
│  ├─ inspect_data.py         Phase 1 inspection  → results/inspection.*
│  ├─ train_search.py         MLP / FT-Transformer search on validation
│  ├─ train_tabnet.py         TabNet search on validation
│  ├─ validation_summary.py   honest validation table for all families
│  ├─ final_eval.py           one-shot test evaluation + comparison + figures
│  └─ predict.py              inference on new customers
├─ results/                   search CSVs, final metrics, inspection, test-access log
├─ models/                    preprocessor + best checkpoints + final model
└─ figures/                   PR / ROC / confusion / threshold / capture curves
```

## 2. Environment

The current web application runs the selected FTT checkpoint through the isolated
`model/.venv-models` environment (Python 3.13). Its runtime dependencies are in
`model/requirements-dl.txt`; setup commands are in the [root README](../../README.md).
The original temporary experiment environment is no longer a supported launcher path.

```powershell
$py = "..\.venv-models\Scripts\python.exe"  # when working inside model/deep learning/
```

The app uses the final FTT artifact, so TabNet and visualization packages are not
runtime dependencies. The reproduction commands below are historical **research**
commands that train/write experiment outputs; do not run them to start the app or
overwrite its protected artifacts. Exploring other families requires a separate
research environment and their additional dependencies. The current runtime pins
do not certify reproduction of the complete historical training environment.

## 3. Reproduce

Run from this folder, in this order:

```powershell
& $py src\inspect_data.py          # Phase 1: data / leakage inspection
& $py src\train_search.py --family all   # 20 MLP + 6 FT-Transformer configs on validation
& $py src\train_tabnet.py          # 4 TabNet configs on validation
& $py src\validation_summary.py    # honest validation table (no test data)
& $py src\final_eval.py            # single test-set run (see access log)
```

`final_eval.py --dry-run` repeats the whole comparison on the validation split and writes to
`results/dryrun/`; use it to test changes without touching the test set.

## 4. What the models see

Same 22 features, same rows as the Random Forest.

| Item | Choice | Why |
|---|---|---|
| Features | the 22 engineered columns, in the same order as `churn_model.joblib` | fair comparison |
| Dropped | `Customer ID`, `snapshot`, `split`, `churn` | identifiers / target |
| Continuous features | QuantileTransformer → normal, fitted on train only | skew up to 24.6 (`monetary`), stops outliers dominating gradients |
| Binary features | `is_single_order`, `is_uk` passed through as 0/1 | no information to gain from transforming them |
| Imbalance | `pos_weight` in `BCEWithLogitsLoss`, tuned per trial | cheaper and more stable than resampling |
| Splits | train = 3 snapshots (12,178 rows), validation = 2011-06-09 (4,941), test = 2011-09-09 (5,253) | the project's original protocol |

## 5. Selection protocol (no test leakage)

1. Hyperparameters are compared on **validation PR-AUC** only.
2. The decision threshold is chosen on validation with the same guardrail used in the ML work:
   maximise accuracy subject to recall ≥ 85 % and precision ≥ 70 %.
3. The winning family is refit on train + validation, exactly like the saved Random Forest.
4. The test split is scored **once**, in a single `final_eval.py` run, and every access is logged
   in `results/test_access_log.md`.

## 6. Predict churn for new customers

```python
import sys
sys.path.insert(0, "src")
import pandas as pd
from predict import ChurnDLPredictor

df = pd.read_csv("new_customers.csv")          # must contain the 22 feature columns
model = ChurnDLPredictor()                      # reads models/final_dl.json
scored = model.predict(df)

print(scored[["Customer ID", "churn_probability", "churn_prediction"]].head())
```

Or from the command line:

```powershell
& $py src\predict.py --input new_customers.csv --output scored.csv
```

The threshold used is the validation-selected one stored in `models/final_dl.json`; override it
with `--threshold` (or `predict(df, threshold=...)`) if the business trade-off changes.

## 7. Artefacts produced

| File | Content |
|---|---|
| `results/inspection.json` / `.md` | Phase 1 findings and leakage checks |
| `results/search_mlp.csv`, `search_ftt.csv`, `search_tabnet.csv`, `search_all.csv` | every trial with its validation metrics |
| `results/search_summary.json` | best config per family |
| `results/validation_summary.json` / `.md` | honest validation comparison of RF, MLP, FT-Transformer and TabNet |
| `results/final_test_metrics.csv` | full comparison table (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FP, FN, Recall@10 %, Precision@10 %) |
| `results/final_comparison.json` | headline numbers, McNemar test, bootstrap confidence intervals |
| `results/test_predictions.csv` | per-customer RF and DL probabilities on the test snapshot |
| `results/test_access_log.md` | how many times the test set was opened and why |
| `models/preprocessor.joblib` | fitted quantile transformer |
| `models/final_dl.pt` / `final_dl.json` | deployable model + threshold + config |
| `figures/*.png` | PR curve, ROC curve, confusion matrices, threshold behaviour, capture curve |
