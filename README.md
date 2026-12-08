# CIRP — Customer Intelligence & Retention Platform

The supported application is the web UI in `app/`. It scores invoice Excel files
using four existing model families: Random Forest, Deep Learning FTT, K-Means and
BG/NBD. The app never retrains models or substitutes demonstration scores.

Project location: `E:\cloud cirp\CIRP` (inside `E:\cloud cirp`). Keep `app/` and
`model/` beside each other: `app/server.ts` resolves the default model root as
`../model`. The retired Streamlit app and superseded backend copies were removed.

```
CIRP/
├─ app/         Web app (React + Express). This is the interface you run.
├─ model/       Everything the app needs to score customers.
│   ├─ models/          trained artifacts (Random Forest, K-Means, preprocessor)  — read-only
│   ├─ deep learning/   FTT deep-learning model: src/, models/, results/, figures/, REPORT.md
│   ├─ data/            raw/, processed/ (train/val/test + scaled), segmentation/,
│   │                   samples/, imported_artifacts/ (BG/NBD), cirp.db
│   ├─ src/             preprocessing + inference code
│   │   ├─ invoices/        Excel reading + validation
│   │   ├─ features/        customer feature builder (the preprocessing step)
│   │   ├─ inference/       model registry + adapters (RF, DL, K-Means, BG/NBD)
│   │   └─ integration/     workflow + presentation helpers
│   ├─ .venv/            main worker: K-Means, BG/NBD, invoice ingestion
│   ├─ .venv-rf/         Random Forest's matching scikit-learn runtime
│   ├─ .venv-models/     final Deep Learning CPU runtime
│   ├─ db.py, requirements*.txt, spec/, tasks/, tests/
├─ research/    How the models were made: notebooks/, reports/ (EDA + figures),
│               training/ (churn training, segmentation, bgnbd.py)
├─ docs/        Word/PDF documents, model handoff and verification records
├─ tasks/       Current cleanup plan/checklist (older implementation notes remain
│               in app/tasks/ and model/tasks/)
├─ requirements.txt     entry point for the main Python worker only
└─ run_app.cmd          Windows web-app launcher
```

## Run the app

Prerequisites: Node.js 22+ and the three Python environments below. The local
environments already exist in this workspace; do not delete or recreate them to
run the app.

```
.\run_app.cmd
```

Or run `npm.cmd install` followed by `npm.cmd run dev` from `app/`.
The `.cmd` form also works in PowerShell when execution policy blocks `npm.ps1`.

Open http://127.0.0.1:3000. Put `GEMINI_API_KEY` in `app/.env` (only needed for the AI
retention playbook).

## Python dependencies

The app calls `app/workers/model_worker.py`. Dependencies are split deliberately:

| Requirements file | Install into | Purpose |
|---|---|---|
| `requirements.txt` → `model/requirements.txt` | `model/.venv` (Python 3.14) | Excel ingestion, feature builder, K-Means, BG/NBD and model bridge |
| `model/requirements-rf.txt` | `model/.venv-rf` (Python 3.13) | Random Forest; scikit-learn `1.7.2` |
| `model/requirements-dl.txt` | `model/.venv-models` (Python 3.13) | Final FTT model; CPU PyTorch and its own preprocessor dependencies |
| `research/requirements.txt` | separate optional research environment | Notebook/report visualization; not required to run the app |

`model/requirements.txt` also includes `pytest` and `xlwt`. They do not affect
inference (pytest is not imported by the app; `xlwt` only writes `.xls` test
fixtures), so they live with the main worker instead of a fourth file.

The pins describe the currently verified inference environments, not a claim to
recreate every historical training dependency. Do **not** install RF/DL requirements
into `.venv`, or merge all requirement files into one environment. Streamlit,
SHAP, MLflow and Plotly are not used by the current runtime. TabNet is not required
by the final selected FTT artifact; historical experiment code is retained for provenance.

### First-time setup on a new machine

Run the following from the project root, only when those environments are missing:

```powershell
py -3.14 -m venv model\.venv
model\.venv\Scripts\python.exe -m pip install -r requirements.txt

py -3.13 -m venv model\.venv-rf
model\.venv-rf\Scripts\python.exe -m pip install -r model\requirements-rf.txt

py -3.13 -m venv model\.venv-models
model\.venv-models\Scripts\python.exe -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
model\.venv-models\Scripts\python.exe -m pip install -r model\requirements-dl.txt

Set-Location app
npm.cmd install
```

The CPU index is used for the torch installation alone; the rest of the DL
requirements use the normal package index. Fresh-machine installation was not
performed as part of cleanup; the files were checked against the working local
environments using an offline dry run and `pip check`.

Until they exist, the app still starts; models whose runtime is missing are shown as
**unavailable** instead of failing. To use a different interpreter or location, set
`CIRP_PYTHON`, `CIRP_MODEL_ROOT`, or `CIRP_DB_PATH` (see `app/README.md`).

`training-aligned-v2` is regression-tested against all 22 features in the four
preserved training snapshots (17,119 rows, absolute tolerance `1e-9`). That is a
reference-pipeline check, not a guarantee for arbitrary uploads or a certification
of every historical training dependency. Model Insights shows this scope and
runtime/provenance notes separately from actual model warnings.

## Where does X live?

| I want… | Look in |
|---|---|
| the raw / cleaned / train-test data | `model/data/raw`, `model/data/processed` |
| the preprocessing code | `model/src/features`, `model/src/invoices`; exploration in `research/notebooks/data_prep.ipynb` |
| trained models | `model/models`, `model/deep learning/models`, `model/data/imported_artifacts/*/bgnbd/bgnbd_models` |
| how a model was trained | `research/training`, `research/notebooks`, `model/deep learning/src` |
| evaluation results | `model/deep learning/results`, `research/reports` |
| the UI code | `app/src` |
| the app's saved analyses | `app/data/cirp-app.db` (created/updated at runtime) |
| project documents | `docs/project_documents` |

## Verification

From the project root:

```powershell
model\.venv\Scripts\python.exe -m pytest model/tests app/tests/test_model_worker.py -q
```

This collects only the current backend/web-app tests, including the full training
feature-parity check. The retired Streamlit tests have been removed, not hidden
with skip markers or test exclusions. Frontend tests, type checking and build
commands are in [app/README.md](app/README.md).

## Saved analyses and preservation

- The active app database is `app/data/cirp-app.db`. It stores the most recent five
  analyses and uploaded workbooks. Cleanup does not clear or rewrite it.
- Historical results retain their original diagnostics. For an old
  `reconstructed-v1` result, select **Data Management → Recalculate saved workbook
  with selected date**; a current runtime does not retroactively change saved scores.
- The 80 files listed in `model/spec/preserved-files.json` remain protected,
  including model artifacts, reference datasets, imported BG/NBD files and
  `model/data/cirp.db`. The raw `.zip`/`.xlsx` copies and DL experiment outputs
  were retained because they are reference/provenance files, not app backups.
- Word/PDF deliverables and research notebooks/reports are retained. Older
  unchecked implementation notes in `app/tasks/` and `model/tasks/` are not deleted
  or overwritten as though their work had been completed.
- `node_modules`, `app/dist` and the three Python environments are generated or
  installed dependencies, but are kept locally so the working application is not
  broken. Python/test caches can be regenerated safely.
