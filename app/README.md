# CIRP — Customer Intelligence & Retention Platform

A local React + Express app that scores invoice Excel workbooks with the existing CIRP
Python artifacts (Random Forest, Deep Learning FTT, K-Means, BG/NBD). Nothing is trained
by the app and the model artifacts are read-only.

## Project layout

The web app and the model bundle live in two separate folders side by side
(see the top-level `README.md` for the full map):

```
CIRP/
├─ app/        # this folder: src/ (React UI), workers/ (Python bridge), server.ts, analysisStore.ts
├─ model/      # models/, data/, src/, deep learning/, .venv, .venv-rf, .venv-models, requirements*.txt
├─ research/   # notebooks, reports, training code
├─ docs/       # project documents, model handoff and verification records
└─ tasks/      # current cleanup plan/checklist
```

The server finds the sibling `model/` folder automatically. Override it only when needed:

- `CIRP_MODEL_ROOT` — alternative model root.
- `CIRP_PYTHON` — alternative Python interpreter (defaults to `model/.venv`).
- `CIRP_DB_PATH` — alternative app database path.

## Run locally

**Prerequisites:** Node.js 22+ (uses the built-in `node:sqlite`) and the bundled Python
environments in the sibling `model/` folder. For first-time Python setup and the
per-environment requirements, see the [root README](../README.md). Streamlit is
not needed. `app/package-lock.json` is the supported npm lockfile; the empty root
lockfile and unused Bun lockfile were removed.

1. Install dependencies: `npm.cmd install`
2. Put `GEMINI_API_KEY` in `.env` (see `.env.example`). It is only needed for the AI
   retention playbook.
3. Start the app: `npm.cmd run dev` (or use `..\run_app.cmd`)
4. Open `http://127.0.0.1:3000`.

## Verification

The backend test tools (`pytest`, `xlwt`) are included in `model/requirements.txt`,
so no separate test requirements file or extra install step is needed.

```powershell
node --import tsx --test tests/analytics.test.ts tests/analysis-store.test.ts tests/invoice-template.test.ts tests/model-api.test.ts tests/model-client.test.ts tests/model-results.test.ts tests/pages.test.tsx tests/retention-prompt.test.ts
node .\node_modules\typescript\bin\tsc --noEmit
..\model\.venv\Scripts\python.exe -B -m pytest tests/test_model_worker.py -q
```

From the project root, the current backend suites (including full reference parity) are:

```powershell
model\.venv\Scripts\python.exe -m pytest model/tests app/tests/test_model_worker.py -q
```

The retired Streamlit application and its two remaining `model/tests/test_ui*.py`
files were deleted during cleanup. The standard command above no longer needs
Streamlit or exclusions for those tests.

From this `app/` folder, build and type-check with:

```powershell
npm.cmd run lint
npm.cmd run build
```

For serving an existing production build, set `$env:NODE_ENV = "production"`
and run `npm.cmd start`. Unset that variable before returning to development.

## Analysis persistence

The app saves invoice workbooks and inference results in a local SQLite database using
Node's built-in `node:sqlite`. By default it is created at `data/cirp-app.db` (gitignored).
Only the most recent five analyses are kept, and the newest one is restored automatically
when the app reopens.

- **Database History** in the sidebar lists every saved analysis newest first with its
  workbook name, analysis date, save time, invoice rows and customer count. Select
  **Restore** to load a saved result into the dashboard without re-running the models or
  saving a duplicate record.
- **Prediction History** shows one customer's churn probability and risk band across the
  saved analyses for Random Forest or Deep Learning FTT, including the change from the
  previous analysis and BG/NBD P(alive) for context. It reads saved results only and never
  re-runs the models.
- In Data Management, choose an analysis date and select **Recalculate saved workbook with
  selected date** to re-run the saved workbook without uploading it again.
- Use **Clear Data / Start Over** in Data Management or Settings to delete saved workbooks
  and results.
- Each upload is analysed as one complete dataset. Uploading a different workbook replaces
  the current analysis; customer rows are not merged across files.
- Re-uploading the exact same workbook with the same analysis date reuses the saved result
  only when its inference revision matches `inference-runtime.json`, and does not
  create a duplicate history record. A different date or an older inference revision
  is recalculated and saved. Restoring a historical analysis still shows its original
  diagnostics; use **Recalculate** to run the current pipeline. Historical results
  are not rewritten automatically.
- Model artifacts are never written to or stored in the app database.

## Model diagnostics

- `training-aligned-v2`: the 22 features match 17,119 preserved training rows across
  four snapshots within `1e-9`. Generic SKU uploads still work; reference parity does
  not certify arbitrary uploaded data or the complete historical environment.
- Random Forest uses `.venv-rf` with scikit-learn `1.7.2` rather than loading its
  artifact in the app's incompatible version. See `model/requirements-rf.txt`.
- Deep Learning's isolated `.venv-models` CPU runtime is an informational note.
  Actual worker warnings and inference failures are not silently discarded.
- BG/NBD's SHA-256 allowlist remains enforced. Its adapter is checked against the
  preserved helper for all 17,119 training rows at 30/60/90 days (`atol=1e-12`).
  This does not establish reproduction of the complete original training environment.
