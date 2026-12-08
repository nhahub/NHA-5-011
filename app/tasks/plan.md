# CIRP model replacement plan

## Goal
Replace the demo scoring models in this React/Express application with the four existing CIRP artifacts, without training or modifying `E:\CIRP_Web` data or models.

## Decisions
- Input is invoice-level Excel (`.xlsx` / `.xls`), validated and scored in memory.
- Reuse the existing Python ingestion, feature builder, registry, and model runtime from `E:\CIRP_Web`; the new app must not write to its database.
- Random Forest and final Deep Learning FTT are churn classifiers; K-Means is segmentation; BG/NBD is a separate repeat-purchase model. Only the two churn models can be selected as the primary churn model.
- Never synthesize missing model features or use the old coefficient-based scoring as a fallback. Other missing required features show an explicit unavailable reason instead.
- When `Country` is absent, the local scoring frame uses `is_uk=0` silently; the feature preview shows `country: none`. No country warnings or scenario estimates are produced.
- BG/NBD returns P(alive) plus expected purchases for 30, 60 and 90 days; these are displayed in Customer Details and never used as churn scores.

## Tasks
1. Add a bounded local inference endpoint and Python worker; validate Excel input, return real per-model statuses/results, and prove no source database writes.
2. Replace the fake model catalog/scoring state with role-aware model types and the invoice-upload API; remove the old customer-summary scoring path.
3. Adapt dashboard, explorer, segmentation, model insights, settings, and customer details to real outputs and unavailable states; avoid fabricated evaluation metrics or local feature explanations.
4. Verify focused tests, TypeScript checks, production build to a temporary output directory, and a live sample-workbook inference flow.

## Risks
- The app depends on the existing `E:\CIRP_Web` Python environment and artifacts; report a clear unavailable status when that runtime is missing.
- The current customer-summary demo data cannot supply the artifact feature contracts; demo mode must not display its generated scores as real model predictions.
- Some files lack `Country`; those rows are scored with the model's default zero flag and displayed as `country: none` without warnings.
- Pickled artifacts are loaded only from the configured, existing model root; user uploads are never deserialized as Python objects.
