# CIRP implementation plan

Source: spec/SPEC-cirp.md; user approved implementation.

1. Preserve a separate copy of data, four model families and inference runtime.
   Reuse artifact-loading contracts, not the previous UI. Record SHA-256 hashes.
2. Test and implement an Excel-only workflow with explicit saves, isolated
   temporary DB tests, unavailable diagnostics and exact exports/history.
3. Build the seven-route shell and concise reusable visual components.
4. Add the Overview/Explorer/Segmentation vertical slice over stored evidence.
5. Add data import, feature preparation, model comparison and history UI.
6. Add performance/settings and integrate the Canva logo.
7. Run tests, workspace checks, pip check and browser visual/runtime checks.

Dependencies: 1 -> 2 -> 3 -> (4, 5, 6) -> 7.
No subagents, commits, dependency modifications, migrations or training.

## Risks
- Copied virtual environments: verify sys.prefix and pip check after relocation.
- Artifact compatibility: retain original adapters; fail visibly without fallback.
- Existing DB: read-only inspection, existing schema only; tests use tmp_path.
- Demo vs real: supplied sample is marked Demo; stored warehouse is historical.
- Explanation data: show only actual global importance, never pretend local SHAP.
