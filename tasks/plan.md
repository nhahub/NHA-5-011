# Implementation plan: retire unused application copies

Scope: `E:\cloud cirp` (contains the active `CIRP/` project only).

## Decisions
- Delete the explicitly retired `legacy/` tree and the two Streamlit-only tests.
- Delete superseded history/specification/backup-contract documents only after inspecting their obsolete paths. Preserve project Word/PDF documents, research, active application plans, current code, all 80 protected files, databases, dependencies and Python runtimes.
- Remove the empty root npm lockfile; `app/package-lock.json` remains authoritative. Remove the unused alternate Bun lockfile because the supported launcher uses npm.
- Separate Python runtime, RF, DL, test and optional research requirements using installed versions for the inference environments; do not upgrade or uninstall the working environments.
- Clean generated Python/test caches outside dependency/runtime directories after verification.

## Task index
1. Inventory and freeze protected-file/document/database hashes.
2. Remove the identified retired files and document the exact deletion list outside the project.
3. Update requirements and READMEs for the current layout and actual runtime dependencies.
4. Verify requirements, current tests/build, API readiness and preserved hashes.

## Acceptance
- No retired application, Streamlit tests or obsolete backup/store instructions remain in the supported application tree.
- Current four-model inference still works without retraining or artifact changes.
- `pip` validates each inference environment's own requirements; base requirements contain no Streamlit or unused training/dashboard packages.
- Current Python suite collects without Streamlit, frontend tests/typecheck/build pass, preserved hashes match.

## Risks
- Similar filenames do not prove redundancy: preserve all research and protected model/data files.
- The app database may be open: read hashes with shared access and never delete SQLite sidecars.
- Existing unchecked plans in `app/tasks/` and `model/tasks/` are not overwritten.
