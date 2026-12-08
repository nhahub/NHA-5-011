# Cleanup checklist

- [x] Inventory exact removals and preserve file hashes.
- [x] Remove retired UI/copies and redundant lockfiles; keep current runtime and research.
- [x] Update isolated requirements and current READMEs.
- [x] Verify requirements, all current tests/build, runtime status and preserved hashes.
  - Python: 50 passed; frontend/API: 74 passed; type check/build passed.
  - Three offline requirement dry runs and three pip checks passed.
  - HTTP 200; four healthy models; 92 preserved hashes and user database unchanged.
- [x] Remove generated Python/test caches and summarize deleted scope.
  - 61 retired files and 44 generated cache files removed (3,895,233 bytes total).
  - See the cleanup record; installed environments/dependencies retained.
