# CIRP model replacement tasks

- [ ] Add secure local inference API and Python worker for invoice-level Excel.
  - Verify with isolated worker tests and the existing sample invoice workbook.
- [ ] Replace demo model definitions and coefficient scoring with the four actual model roles.
  - Verify primary model choices contain only Random Forest and Deep Learning FTT.
- [ ] Connect invoice upload and update pages to real result/status records.
  - Verify missing features stay unavailable and no demo predictions are presented as real.
- [ ] Run TypeScript checks, build outside the existing `dist` directory, and live-check the upload flow.
  - Verify model source database/artifact hashes are unchanged.
