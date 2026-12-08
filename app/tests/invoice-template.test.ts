import assert from "node:assert/strict";
import { test } from "node:test";
import * as XLSX from "xlsx";
import { createInvoiceTemplate } from "../src/utils/invoiceTemplate";

test("downloaded template contains invoice rows, not customer-summary or demo predictions", () => {
  const workbook = createInvoiceTemplate();
  const rows = XLSX.utils.sheet_to_json<Record<string, unknown>>(workbook.Sheets[workbook.SheetNames[0]]);
  assert.ok(rows.length >= 2);
  for (const row of rows) {
    for (const field of ["Invoice", "Customer ID", "InvoiceDate", "Quantity", "Price", "StockCode", "Country"]) assert.ok(field in row);
    assert.ok(!("churn_probability" in row));
    assert.ok(!("recency_days" in row));
  }
});
