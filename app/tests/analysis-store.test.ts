import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { ANALYSIS_RETENTION_LIMIT, createAnalysisStore } from "../analysisStore.ts";

const sampleResponse = {
  ok: true,
  source_file: "invoices.xlsx",
  analysis_date: "2026-11-20",
  customers: [],
};

test("analysis store saves and restores the latest workbook response", () => {
  const store = createAnalysisStore(":memory:");
  try {
    assert.equal(store.latest(), null);

    const saved = store.save({
      sourceFile: "invoices.xlsx",
      analysisMode: "custom",
      requestedDate: "2026-11-20",
      workbook: Buffer.from([0x50, 0x4b, 0x03, 0x04]),
      response: sampleResponse,
    });

    assert.equal(saved.sourceFile, "invoices.xlsx");
    assert.equal(saved.analysisMode, "custom");
    assert.equal(saved.requestedDate, "2026-11-20");
    assert.ok(saved.id > 0);
    assert.match(saved.createdAt, /^\d{4}-\d{2}-\d{2}T/);

    const latest = store.latest();
    assert.equal(latest?.id, saved.id);
    assert.equal(latest?.sourceFile, "invoices.xlsx");
    assert.equal(latest?.analysisMode, "custom");
    assert.equal(latest?.requestedDate, "2026-11-20");
    assert.deepEqual(latest?.response, sampleResponse);

    const workbook = store.latestWorkbook();
    assert.equal(workbook?.id, saved.id);
    assert.equal(workbook?.sourceFile, "invoices.xlsx");
    assert.equal(workbook?.analysisMode, "custom");
    assert.equal(workbook?.requestedDate, "2026-11-20");
    assert.deepEqual(Array.from(workbook?.workbook ?? []), [0x50, 0x4b, 0x03, 0x04]);
  } finally {
    store.close();
  }
});

test("analysis store keeps the newest records and clears all saved data", () => {
  const store = createAnalysisStore(":memory:");
  try {
    for (let index = 0; index < ANALYSIS_RETENTION_LIMIT + 3; index += 1) {
      store.save({
        sourceFile: `invoices-${index}.xlsx`,
        analysisMode: "latest",
        requestedDate: null,
        workbook: Buffer.from([index]),
        response: { ...sampleResponse, source_file: `invoices-${index}.xlsx` },
      });
    }

    assert.equal(store.latest()?.sourceFile, `invoices-${ANALYSIS_RETENTION_LIMIT + 2}.xlsx`);
    const list = store.list();
    assert.equal(list.length, ANALYSIS_RETENTION_LIMIT);
    assert.equal(list[0].sourceFile, `invoices-${ANALYSIS_RETENTION_LIMIT + 2}.xlsx`);
    assert.equal(store.clear(), ANALYSIS_RETENTION_LIMIT);
    assert.equal(store.latest(), null);
    assert.equal(store.clear(), 0);
  } finally {
    store.close();
  }
});

test("analysis store detects the same workbook only for the same analysis date", () => {
  const store = createAnalysisStore(":memory:");
  try {
    const workbook = Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x20]);
    const saved = store.save({
      sourceFile: "invoices.xlsx",
      analysisMode: "custom",
      requestedDate: "2026-11-20",
      workbook,
      response: sampleResponse,
    });

    assert.equal(store.findDuplicate({ workbook, analysisMode: "custom", requestedDate: "2026-11-20" })?.id, saved.id);
    assert.equal(store.findDuplicate({ workbook, analysisMode: "custom", requestedDate: "2026-11-01" }), null);
    assert.equal(store.findDuplicate({ workbook, analysisMode: "latest", requestedDate: null }), null);
    assert.equal(store.findDuplicate({ workbook: Buffer.from([0x50, 0x4b]), analysisMode: "custom", requestedDate: "2026-11-20" }), null);
  } finally {
    store.close();
  }
});

test("analysis store lists saved analyses newest first with response summaries", () => {
  const store = createAnalysisStore(":memory:");
  try {
    const firstResponse = {
      ...sampleResponse,
      source_file: "first.xlsx",
      analysis_date: "2026-11-01",
      invoice_rows: 12,
      customer_count: 4,
    };
    const secondResponse = {
      ...sampleResponse,
      source_file: "second.xlsx",
      analysis_date: "2026-11-02",
      invoice_rows: 30,
      customer_count: 7,
    };
    const first = store.save({
      sourceFile: "first.xlsx",
      analysisMode: "custom",
      requestedDate: "2026-11-01",
      workbook: Buffer.from([1]),
      response: firstResponse,
    });
    const second = store.save({
      sourceFile: "second.xlsx",
      analysisMode: "today",
      requestedDate: "2026-11-02",
      workbook: Buffer.from([2]),
      response: secondResponse,
    });

    const list = store.list();
    assert.deepEqual(list.map((item) => item.id), [second.id, first.id]);
    assert.equal(list[0].sourceFile, "second.xlsx");
    assert.equal(list[0].analysisMode, "today");
    assert.equal(list[0].requestedDate, "2026-11-02");
    assert.equal(list[0].analysisDate, "2026-11-02");
    assert.equal(list[0].invoiceRows, 30);
    assert.equal(list[0].customerCount, 7);
    assert.equal(list[1].invoiceRows, 12);
    assert.equal(list[1].customerCount, 4);

    const fetched = store.get(first.id);
    assert.equal(fetched?.sourceFile, "first.xlsx");
    assert.equal(fetched?.analysisMode, "custom");
    assert.deepEqual(fetched?.response, firstResponse);
    assert.equal(store.get(99999), null);
    assert.equal(store.get(0), null);
  } finally {
    store.close();
  }
});

test("analysis store returns one customer's predictions across saved analyses", () => {
  const store = createAnalysisStore(":memory:");
  try {
    const withCustomer = (probability: number) => ({
      ok: true,
      source_file: "invoices.xlsx",
      analysis_date: "2026-11-20",
      customer_count: 1,
      customers: [{
        customer_id: "00127",
        features: { recency: 4 },
        models: [{ model_id: "random_forest", status: "available", churn_probability: probability }],
      }],
    });
    const first = store.save({
      sourceFile: "first.xlsx",
      analysisMode: "custom",
      requestedDate: "2026-11-01",
      workbook: Buffer.from([1]),
      response: { ...withCustomer(0.2), source_file: "first.xlsx", analysis_date: "2026-11-01" },
    });
    const middle = store.save({
      sourceFile: "middle.xlsx",
      analysisMode: "custom",
      requestedDate: "2026-11-10",
      workbook: Buffer.from([2]),
      response: { ok: true, source_file: "middle.xlsx", analysis_date: "2026-11-10", customer_count: 0, customers: [] },
    });
    const latest = store.save({
      sourceFile: "latest.xlsx",
      analysisMode: "custom",
      requestedDate: "2026-11-20",
      workbook: Buffer.from([3]),
      response: { ...withCustomer(0.6), source_file: "latest.xlsx", analysis_date: "2026-11-20" },
    });

    const history = store.predictionHistory("00127");
    assert.deepEqual(history.map((entry) => entry.analysisId), [latest.id, middle.id, first.id]);
    assert.equal((history[0].customer as { models: Array<{ churn_probability: number }> }).models[0].churn_probability, 0.6);
    assert.equal(history[1].customer, null);
    assert.equal((history[2].customer as { models: Array<{ churn_probability: number }> }).models[0].churn_probability, 0.2);
    assert.equal(history[0].analysisDate, "2026-11-20");
    assert.equal(history[0].sourceFile, "latest.xlsx");

    assert.deepEqual(store.predictionHistory("99999").map((entry) => entry.customer), [null, null, null]);
  } finally {
    store.close();
  }
});

test("analysis store backfills workbook hashes for an older database", () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "cirp-store-"));
  const databasePath = path.join(directory, "legacy.db");
  const workbook = Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x30]);
  const legacy = new DatabaseSync(databasePath);
  try {
    legacy.exec(`
      CREATE TABLE analyses (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_file TEXT NOT NULL,
        analysis_mode TEXT NOT NULL,
        requested_date TEXT,
        workbook BLOB NOT NULL,
        response_json TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
    `);
    legacy.prepare(`
      INSERT INTO analyses (source_file, analysis_mode, requested_date, workbook, response_json, created_at)
      VALUES (?, ?, ?, ?, ?, ?)
    `).run("legacy.xlsx", "custom", "2026-11-20", workbook, JSON.stringify(sampleResponse), "2026-12-05T00:00:00.000Z");
  } finally {
    legacy.close();
  }

  const store = createAnalysisStore(databasePath);
  try {
    const duplicate = store.findDuplicate({ workbook, analysisMode: "custom", requestedDate: "2026-11-20" });
    assert.equal(duplicate?.sourceFile, "legacy.xlsx");
    assert.equal(duplicate?.analysisMode, "custom");
    assert.equal(duplicate?.requestedDate, "2026-11-20");
    assert.deepEqual(duplicate?.response, sampleResponse);
  } finally {
    store.close();
    fs.rmSync(directory, { recursive: true, force: true });
  }
});
