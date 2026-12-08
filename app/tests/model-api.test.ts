import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer, type Server } from "node:http";
import { afterEach, test } from "node:test";
import { AnalysisStore, createAnalysisStore } from "../analysisStore.ts";
import { createApp } from "../server.ts";

type WorkerRunner = NonNullable<Parameters<typeof createApp>[0]>["runWorker"];
const servers: Server[] = [];
const stores: AnalysisStore[] = [];

async function startApi(runWorker?: WorkerRunner, store?: AnalysisStore) {
  const server = createServer(createApp({ modelRoot: "model", runWorker, store }));
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  servers.push(server);
  const address = server.address();
  assert(address && typeof address === "object");
  return `http://127.0.0.1:${address.port}`;
}

afterEach(async () => {
  await Promise.all(servers.splice(0).map((server) => new Promise<void>((resolve, reject) => {
    server.close((error) => error ? reject(error) : resolve());
  })));
  for (const store of stores.splice(0)) store.close();
});

test("model status uses the selected local worker", async () => {
  const base = await startApi(async (operation, options) => ({
    ok: true,
    operation,
    modelRoot: options?.modelRoot,
    model_statuses: [{ model_id: "random_forest", status: "available" }],
  }));

  const response = await fetch(`${base}/api/model-status`);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), {
    ok: true,
    operation: "status",
    modelRoot: "model",
    model_statuses: [{ model_id: "random_forest", status: "available" }],
  });
});

test("invoice upload streams raw bytes with the Excel filename to inference", async () => {
  const workbook = Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x10]);
  const base = await startApi(async (operation, options) => {
    assert.equal(operation, "score");
    assert.equal(options?.filename, "invoices 2026.xlsx");
    assert.deepEqual(options?.input, workbook);
    return { ok: true, customer_count: 10, customers: [] };
  });

  const response = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": encodeURIComponent("invoices 2026.xlsx"),
    },
    body: Uint8Array.from(workbook),
  });

  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { ok: true, customer_count: 10, customers: [] });
});

test("invoice upload rejects paths and unsupported content before inference", async () => {
  let calls = 0;
  const base = await startApi(async () => {
    calls += 1;
    return { ok: true };
  });

  const wrongType = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ filename: "invoices.xlsx" }),
  });
  assert.equal(wrongType.status, 415);

  const invalidName = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": encodeURIComponent("../private.xlsx"),
    },
    body: Uint8Array.from([0x50, 0x4b]),
  });
  assert.equal(invalidName.status, 400);
  assert.equal(calls, 0);
});

test("analysis date headers choose the worker snapshot date", async () => {
  let analysisDate: string | undefined;
  const base = await startApi(async (_operation, options) => {
    analysisDate = options?.analysisDate;
    return { ok: true, customers: [] };
  });

  const custom = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": "invoices.xlsx",
      "x-analysis-mode": "custom",
      "x-analysis-date": "2026-10-15",
    },
    body: Uint8Array.from([0x50, 0x4b]),
  });
  assert.equal(custom.status, 200);
  assert.equal(analysisDate, "2026-10-15");

  const latest = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": "invoices.xlsx",
      "x-analysis-mode": "latest",
    },
    body: Uint8Array.from([0x50, 0x4b]),
  });
  assert.equal(latest.status, 200);
  assert.equal(analysisDate, undefined);
});

test("today mode resolves to UTC and invalid custom dates are rejected", async () => {
  let calls = 0;
  let analysisDate: string | undefined;
  const base = await startApi(async (_operation, options) => {
    calls += 1;
    analysisDate = options?.analysisDate;
    return { ok: true, customers: [] };
  });

  const today = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": "invoices.xlsx",
      "x-analysis-mode": "today",
    },
    body: Uint8Array.from([0x50, 0x4b]),
  });
  assert.equal(today.status, 200);
  assert.match(analysisDate ?? "", /^\d{4}-\d{2}-\d{2}$/);
  assert.equal(analysisDate, new Date().toISOString().slice(0, 10));

  const invalid = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": "invoices.xlsx",
      "x-analysis-mode": "custom",
      "x-analysis-date": "2026-02-30",
    },
    body: Uint8Array.from([0x50, 0x4b]),
  });
  assert.equal(invalid.status, 400);
  assert.equal((await invalid.json() as { error?: { code?: string } }).error?.code, "invalid_analysis_date");
  assert.equal(calls, 1);
});

test("invoice upload never exposes worker exceptions", async () => {
  const base = await startApi(async () => {
    throw new Error("private path or stack details");
  });

  const response = await fetch(`${base}/api/model-status`);
  assert.equal(response.status, 503);
  assert.deepEqual(await response.json(), {
    ok: false,
    error: { code: "model_runtime_unavailable", message: "The local model runtime is unavailable." },
  });
});

test("successful invoice analyses are saved and can be cleared", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const responseBody = {
    ok: true,
    source_file: "invoices.xlsx",
    analysis_date: "2026-11-20",
    customers: [],
  };
  const base = await startApi(async () => responseBody, store);

  const inference = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": encodeURIComponent("invoices.xlsx"),
      "x-analysis-mode": "custom",
      "x-analysis-date": "2026-11-20",
    },
    body: Uint8Array.from([0x50, 0x4b, 0x03, 0x04]),
  });
  assert.equal(inference.status, 200);

  const latest = await fetch(`${base}/api/latest-analysis`);
  assert.equal(latest.status, 200);
  const latestPayload = await latest.json() as {
    ok: true;
    analysis: { sourceFile: string; analysisMode: string; requestedDate: string | null; response: unknown } | null;
  };
  assert.equal(latestPayload.ok, true);
  assert.equal(latestPayload.analysis?.sourceFile, "invoices.xlsx");
  assert.equal(latestPayload.analysis?.analysisMode, "custom");
  assert.equal(latestPayload.analysis?.requestedDate, "2026-11-20");
  assert.deepEqual(latestPayload.analysis?.response, responseBody);

  const cleared = await fetch(`${base}/api/saved-analyses`, { method: "DELETE" });
  assert.equal(cleared.status, 200);
  assert.deepEqual(await cleared.json(), { ok: true, deleted: 1 });

  const afterClear = await fetch(`${base}/api/latest-analysis`);
  assert.deepEqual(await afterClear.json(), { ok: true, analysis: null });
});

test("saved analyses can be listed and opened for restore", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const firstResponse = {
    ok: true,
    source_file: "first.xlsx",
    analysis_date: "2026-11-01",
    invoice_rows: 12,
    customer_count: 4,
    customers: [],
  };
  const secondResponse = {
    ok: true,
    source_file: "second.xlsx",
    analysis_date: "2026-11-02",
    invoice_rows: 30,
    customer_count: 7,
    customers: [],
  };
  const first = store.save({
    sourceFile: "first.xlsx",
    analysisMode: "custom",
    requestedDate: "2026-11-01",
    workbook: Buffer.from([0x50, 0x4b, 0x01]),
    response: firstResponse,
  });
  const second = store.save({
    sourceFile: "second.xlsx",
    analysisMode: "today",
    requestedDate: "2026-11-02",
    workbook: Buffer.from([0x50, 0x4b, 0x02]),
    response: secondResponse,
  });
  const base = await startApi(undefined, store);

  const listResponse = await fetch(`${base}/api/saved-analyses`);
  assert.equal(listResponse.status, 200);
  const listPayload = await listResponse.json() as {
    ok: true;
    analyses: Array<{ id: number; sourceFile: string; invoiceRows: number | null; customerCount: number | null; analysisDate: string | null }>;
  };
  assert.deepEqual(listPayload.analyses.map((item) => item.id), [second.id, first.id]);
  assert.equal(listPayload.analyses[0].sourceFile, "second.xlsx");
  assert.equal(listPayload.analyses[0].invoiceRows, 30);
  assert.equal(listPayload.analyses[0].customerCount, 7);
  assert.equal(listPayload.analyses[0].analysisDate, "2026-11-02");

  const detailResponse = await fetch(`${base}/api/saved-analyses/${first.id}`);
  assert.equal(detailResponse.status, 200);
  const detailPayload = await detailResponse.json() as { ok: true; analysis: { id: number; sourceFile: string; response: unknown } };
  assert.equal(detailPayload.analysis.id, first.id);
  assert.equal(detailPayload.analysis.sourceFile, "first.xlsx");
  assert.deepEqual(detailPayload.analysis.response, firstResponse);

  const missing = await fetch(`${base}/api/saved-analyses/99999`);
  assert.equal(missing.status, 404);
  assert.equal((await missing.json() as { error?: { code?: string } }).error?.code, "analysis_not_found");

  const invalid = await fetch(`${base}/api/saved-analyses/not-a-number`);
  assert.equal(invalid.status, 400);
  assert.equal((await invalid.json() as { error?: { code?: string } }).error?.code, "invalid_analysis_id");
});

test("prediction history returns saved runs for one customer", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const customerResponse = (probability: number, date: string) => ({
    ok: true,
    source_file: "invoices.xlsx",
    analysis_date: date,
    invoice_rows: 3,
    customer_count: 1,
    customers: [{
      customer_id: "00127",
      features: { recency: 4 },
      models: [{ model_id: "random_forest", status: "available", churn_probability: probability }],
    }],
  });
  store.save({
    sourceFile: "first.xlsx",
    analysisMode: "custom",
    requestedDate: "2026-11-01",
    workbook: Buffer.from([0x50, 0x4b, 0x11]),
    response: customerResponse(0.2, "2026-11-01"),
  });
  store.save({
    sourceFile: "latest.xlsx",
    analysisMode: "custom",
    requestedDate: "2026-11-20",
    workbook: Buffer.from([0x50, 0x4b, 0x12]),
    response: customerResponse(0.6, "2026-11-20"),
  });
  const base = await startApi(undefined, store);

  const response = await fetch(`${base}/api/prediction-history/00127`);
  assert.equal(response.status, 200);
  const payload = await response.json() as {
    ok: true;
    entries: Array<{ sourceFile: string; analysisDate: string | null; customer: { customer_id: string } | null }>;
  };
  assert.deepEqual(payload.entries.map((entry) => entry.sourceFile), ["latest.xlsx", "first.xlsx"]);
  assert.equal(payload.entries[0].analysisDate, "2026-11-20");
  assert.equal(payload.entries[0].customer?.customer_id, "00127");

  const unknown = await fetch(`${base}/api/prediction-history/99999`);
  assert.equal(unknown.status, 200);
  assert.deepEqual((await unknown.json() as { entries: Array<{ customer: unknown }> }).entries.map((entry) => entry.customer), [null, null]);

  const invalid = await fetch(`${base}/api/prediction-history/%20`);
  assert.equal(invalid.status, 400);
  assert.equal((await invalid.json() as { error?: { code?: string } }).error?.code, "invalid_customer_id");
});

test("prediction history is empty when persistence is unavailable", async () => {
  const base = await startApi(async () => ({ ok: true, customers: [] }));
  const response = await fetch(`${base}/api/prediction-history/00127`);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { ok: true, entries: [] });
});

test("saved analysis history is empty when persistence is unavailable", async () => {
  const base = await startApi(async () => ({ ok: true, customers: [] }));
  const response = await fetch(`${base}/api/saved-analyses`);
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { ok: true, analyses: [] });
});

test("failed inference results are not saved", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const base = await startApi(async () => ({ ok: false, error: { code: "invalid_workbook" } }), store);

  const inference = await fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": "invoices.xlsx",
    },
    body: Uint8Array.from([0x50, 0x4b]),
  });
  assert.equal(inference.status, 422);
  assert.equal(store.latest(), null);
});

test("saved workbook can be recalculated with a different analysis date", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const workbook = Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x11]);
  store.save({
    sourceFile: "invoices.xlsx",
    analysisMode: "latest",
    requestedDate: null,
    workbook,
    response: { ok: true, source_file: "invoices.xlsx", analysis_date: "2026-11-20T00:00:00", customers: [] },
  });

  const recalculated = {
    ok: true,
    source_file: "invoices.xlsx",
    analysis_date: "2026-11-01T00:00:00",
    customers: [],
  };
  const base = await startApi(async (operation, options) => {
    assert.equal(operation, "score");
    assert.equal(options?.filename, "invoices.xlsx");
    assert.deepEqual(options?.input, workbook);
    assert.equal(options?.analysisDate, "2026-11-01");
    return recalculated;
  }, store);

  const response = await fetch(`${base}/api/recalculate-analysis`, {
    method: "POST",
    headers: {
      "x-analysis-mode": "custom",
      "x-analysis-date": "2026-11-01",
    },
  });
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), recalculated);

  const latest = store.latest();
  assert.equal(latest?.analysisMode, "custom");
  assert.equal(latest?.requestedDate, "2026-11-01");
  assert.deepEqual(latest?.response, recalculated);
  assert.deepEqual(Array.from(store.latestWorkbook()?.workbook ?? []), Array.from(workbook));
});

test("recalculation without a saved workbook returns a clear error", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  let calls = 0;
  const base = await startApi(async () => {
    calls += 1;
    return { ok: true, customers: [] };
  }, store);

  const response = await fetch(`${base}/api/recalculate-analysis`, {
    method: "POST",
    headers: { "x-analysis-mode": "today" },
  });
  assert.equal(response.status, 404);
  assert.equal((await response.json() as { error?: { code?: string } }).error?.code, "no_saved_analysis");
  assert.equal(calls, 0);
});

test("re-uploading the same workbook for the same date reuses the saved result", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const workbook = Uint8Array.from([0x50, 0x4b, 0x03, 0x04, 0x44]);
  const responseBody = {
    ok: true,
    source_file: "invoices.xlsx",
    analysis_date: "2026-11-20T00:00:00",
    inference_revision: "training-aligned-v2-runtime-v2",
    customers: [],
  };
  let calls = 0;
  const base = await startApi(async () => {
    calls += 1;
    return responseBody;
  }, store);

  const upload = (date: string) => fetch(`${base}/api/model-inference`, {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": encodeURIComponent("invoices.xlsx"),
      "x-analysis-mode": "custom",
      "x-analysis-date": date,
    },
    body: workbook,
  });

  const first = await upload("2026-11-20");
  assert.equal(first.status, 200);
  const firstBody = await first.json() as { deduplicated?: boolean };
  assert.equal(firstBody.deduplicated, undefined);

  const duplicate = await upload("2026-11-20");
  assert.equal(duplicate.status, 200);
  const duplicateBody = await duplicate.json() as { deduplicated?: boolean };
  assert.equal(duplicateBody.deduplicated, true);
  assert.equal(calls, 1);
  assert.equal(store.latest()?.requestedDate, "2026-11-20");

  const differentDate = await upload("2026-11-01");
  assert.equal(differentDate.status, 200);
  const differentDateBody = await differentDate.json() as { deduplicated?: boolean };
  assert.equal(differentDateBody.deduplicated, undefined);
  assert.equal(calls, 2);
  assert.equal(store.latest()?.requestedDate, "2026-11-01");
});

test("recalculating the saved workbook with its current date does not run or save again", async () => {
  const store = createAnalysisStore(":memory:");
  stores.push(store);
  const workbook = Buffer.from([0x50, 0x4b, 0x03, 0x04, 0x55]);
  const savedResponse = {
    ok: true,
    source_file: "invoices.xlsx",
    analysis_date: "2026-11-20T00:00:00",
    inference_revision: "training-aligned-v2-runtime-v2",
    customers: [],
  };
  store.save({
    sourceFile: "invoices.xlsx",
    analysisMode: "custom",
    requestedDate: "2026-11-20",
    workbook,
    response: savedResponse,
  });

  let calls = 0;
  const base = await startApi(async () => {
    calls += 1;
    return { ok: true, customers: [] };
  }, store);

  const response = await fetch(`${base}/api/recalculate-analysis`, {
    method: "POST",
    headers: { "x-analysis-mode": "custom", "x-analysis-date": "2026-11-20" },
  });
  assert.equal(response.status, 200);
  assert.equal((await response.json() as { deduplicated?: boolean }).deduplicated, true);
  assert.equal(calls, 0);
  assert.equal(store.latest()?.id, 1);
});

for (const route of ["recalculate-analysis", "model-inference"]) {
  test(`${route} does not reuse a reconstructed-v1 result after the runtime revision changes`, async () => {
    const store = createAnalysisStore(":memory:");
    stores.push(store);
    const workbook = Buffer.from([0x50, 0x4b, 0x03, 0x04]);
    store.save({ sourceFile: "old.xlsx", analysisMode: "latest", requestedDate: null, workbook,
      response: { ok: true, feature_version: "reconstructed-v1", customers: [] } });
    let calls = 0;
    const base = await startApi(async () => {
      calls += 1;
      return { ok: true, feature_version: "training-aligned-v2", inference_revision: "training-aligned-v2-runtime-v2", customers: [] };
    }, store);
    const response = await fetch(`${base}/api/${route}`, {
      method: "POST",
      headers: { "content-type": "application/octet-stream", "x-upload-name": "old.xlsx" },
      ...(route === "model-inference" ? { body: workbook } : {}),
    });
    const body = await response.json() as { feature_version: string; deduplicated?: boolean };
    assert.equal(response.status, 200);
    assert.equal(calls, 1);
    assert.equal(body.feature_version, "training-aligned-v2");
    assert.equal(body.deduplicated, undefined);
    assert.equal((store.get(1)?.response as { feature_version: string }).feature_version, "reconstructed-v1", "historical record must stay unchanged");
  });
}
