import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { getModelStatuses, runInvoiceInference, getLatestSavedAnalysis, clearSavedAnalyses, recalculateSavedAnalysis } from "../src/services/modelApi";

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

test("invoice inference sends the Excel bytes to the local model API", async () => {
  let request: { url: string; init?: RequestInit } | undefined;
  globalThis.fetch = (async (input, init) => {
    request = { url: String(input), init };
    return new Response(JSON.stringify({ ok: true, customers: [], model_statuses: [] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;

  const file = new File([new Uint8Array([0x50, 0x4b])], "invoices sample.xlsx");
  const result = await runInvoiceInference(file);

  assert.equal(result.ok, true);
  assert.equal(request?.url, "/api/model-inference");
  assert.equal(request?.init?.method, "POST");
  const headers = new Headers(request?.init?.headers);
  assert.equal(headers.get("content-type"), "application/octet-stream");
  assert.equal(headers.get("x-upload-name"), "invoices%20sample.xlsx");
  assert.equal(headers.get("x-analysis-mode"), "latest");
  assert.equal(headers.get("x-analysis-date"), null);
  assert.deepEqual(Array.from(new Uint8Array(request?.init?.body as ArrayBuffer)), [0x50, 0x4b]);
});

test("invoice inference sends custom analysis date headers", async () => {
  let request: { init?: RequestInit } | undefined;
  globalThis.fetch = (async (input, init) => {
    request = { init };
    return new Response(JSON.stringify({ ok: true, customers: [], model_statuses: [] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;

  await runInvoiceInference(new File([new Uint8Array([0x50, 0x4b])], "invoices.xlsx"), {
    mode: "custom",
    customDate: "2026-10-15",
  });

  const headers = new Headers(request?.init?.headers);
  assert.equal(headers.get("x-analysis-mode"), "custom");
  assert.equal(headers.get("x-analysis-date"), "2026-10-15");
});

test("invoice inference refuses formats other than xlsx and xls", async () => {
  let called = false;
  globalThis.fetch = (async () => {
    called = true;
    return new Response();
  }) as typeof fetch;

  await assert.rejects(
    runInvoiceInference(new File(["data"], "customers.csv")),
    /Excel files only/,
  );
  assert.equal(called, false);
});

test("model API errors use a safe server message", async () => {
  globalThis.fetch = (async () => new Response(JSON.stringify({
    ok: false,
    error: { code: "model_runtime_unavailable", message: "The local model runtime is unavailable." },
  }), { status: 503, headers: { "content-type": "application/json" } })) as typeof fetch;

  await assert.rejects(getModelStatuses(), /local model runtime is unavailable/i);
});

test("latest saved analysis is read from the local persistence endpoint", async () => {
  let request: { url: string; init?: RequestInit } | undefined;
  const analysis = {
    id: 3,
    sourceFile: "invoices.xlsx",
    analysisMode: "today",
    requestedDate: "2026-11-30",
    createdAt: "2026-11-30T10:00:00.000Z",
    response: { ok: true, customers: [] },
  };
  globalThis.fetch = (async (input, init) => {
    request = { url: String(input), init };
    return new Response(JSON.stringify({ ok: true, analysis }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;

  const saved = await getLatestSavedAnalysis();
  assert.equal(request?.url, "/api/latest-analysis");
  assert.equal(new Headers(request?.init?.headers).get("accept"), "application/json");
  assert.deepEqual(saved, analysis);
});

test("saved analyses can be cleared through the local persistence endpoint", async () => {
  let request: { url: string; init?: RequestInit } | undefined;
  globalThis.fetch = (async (input, init) => {
    request = { url: String(input), init };
    return new Response(JSON.stringify({ ok: true, deleted: 2 }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;

  assert.equal(await clearSavedAnalyses(), 2);
  assert.equal(request?.url, "/api/saved-analyses");
  assert.equal(request?.init?.method, "DELETE");
});

test("saved workbook recalculation sends the selected analysis date", async () => {
  let request: { url: string; init?: RequestInit } | undefined;
  globalThis.fetch = (async (input, init) => {
    request = { url: String(input), init };
    return new Response(JSON.stringify({ ok: true, customers: [], model_statuses: [] }), {
      status: 200,
      headers: { "content-type": "application/json" },
    });
  }) as typeof fetch;

  await recalculateSavedAnalysis({ mode: "custom", customDate: "2026-11-01" });

  assert.equal(request?.url, "/api/recalculate-analysis");
  assert.equal(request?.init?.method, "POST");
  const headers = new Headers(request?.init?.headers);
  assert.equal(headers.get("x-analysis-mode"), "custom");
  assert.equal(headers.get("x-analysis-date"), "2026-11-01");
});
