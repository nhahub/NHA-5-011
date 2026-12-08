import assert from "node:assert/strict";
import { test } from "node:test";
import { mapInferenceCustomers } from "../src/utils/modelResults";
import { buildPredictionHistoryRows, latestPredictionRow } from "../src/utils/predictionHistory";
import { InferenceCustomer, InvoiceInferenceResponse, PredictionHistoryEntry } from "../src/types/cirp";

const payload: InvoiceInferenceResponse = {
  ok: true,
  source_file: "invoices.xlsx",
  analysis_date: "2026-11-29",
  feature_version: "reconstructed-v1",
  invoice_rows: 2,
  customer_count: 1,
  model_statuses: [],
  diagnostics: {
    feature_version: "reconstructed-v1",
    training_parity_verified: false,
    missing_required_fields: [],
    unavailable_features: ["n_unique_products"],
    currency_conflicts: 0,
    invalid_rows: 0,
    future_rows: 0,
    purchase_rows: 2,
    return_rows: 0,
  },
  customers: [{
    customer_id: "00127",
    features: {
      recency: 4,
      frequency: 2,
      monetary: 11,
      avg_order_value: 5.5,
      tenure: 28,
      avg_days_between_orders: 24,
      return_rate: 0,
      n_unique_products: null,
      orders_last_90d: 2,
      spend_trend: 1,
      frequency_trend: 1,
      country: "none",
      weekend_share: 0.5,
    },
    models: [
      { customer_id: "00127", model_id: "random_forest", model_version: "rf", status: "error", health: "error", warning: null, error: "Unavailable customer features: n_unique_products", threshold: 0.5, horizon_days: 90, churn_probability: null, churn_prediction: null },
      { customer_id: "00127", model_id: "deep_learning_ftt", model_version: "ftt", status: "error", health: "error", warning: null, error: "Unavailable customer features: n_unique_products", threshold: 0.58, horizon_days: 90, churn_probability: null, churn_prediction: null },
      { customer_id: "00127", model_id: "kmeans", model_version: "km", status: "available", health: "healthy", warning: null, error: null, threshold: null, horizon_days: null, cluster: 2, cluster_name: "Segment 2" },
      { customer_id: "00127", model_id: "bgnbd_improved", model_version: "bg", status: "available", health: "warning", warning: "training parity not verified", error: null, threshold: null, horizon_days: 90, p_alive: 0.91, expected_purchases: 1.1, bgnbd_no_purchase_probability: 0.14 },
    ],
  }],
};

test("invoice results preserve IDs and keep missing churn features unavailable", () => {
  const customers = mapInferenceCustomers(payload, "random_forest", { high: 65, medium: 35 });
  assert.equal(customers[0].customerId, "00127");
  assert.equal(customers[0].churnProbability, null);
  assert.equal(customers[0].riskLevel, "Unavailable");
  assert.equal(customers[0].features.discountRatio, null);
  assert.equal(customers[0].segment, "Segment 2");
  assert.equal(customers[0].estimatedClv, null);
  assert.equal(customers[0].topDrivers.length, 0);
  assert.equal(customers[0].modelResults.length, 4);
});

test("risk buckets are derived only from a real selected classifier probability", () => {
  const updated = mapInferenceCustomers(payload, "deep_learning_ftt", { high: 65, medium: 35 });
  assert.equal(updated[0].riskLevel, "Unavailable");

  payload.customers[0].models[1] = {
    customer_id: "00127", model_id: "deep_learning_ftt", model_version: "ftt", status: "available", health: "healthy", warning: null, error: null, threshold: 0.58, horizon_days: 90, churn_probability: 0.7, churn_prediction: 1,
  };
  const scored = mapInferenceCustomers(payload, "deep_learning_ftt", { high: 65, medium: 35 });
  assert.equal(scored[0].churnProbability, 0.7);
  assert.equal(scored[0].riskLevel, "High");
});

function historyCustomer(randomForest: number | null, deepLearning: number | null): InferenceCustomer {
  return {
    customer_id: "00127",
    features: {} as InferenceCustomer["features"],
    models: [
      { customer_id: "00127", model_id: "random_forest", model_version: "rf", status: "available", health: "healthy", warning: null, error: null, threshold: 0.5, horizon_days: 90, churn_probability: randomForest, churn_prediction: null },
      { customer_id: "00127", model_id: "deep_learning_ftt", model_version: "ftt", status: "available", health: "healthy", warning: null, error: null, threshold: 0.58, horizon_days: 90, churn_probability: deepLearning, churn_prediction: null },
      { customer_id: "00127", model_id: "bgnbd_improved", model_version: "bg", status: "available", health: "warning", warning: null, error: null, threshold: null, horizon_days: 90, p_alive: 0.4, expected_purchases: 1.1, bgnbd_no_purchase_probability: 0.14 },
    ],
  };
}

const historyEntries: PredictionHistoryEntry[] = [
  { analysisId: 3, sourceFile: "latest.xlsx", analysisMode: "custom", requestedDate: "2026-11-20", createdAt: "2026-11-20T10:00:00.000Z", analysisDate: "2026-11-20", customer: historyCustomer(0.7, 0.8) },
  { analysisId: 2, sourceFile: "middle.xlsx", analysisMode: "custom", requestedDate: "2026-11-10", createdAt: "2026-11-10T10:00:00.000Z", analysisDate: "2026-11-10", customer: null },
  { analysisId: 1, sourceFile: "oldest.xlsx", analysisMode: "custom", requestedDate: "2026-11-01", createdAt: "2026-11-01T10:00:00.000Z", analysisDate: "2026-11-01", customer: historyCustomer(0.55, 0.5) },
];

test("prediction history computes change against the previous saved analysis", () => {
  const rows = buildPredictionHistoryRows(historyEntries, "random_forest", { high: 65, medium: 35 });
  assert.deepEqual(rows.map((row) => row.analysisId), [3, 2, 1]);
  assert.equal(rows[0].probability, 0.7);
  assert.equal(rows[0].riskLevel, "High");
  assert.equal(Math.round((rows[0].changePts ?? 0) * 10) / 10, 15);
  assert.equal(rows[1].present, false);
  assert.equal(rows[1].probability, null);
  assert.equal(rows[1].changePts, null);
  assert.equal(rows[2].riskLevel, "Medium");
  assert.equal(rows[2].changePts, null);
  assert.equal(rows[0].pAlive, 0.4);
  assert.equal(latestPredictionRow(rows)?.analysisId, 3);

  const deepLearning = buildPredictionHistoryRows(historyEntries, "deep_learning_ftt", { high: 65, medium: 35 });
  assert.equal(deepLearning[0].probability, 0.8);
  assert.equal(Math.round((deepLearning[0].changePts ?? 0) * 10) / 10, 30);
});
