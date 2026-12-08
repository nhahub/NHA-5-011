import assert from "node:assert/strict";
import { test } from "node:test";
import { mean, sumKnown, formatNumber, formatPercent, compareNullable } from "../src/utils/analytics";
import { CLASSIFIER_MODELS, MODEL_LIST } from "../src/data/models";

test("missing predictions never become zero-risk observations", () => {
  assert.ok(Math.abs(mean([null, 0.8, undefined, 0.4])! - 0.6) < 1e-12);
  assert.equal(mean([null, undefined, NaN]), null);
  assert.equal(sumKnown([null, undefined]), null);
  assert.equal(sumKnown([0, null, 2]), 2);
  assert.equal(formatNumber(null), "—");
  assert.equal(formatPercent(null), "—");
  assert.equal(formatPercent(0), "0.0%");
  assert.equal(formatPercent(0.7), "70.0%");
});

test("missing values sort last in either direction", () => {
  for (const direction of ["asc", "desc"] as const) {
    const values = [null, 0.1, 0.8, null].sort((a, b) => compareNullable(a, b, direction));
    assert.deepEqual(values.slice(2), [null, null]);
    assert.deepEqual(values.slice(0, 2), direction === "asc" ? [0.1, 0.8] : [0.8, 0.1]);
  }
});

test("four artifacts have separate roles and only the two classifiers can drive churn", () => {
  assert.deepEqual(MODEL_LIST.map(model => model.id), ["random_forest", "deep_learning_ftt", "kmeans", "bgnbd_improved"]);
  assert.deepEqual(CLASSIFIER_MODELS.map(model => model.id), ["random_forest", "deep_learning_ftt"]);
});
