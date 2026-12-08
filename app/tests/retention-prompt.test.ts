import assert from "node:assert/strict";
import { test } from "node:test";
import { buildRetentionPrompt } from "../server";

test("optional playbook uses real invoice metrics without invented discount or support data", () => {
  const prompt = buildRetentionPrompt({ activeModelName: "Random Forest", datasetSource: "invoices.xlsx", customer: {
    customerId: "00127", segment: "Segment 2", churnProbability: 0.5, riskLevel: "Medium",
    recencyDays: 4, frequencyCount: 2, monetaryTotal: 11, avgOrderValue: 5.5, returnRate: 0,
  }});
  assert.doesNotMatch(prompt, /equal-weight|non-UK|UK scenario|Input policy/i);
  assert.ok(!/NaN|undefined|XGBoost|Balanced RFM|\$/.test(prompt));
  assert.ok(prompt.includes("Discount and support-ticket data: not supplied"));
});
