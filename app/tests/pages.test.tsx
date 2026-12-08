import assert from "node:assert/strict";
import { test } from "node:test";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { CirpContext } from "../src/context/CirpContext";
import { ML_MODELS } from "../src/data/models";
import { OverviewPage } from "../src/pages/OverviewPage";
import { ChurnAnalysisPage } from "../src/pages/ChurnAnalysisPage";
import { CustomerExplorerPage } from "../src/pages/CustomerExplorerPage";
import { CustomerDetailsPage } from "../src/pages/CustomerDetailsPage";
import { SegmentationPage } from "../src/pages/SegmentationPage";
import { ModelInsightsPage } from "../src/pages/ModelInsightsPage";
import { DataManagementPage } from "../src/pages/DataManagementPage";
import { DatabaseHistoryPage } from "../src/pages/DatabaseHistoryPage";
import { PredictionHistoryPage, PredictionHistoryTable } from "../src/pages/PredictionHistoryPage";
import { SettingsPage } from "../src/pages/SettingsPage";
import { HelpPage } from "../src/pages/HelpPage";
import { TopBar } from "../src/components/layout/TopBar";
import { AnalysisNotice } from "../src/components/ui/AnalysisNotice";
import { Sidebar } from "../src/components/layout/Sidebar";
import { ScoredCustomer } from "../src/types/cirp";
import { InferenceCustomer, InvoiceInferenceResponse, PredictionHistoryEntry } from "../src/types/cirp";
import { buildPredictionHistoryRows } from "../src/utils/predictionHistory";

const noop = () => {};

function responseForParity(verified: boolean, version = "training-aligned-v2"): InvoiceInferenceResponse {
  return {
    ok: true, source_file: "invoices.xlsx", analysis_date: "2026-01-10", feature_version: version,
    invoice_rows: 0, customer_count: 0, customers: [], model_statuses: [],
    diagnostics: {
      feature_version: version, training_parity_verified: verified,
      training_parity_scope: "22 features; 17119 reference rows; not a guarantee for generic uploads.",
      missing_required_fields: [], unavailable_features: [], currency_conflicts: 0,
      invalid_rows: 0, future_rows: 0, purchase_rows: 0, return_rows: 0,
    },
  };
}

test("verified features leave no empty amber notice and Model Insights uses actual diagnostics", () => {
  const context = {
    ...workspace([])!,
    inferenceResponse: responseForParity(true),
    modelStatuses: [{ model_id: "random_forest", model_version: "rf", status: "available", health: "healthy", warning: null, error: null, threshold: 0.45, horizon_days: 90, info: "Isolated scikit-learn 1.7.2 runtime." }] as const,
  };
  const value = { ...context, modelStatuses: [...context.modelStatuses] };
  const notice = renderToStaticMarkup(<CirpContext.Provider value={value}><AnalysisNotice /></CirpContext.Provider>);
  assert.equal(notice, "");
  const html = renderToStaticMarkup(<CirpContext.Provider value={value}><ModelInsightsPage /></CirpContext.Provider>);
  assert.ok(html.includes("training-aligned-v2") && html.includes("17119 reference rows"));
  assert.ok(html.includes("Isolated scikit-learn 1.7.2 runtime."));
  assert.doesNotMatch(html, /reconstructed-v1|Numerical parity with training has not been verified/i);
  const dataPage = renderToStaticMarkup(<CirpContext.Provider value={value}><DataManagementPage /></CirpContext.Provider>);
  assert.ok(dataPage.includes("training-aligned-v2"));
  assert.doesNotMatch(dataPage, /Feature reconstruction has not been verified against training/);
});

test("unverified saved analyses still disclose parity warnings", () => {
  const context = { ...workspace([])!, inferenceResponse: responseForParity(false, "reconstructed-v1") };
  const html = renderToStaticMarkup(<CirpContext.Provider value={context}><AnalysisNotice /><ModelInsightsPage /></CirpContext.Provider>);
  const notice = renderToStaticMarkup(<CirpContext.Provider value={context}><AnalysisNotice /></CirpContext.Provider>);
  assert.ok(notice.includes("Feature pipeline: reconstructed-v1"));
  assert.ok(html.includes("Feature pipeline: reconstructed-v1"));
  assert.ok(html.includes("Numerical parity with training has not been verified"));
  assert.ok(html.includes("Recalculate the saved workbook"));
});

test("verified reference parity does not hide unavailable customer results", () => {
  const context = { ...workspace([unknownCustomer])!, inferenceResponse: responseForParity(true) };
  const notice = renderToStaticMarkup(<CirpContext.Provider value={context}><AnalysisNotice /></CirpContext.Provider>);
  assert.ok(notice.includes("1 customers have no result from the selected churn classifier"));
  assert.doesNotMatch(notice, /Numerical parity with training has not been verified/);
});
const unknownCustomer: ScoredCustomer = {
  customerId: "00127", segment: "Artifact segment 7", churnProbability: null, riskLevel: "Unavailable",
  features: { recencyDays: 4, frequencyCount: 2, monetaryTotal: 11, avgOrderValue: 5.5, discountRatio: null, avgDaysBetweenOrders: 24, returnRate: 0, ticketVelocity: null },
  estimatedClv: null, rfmScore: null, topDrivers: [], behavioralInsights: [],
  modelResults: [
    { customer_id: "00127", model_id: "random_forest", model_version: "rf", status: "error", health: "error", warning: null, error: "Missing product features", threshold: 0.5, horizon_days: 90, churn_probability: null, churn_prediction: null },
    { customer_id: "00127", model_id: "bgnbd_improved", model_version: "bg", status: "available", health: "warning", warning: "training parity not verified", error: null, threshold: null, horizon_days: 90, p_alive: 0.91, expected_purchases: 1.75, bgnbd_no_purchase_probability: 0.14, expected_purchases_by_horizon: { "30": 0.62, "60": 1.18, "90": 1.75 } },
  ],
};

function workspace(customers: ScoredCustomer[]): React.ContextType<typeof CirpContext> {
  return {
    activePage: "overview", setActivePage: noop, selectedCustomerId: customers[0]?.customerId ?? null, openCustomerDetails: noop,
    explorerRiskFilter: "All", setExplorerRiskFilter: noop, explorerSegmentFilter: "All", setExplorerSegmentFilter: noop,
    activeModelId: "random_forest", activeModel: ML_MODELS.random_forest, switchPrimaryModel: noop,
    riskThresholds: { high: 65, medium: 35 }, updateRiskThresholds: noop, rawCustomers: [], scoredCustomers: customers,
    datasetMeta: { sourceType: "empty", name: "No invoice file loaded", uploadedAt: "", rowCount: 0, columnCount: null, qualityScore: null, missingValuesCount: null, duplicateIdsCount: null, outlierCount: null, columnMappings: [], transformationSteps: [] },
    inferenceResponse: null, modelStatuses: [], uploadDatasetFile: async () => {}, recalculateAnalysis: async () => {}, clearDataset: noop,
    isProcessingUpload: false, isRestoringAnalysis: false, isRecalculating: false,
    savedAnalyses: [], isLoadingHistory: false, restoringAnalysisId: null, activeSavedAnalysisId: null, historyError: null,
    refreshSavedAnalyses: async () => {}, restoreSavedAnalysis: async () => {}, clearHistoryError: noop,
    uploadError: null, clearUploadError: noop, notifications: [], markAllNotificationsRead: noop,
    alertPrefs: { highRiskSpikeAlert: true, batchUploadDigest: true, modelDriftNotice: false }, setAlertPrefs: noop,
    toastMessage: null, dismissToast: noop,
  };
}

for (const [name, Component] of Object.entries({ OverviewPage, ChurnAnalysisPage, CustomerExplorerPage, CustomerDetailsPage, SegmentationPage, ModelInsightsPage, DataManagementPage, DatabaseHistoryPage, PredictionHistoryPage, SettingsPage, HelpPage })) {
  for (const customers of [[], [unknownCustomer]]) {
    test(`${name} renders ${customers.length ? "unavailable real results" : "an empty analysis"} without invented values`, () => {
      const html = renderToStaticMarkup(<CirpContext.Provider value={workspace(customers)}><Component /></CirpContext.Provider>);
      assert.ok(!/NaN|undefined|XGBoost|LightGBM|Logistic Regression|8-feature|8 standardized/.test(html), `${name}: stale demo content or missing-value leakage`);
      if (customers.length && name === "SegmentationPage") assert.ok(html.includes("Artifact segment 7"), "must use artifact segment names");
      if (customers.length && name === "CustomerDetailsPage") {
        assert.ok(html.includes("P(alive)"), "BG/NBD P(alive) must be visible");
        assert.ok(html.includes("Expected purchases"), "BG/NBD horizon expectations must be visible");
        for (const horizon of ["30d", "60d", "90d"]) assert.ok(html.includes(horizon), `BG/NBD ${horizon} expectation must be visible`);
      }
      if (name === "SettingsPage") assert.ok(html.includes("Open Help"), "Settings must expose the Help page link");
      if (name === "HelpPage") {
        assert.ok(html.includes("Data Dictionary") && html.includes("Segments") && html.includes("Model Guide"));
        assert.ok(html.includes("country") && html.includes("none"));
        assert.ok(html.includes("selected analysis date"));
        assert.doesNotMatch(html, /latest valid invoice date in the uploaded file/i);
        for (const profile of [
          "Loyal Champions",
          "New / Rising Customers",
          "At-Risk Occasionals",
          "Weekend Shoppers (Lapsing)",
          "One-Time Lapsed",
        ]) assert.ok(html.includes(profile), `Help Segments must show profile ${profile}`);
        assert.ok(html.includes("Recent, frequent, high spend"));
        assert.ok(html.includes("One purchase, long ago, small spend"));
        const segmentSection = html.match(/<section id="segments"[\s\S]*?<\/section>/)?.[0] ?? "";
        assert.ok(segmentSection, "Help must render a Segments section");
        assert.doesNotMatch(segmentSection, /recency|frequency|monetary|Feature|Use the observed/i);
      }
      if (name === "ModelInsightsPage") {
        for (const model of Object.values(ML_MODELS)) assert.ok(html.includes(model.name));
        assert.doesNotMatch(html, /Set K-Means as Primary|Set BG\/NBD as Primary/);
      }
    });
  }
}

test("global search renders without optional customer names", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([unknownCustomer])}><TopBar onOpenMobileMenu={noop} /></CirpContext.Provider>);
  assert.doesNotMatch(html, /undefined|NaN/);
});

test("TopBar shows the random male account identity and local avatar", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([])}><TopBar onOpenMobileMenu={noop} /></CirpContext.Provider>);
  assert.ok(html.includes("Sergio Chambers"), "random account name must be visible");
  assert.ok(html.includes("avatar_male_sergio_chambers"), "random male avatar asset must be used");
  assert.ok(html.includes("Sergio Chambers, Retention Director"), "avatar alt must match the account identity");
  assert.doesNotMatch(html, /Sarah Lin|avatar_executive_user/);
});

test("DataManagementPage exposes latest, today and custom analysis date options", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([])}><DataManagementPage /></CirpContext.Provider>);
  assert.ok(html.includes("aria-label=\"Analysis date mode\""), "analysis date mode selector must be available before upload");
  for (const value of ["latest", "today", "custom"]) {
    assert.ok(html.includes(`value="${value}"`), `analysis date option ${value} must be visible`);
  }
  assert.ok(html.includes("type=\"date\"") && html.includes("aria-label=\"Custom analysis date\""));
  assert.ok(html.includes("Latest valid invoice date; no wall-clock recency"));
});

test("Sidebar uses the supplied CIRP logo instead of the chart icon", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([])}><Sidebar mobileOpen={false} onCloseMobile={noop} /></CirpContext.Provider>);
  assert.ok(html.includes("cirp_logo_brand.png"), "supplied logo asset must be used");
  assert.ok(html.includes("alt=\"CIRP logo\""), "logo must have an accessible label");
  assert.doesNotMatch(html, /lucide-chart-column|BarChart3/);
});

test("Sidebar exposes the Database History page", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([])}><Sidebar mobileOpen={false} onCloseMobile={noop} /></CirpContext.Provider>);
  assert.ok(html.includes("Database History"), "Database History nav item must be visible");
  assert.ok(html.includes("Prediction History"), "Prediction History nav item must be visible");
});

test("DatabaseHistoryPage renders saved analyses with dates, counts and restore actions", () => {
  const context = {
    ...workspace([])!,
    activeSavedAnalysisId: 2,
    savedAnalyses: [
      { id: 3, sourceFile: "newest.xlsx", analysisMode: "today" as const, requestedDate: "2026-12-07", createdAt: "2026-12-07T09:30:00.000Z", invoiceRows: 80, customerCount: 12, analysisDate: "2026-12-07" },
      { id: 2, sourceFile: "current.xlsx", analysisMode: "custom" as const, requestedDate: "2026-11-20", createdAt: "2026-11-20T10:00:00.000Z", invoiceRows: 45, customerCount: 9, analysisDate: "2026-11-20" },
      { id: 1, sourceFile: "oldest.xlsx", analysisMode: "latest" as const, requestedDate: null, createdAt: "2026-11-01T08:15:00.000Z", invoiceRows: 30, customerCount: 7, analysisDate: "2026-10-30" },
    ],
  };
  const html = renderToStaticMarkup(<CirpContext.Provider value={context}><DatabaseHistoryPage /></CirpContext.Provider>);
  assert.ok(html.includes("newest.xlsx") && html.includes("current.xlsx") && html.includes("oldest.xlsx"));
  assert.ok(html.includes("Latest"), "the newest record must be marked latest");
  assert.ok(html.includes("Current"), "the active saved analysis must be marked current");
  assert.ok(html.includes("Restore"), "older records must expose a restore action");
  assert.ok(html.includes("2026-12-07") && html.includes("2026-11-20") && html.includes("2026-10-30"));
  assert.ok(html.includes(">80<") && html.includes(">12<"), "invoice row and customer counts must be visible");
  assert.doesNotMatch(html, /NaN|undefined/);
});

test("DatabaseHistoryPage shows an empty state when nothing is saved", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([])}><DatabaseHistoryPage /></CirpContext.Provider>);
  assert.ok(html.includes("No saved analyses yet"));
  assert.ok(html.includes("Go to Data Management"));
});

test("PredictionHistoryPage shows an empty state when nothing is saved", () => {
  const html = renderToStaticMarkup(<CirpContext.Provider value={workspace([])}><PredictionHistoryPage /></CirpContext.Provider>);
  assert.ok(html.includes("No prediction history yet"));
  assert.ok(html.includes("Go to Data Management"));
});

test("PredictionHistoryPage asks for a customer when history exists", () => {
  const context = {
    ...workspace([])!,
    savedAnalyses: [
      { id: 1, sourceFile: "latest.xlsx", analysisMode: "latest" as const, requestedDate: null, createdAt: "2026-12-07T09:30:00.000Z", invoiceRows: 10, customerCount: 2, analysisDate: "2026-11-20" },
    ],
  };
  const html = renderToStaticMarkup(<CirpContext.Provider value={context}><PredictionHistoryPage /></CirpContext.Provider>);
  assert.ok(html.includes("Customer ID"));
  assert.ok(html.includes("View history"));
  assert.ok(html.includes("Choose a customer"));
  assert.ok(html.includes("Random Forest") && html.includes("Deep Learning"));
});

test("PredictionHistoryTable renders probabilities, risk, P(alive) and missing runs", () => {
  const customer: InferenceCustomer = {
    customer_id: "00127",
    features: {} as InferenceCustomer["features"],
    models: [
      { customer_id: "00127", model_id: "random_forest", model_version: "rf", status: "available", health: "healthy", warning: null, error: null, threshold: 0.5, horizon_days: 90, churn_probability: 0.72, churn_prediction: 1 },
      { customer_id: "00127", model_id: "bgnbd_improved", model_version: "bg", status: "available", health: "warning", warning: null, error: null, threshold: null, horizon_days: 90, p_alive: 0.91, expected_purchases: 1.1, bgnbd_no_purchase_probability: 0.14 },
    ],
  };
  const entries: PredictionHistoryEntry[] = [
    { analysisId: 2, sourceFile: "latest.xlsx", analysisMode: "custom", requestedDate: "2026-11-20", createdAt: "2026-11-20T10:00:00.000Z", analysisDate: "2026-11-20", customer },
    { analysisId: 1, sourceFile: "older.xlsx", analysisMode: "custom", requestedDate: "2026-11-01", createdAt: "2026-11-01T10:00:00.000Z", analysisDate: "2026-11-01", customer: null },
  ];
  const rows = buildPredictionHistoryRows(entries, "random_forest", { high: 65, medium: 35 });
  const html = renderToStaticMarkup(<PredictionHistoryTable rows={rows} modelName="Random Forest" />);
  assert.ok(html.includes("latest.xlsx") && html.includes("older.xlsx"));
  assert.ok(html.includes("72.0%"), "churn probability must be visible");
  assert.ok(html.includes("High"), "risk band must come from the real probability");
  assert.ok(html.includes("91.0%"), "BG/NBD P(alive) must be visible");
  assert.ok(html.includes("Customer not in this analysis"));
  assert.doesNotMatch(html, /NaN|undefined/);
});
