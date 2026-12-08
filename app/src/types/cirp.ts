export type ModelId = "random_forest" | "deep_learning_ftt" | "kmeans" | "bgnbd_improved";
export type ChurnModelId = Extract<ModelId, "random_forest" | "deep_learning_ftt">;
export type ModelRole = "classifier" | "segmentation" | "portfolio";
export type ModelHealth = "healthy" | "warning" | "unavailable" | "error";

export type RiskLevel = "High" | "Medium" | "Low";

export type CustomerSegment = string;

export type NavPage =
  | "overview"
  | "churn-analysis"
  | "customers"
  | "customer-detail"
  | "segmentation"
  | "model-insights"
  | "data-management"
  | "database-history"
  | "prediction-history"
  | "settings"
  | "help";

export type FeatureKey =
  | "recencyDays"
  | "frequencyCount"
  | "monetaryTotal"
  | "avgOrderValue"
  | "discountRatio"
  | "avgDaysBetweenOrders"
  | "returnRate"
  | "ticketVelocity";

export interface RawCustomerRecord {
  customerId: string;
  name?: string;
  email?: string;
  signupDate?: string;
  lastOrderDate?: string;
  recencyDays?: number | null;
  totalOrders?: number | null;
  totalSpend?: number | null;
  discountedOrders?: number | null;
  returnedOrders?: number | null;
  supportTickets?: number | null;
  preferredCategory?: string;
  region?: string;
  historicalChurned?: boolean;
}

export interface EngineeredFeatures {
  recencyDays: number | null;
  frequencyCount: number | null;
  monetaryTotal: number | null;
  avgOrderValue: number | null;
  discountRatio: number | null;
  avgDaysBetweenOrders: number | null;
  returnRate: number | null;
  ticketVelocity: number | null;
  tenureDays?: number | null;
  uniqueProducts?: number | null;
  ordersLast90Days?: number | null;
  spendTrend?: number | null;
  frequencyTrend?: number | null;
  weekendShare?: number | null;
}

export interface FeatureContribution {
  featureKey: FeatureKey;
  label: string;
  contribution: number;
  direction: "Increases Risk" | "Reduces Risk";
  rawValueFormatted: string;
}

export interface ScoredCustomer extends RawCustomerRecord {
  features: EngineeredFeatures;
  churnProbability: number | null;
  riskLevel: RiskLevel | "Unavailable";
  segment: CustomerSegment;
  estimatedClv: number | null;
  rfmScore: string | null;
  topDrivers: FeatureContribution[];
  behavioralInsights: string[];
  modelResults: ModelResult[];
}

export interface ModelDefinition {
  id: ModelId;
  name: string;
  shortName: string;
  algorithmFamily: string;
  role: ModelRole;
  description: string;
  status?: ModelHealth;
  modelVersion?: string;
  threshold?: number | null;
  horizonDays?: number | null;
  warning?: string | null;
  error?: string | null;
}

export type ModelResult = {
  customer_id: string;
  model_id: ModelId;
  model_version: string;
  status: "available" | "unavailable" | "error";
  health: ModelHealth;
  warning: string | null;
  error: string | null;
  threshold: number | null;
  horizon_days: number | null;
} & (
  | { model_id: "random_forest" | "deep_learning_ftt"; churn_probability: number | null; churn_prediction: number | null }
  | { model_id: "kmeans"; cluster: number | null; cluster_name: string | null }
  | { model_id: "bgnbd_improved"; p_alive: number | null; expected_purchases: number | null; bgnbd_no_purchase_probability: number | null;
      expected_purchases_by_horizon?: { "30": number | null; "60": number | null; "90": number | null } }
);

export interface ModelStatusRecord {
  model_id: ModelId;
  model_version: string;
  status: "available" | "unavailable" | "error";
  health: ModelHealth;
  threshold: number | null;
  horizon_days: number | null;
  warning: string | null;
  info?: string | null;
  error: string | null;
}

export interface ModelFeatureSnapshot {
  recency: number | null;
  frequency: number | null;
  monetary: number | null;
  avg_order_value: number | null;
  tenure: number | null;
  avg_days_between_orders: number | null;
  return_rate: number | null;
  n_unique_products: number | null;
  orders_last_90d: number | null;
  spend_trend: number | null;
  frequency_trend: number | null;
  country: string | null;
  weekend_share: number | null;
  std_order_value?: number | null;
  std_days_between_orders?: number | null;
  recency_to_gap_ratio?: number | null;
  is_single_order?: number | null;
  avg_basket_size?: number | null;
  avg_unit_price?: number | null;
  orders_last_30d?: number | null;
  orders_last_60d?: number | null;
  spend_last_90d?: number | null;
}

export type AnalysisDateMode = "latest" | "today" | "custom";

export interface AnalysisDateOptions {
  mode: AnalysisDateMode;
  customDate?: string;
}

export interface InferenceCustomer {
  customer_id: string;
  features: ModelFeatureSnapshot;
  models: ModelResult[];
}

export interface InvoiceInferenceResponse {
  ok: true;
  source_file: string;
  analysis_date: string | null;
  feature_version: string;
  invoice_rows: number;
  inference_revision?: string;
  customer_count: number;
  model_statuses: ModelStatusRecord[];
  customers: InferenceCustomer[];
  /** True when an identical workbook was already analysed for the same date and the saved result was reused. */
  deduplicated?: boolean;
  diagnostics: {
    feature_version: string;
    training_parity_verified: boolean;
    training_parity_scope?: string | null;
    missing_required_fields: string[];
    unavailable_features: string[];
    currency_conflicts: number;
    invalid_rows: number;
    future_rows: number;
    purchase_rows: number;
    return_rows: number;
  };
}

export interface SavedAnalysisSummary {
  id: number;
  sourceFile: string;
  analysisMode: AnalysisDateMode;
  requestedDate: string | null;
  createdAt: string;
  invoiceRows: number | null;
  customerCount: number | null;
  analysisDate: string | null;
}

export interface SavedAnalysis extends SavedAnalysisSummary {
  response: InvoiceInferenceResponse;
}

export interface PredictionHistoryEntry {
  analysisId: number;
  sourceFile: string;
  analysisMode: AnalysisDateMode;
  requestedDate: string | null;
  createdAt: string;
  analysisDate: string | null;
  /** The customer record from this saved analysis, or null when the customer was absent. */
  customer: InferenceCustomer | null;
}

export interface RiskThresholds {
  high: number;
  medium: number;
}

export interface TransformationStep {
  step: number;
  title: string;
  status: "completed" | "warning";
  detail: string;
}

export interface ColumnMappingInfo {
  targetField: string;
  sourceColumn: string;
  transformedFeature: string;
  coveragePct: number;
}

export interface DatasetMetadata {
  sourceType: "empty" | "uploaded";
  name: string;
  uploadedAt: string;
  rowCount: number;
  columnCount: number | null;
  qualityScore: number | null;
  missingValuesCount: number | null;
  duplicateIdsCount: number | null;
  outlierCount: number | null;
  columnMappings: ColumnMappingInfo[];
  transformationSteps: TransformationStep[];
  analysisDate?: string | null;
  analysisMode?: AnalysisDateMode;
  analysisRequestedDate?: string | null;
  modelStatuses?: ModelStatusRecord[];
  featureVersion?: string;
  diagnostics?: InvoiceInferenceResponse["diagnostics"];
}

export interface RetentionPlaybook {
  summary: string;
  urgency: string;
  recommendedOffer: string;
  primaryChannel: string;
  subjectLine: string;
  talkingPoints: string[];
  expectedImpact: string;
}

export interface NotificationItem {
  id: string;
  title: string;
  detail: string;
  timestamp: string;
  category: "risk" | "model" | "data";
  read: boolean;
  targetPage?: NavPage;
}

export interface AlertPreferences {
  highRiskSpikeAlert: boolean;
  batchUploadDigest: boolean;
  modelDriftNotice: boolean;
}
