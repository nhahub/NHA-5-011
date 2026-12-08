import {
  ChurnModelId,
  EngineeredFeatures,
  InvoiceInferenceResponse,
  ModelResult,
  RiskLevel,
  RiskThresholds,
  ScoredCustomer,
} from "../types/cirp";

function finiteOrNull(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function riskLevelFor(probability: number | null, thresholds: RiskThresholds): RiskLevel | "Unavailable" {
  if (probability === null) return "Unavailable";
  const pct = probability * 100;
  if (pct >= thresholds.high) return "High";
  if (pct >= thresholds.medium) return "Medium";
  return "Low";
}

function featureSnapshot(features: InvoiceInferenceResponse["customers"][number]["features"]): EngineeredFeatures {
  return {
    recencyDays: finiteOrNull(features.recency),
    frequencyCount: finiteOrNull(features.frequency),
    monetaryTotal: finiteOrNull(features.monetary),
    avgOrderValue: finiteOrNull(features.avg_order_value),
    avgDaysBetweenOrders: finiteOrNull(features.avg_days_between_orders),
    returnRate: finiteOrNull(features.return_rate),
    tenureDays: finiteOrNull(features.tenure),
    uniqueProducts: finiteOrNull(features.n_unique_products),
    ordersLast90Days: finiteOrNull(features.orders_last_90d),
    spendTrend: finiteOrNull(features.spend_trend),
    frequencyTrend: finiteOrNull(features.frequency_trend),
    weekendShare: finiteOrNull(features.weekend_share),
    discountRatio: null,
    ticketVelocity: null,
  };
}

function primaryProbability(result: ModelResult | undefined): number | null {
  if (!result || (result.model_id !== "random_forest" && result.model_id !== "deep_learning_ftt")) return null;
  if (result.status !== "available") return null;
  return finiteOrNull(result.churn_probability);
}

export function mapInferenceCustomers(
  response: InvoiceInferenceResponse,
  primaryModelId: ChurnModelId,
  thresholds: RiskThresholds,
): ScoredCustomer[] {
  return response.customers.map((customer) => {
    const primary = customer.models.find((result) => result.model_id === primaryModelId);
    const churnProbability = primaryProbability(primary);
    const kmeans = customer.models.find((result) => result.model_id === "kmeans");
    const segment = kmeans?.model_id === "kmeans" && kmeans.status === "available"
      ? kmeans.cluster_name || "Unnamed segment"
      : "Unavailable";

    return {
      customerId: customer.customer_id,
      features: featureSnapshot(customer.features),
      modelResults: customer.models,
      churnProbability,
      riskLevel: riskLevelFor(churnProbability, thresholds),
      segment,
      estimatedClv: null,
      rfmScore: null,
      topDrivers: [],
      behavioralInsights: [],
    };
  });
}
