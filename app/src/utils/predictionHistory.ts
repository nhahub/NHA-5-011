import {
  ChurnModelId,
  PredictionHistoryEntry,
  RiskLevel,
  RiskThresholds,
} from "../types/cirp";
import { riskLevelFor } from "./modelResults";

export interface PredictionHistoryRow extends PredictionHistoryEntry {
  present: boolean;
  /** Churn probability from the selected classifier, or null when unavailable. */
  probability: number | null;
  riskLevel: RiskLevel | "Unavailable";
  status: "available" | "unavailable" | "error" | "missing";
  error: string | null;
  /** BG/NBD P(alive) for the same saved analysis, when available. */
  pAlive: number | null;
  /** Change from the previous older saved analysis, in percentage points. */
  changePts: number | null;
}

function finiteOrNull(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function buildPredictionHistoryRows(
  entries: PredictionHistoryEntry[],
  modelId: ChurnModelId,
  thresholds: RiskThresholds,
): PredictionHistoryRow[] {
  // Entries arrive newest first. Walk oldest -> newest to compute the change versus
  // the previous run that actually had a probability for this classifier.
  let previousProbability: number | null = null;
  const changes = new Map<number, number | null>();

  for (let index = entries.length - 1; index >= 0; index -= 1) {
    const entry = entries[index];
    const result = entry.customer?.models.find((model) => model.model_id === modelId);
    const probability = result?.status === "available" && "churn_probability" in result
      ? finiteOrNull(result.churn_probability)
      : null;
    if (probability === null) {
      changes.set(entry.analysisId, null);
      continue;
    }
    changes.set(entry.analysisId, previousProbability === null ? null : (probability - previousProbability) * 100);
    previousProbability = probability;
  }

  return entries.map((entry) => {
    const result = entry.customer?.models.find((model) => model.model_id === modelId);
    const probability = result?.status === "available" && "churn_probability" in result
      ? finiteOrNull(result.churn_probability)
      : null;
    const bgnbd = entry.customer?.models.find((model) => model.model_id === "bgnbd_improved");
    return {
      ...entry,
      present: entry.customer !== null,
      probability,
      riskLevel: riskLevelFor(probability, thresholds),
      status: result ? result.status : "missing",
      error: result?.error ?? null,
      pAlive: bgnbd?.model_id === "bgnbd_improved" && bgnbd.status === "available"
        ? finiteOrNull(bgnbd.p_alive)
        : null,
      changePts: changes.get(entry.analysisId) ?? null,
    };
  });
}

export function latestPredictionRow(rows: PredictionHistoryRow[]): PredictionHistoryRow | null {
  return rows.find((row) => row.probability !== null) ?? null;
}
