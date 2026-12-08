import {
  AnalysisDateMode,
  AnalysisDateOptions,
  InvoiceInferenceResponse,
  ModelStatusRecord,
  PredictionHistoryEntry,
  SavedAnalysis,
  SavedAnalysisSummary,
} from "../types/cirp";

interface ApiError {
  ok?: false;
  error?: { code?: string; message?: string; details?: unknown[] };
}

const ANALYSIS_DATE_MODES = new Set<AnalysisDateMode>(["latest", "today", "custom"]);

function isIsoDate(value: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(value)) return false;
  const parsed = new Date(`${value}T00:00:00Z`);
  return !Number.isNaN(parsed.valueOf()) && parsed.toISOString().slice(0, 10) === value;
}

function analysisDateHeaders(options?: AnalysisDateOptions): Record<string, string> {
  const mode = options?.mode ?? "latest";
  if (!ANALYSIS_DATE_MODES.has(mode)) {
    throw new Error("Choose a valid analysis date mode.");
  }
  if (mode !== "custom") return { "x-analysis-mode": mode };

  const customDate = options?.customDate?.trim() ?? "";
  if (!isIsoDate(customDate)) {
    throw new Error("Choose a valid custom analysis date in YYYY-MM-DD format.");
  }
  return { "x-analysis-mode": mode, "x-analysis-date": customDate };
}

async function readResponse<T>(response: Response): Promise<T> {
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("The local CIRP service returned an invalid response.");
  }
  if (!response.ok) {
    const error = payload as ApiError;
    throw new Error(error?.error?.message || "The local CIRP service could not complete the request.");
  }
  return payload as T;
}

export async function getModelStatuses(): Promise<ModelStatusRecord[]> {
  const response = await fetch("/api/model-status", { headers: { accept: "application/json" } });
  const payload = await readResponse<{ ok: true; model_statuses: ModelStatusRecord[] }>(response);
  return payload.model_statuses;
}

export async function runInvoiceInference(
  file: File,
  options?: AnalysisDateOptions,
): Promise<InvoiceInferenceResponse> {
  if (!/\.xlsx?$/i.test(file.name)) {
    throw new Error("Excel files only: .xlsx or .xls.");
  }
  if (file.size <= 0) {
    throw new Error("The selected Excel file is empty.");
  }
  if (file.size > 25 * 1024 * 1024) {
    throw new Error("Excel files must be 25 MB or smaller.");
  }

  const response = await fetch("/api/model-inference", {
    method: "POST",
    headers: {
      "content-type": "application/octet-stream",
      "x-upload-name": encodeURIComponent(file.name),
      ...analysisDateHeaders(options),
    },
    body: await file.arrayBuffer(),
  });
  return readResponse<InvoiceInferenceResponse>(response);
}

export async function getLatestSavedAnalysis(): Promise<SavedAnalysis | null> {
  const response = await fetch("/api/latest-analysis", { headers: { accept: "application/json" } });
  const payload = await readResponse<{ ok: true; analysis: SavedAnalysis | null }>(response);
  return payload.analysis ?? null;
}

export async function getSavedAnalyses(): Promise<SavedAnalysisSummary[]> {
  const response = await fetch("/api/saved-analyses", { headers: { accept: "application/json" } });
  const payload = await readResponse<{ ok: true; analyses: SavedAnalysisSummary[] }>(response);
  return payload.analyses;
}

export async function getSavedAnalysis(id: number): Promise<SavedAnalysis> {
  if (!Number.isInteger(id) || id <= 0) {
    throw new Error("Choose a valid saved analysis.");
  }
  const response = await fetch(`/api/saved-analyses/${id}`, { headers: { accept: "application/json" } });
  const payload = await readResponse<{ ok: true; analysis: SavedAnalysis }>(response);
  return payload.analysis;
}

export async function getPredictionHistory(customerId: string): Promise<PredictionHistoryEntry[]> {
  const trimmed = customerId.trim();
  if (!trimmed) {
    throw new Error("Choose a customer to view prediction history.");
  }
  const response = await fetch(`/api/prediction-history/${encodeURIComponent(trimmed)}`, {
    headers: { accept: "application/json" },
  });
  const payload = await readResponse<{ ok: true; entries: PredictionHistoryEntry[] }>(response);
  return payload.entries;
}

export async function clearSavedAnalyses(): Promise<number> {
  const response = await fetch("/api/saved-analyses", {
    method: "DELETE",
    headers: { accept: "application/json" },
  });
  const payload = await readResponse<{ ok: true; deleted: number }>(response);
  return payload.deleted;
}

export async function recalculateSavedAnalysis(
  options?: AnalysisDateOptions,
): Promise<InvoiceInferenceResponse> {
  const response = await fetch("/api/recalculate-analysis", {
    method: "POST",
    headers: {
      accept: "application/json",
      ...analysisDateHeaders(options),
    },
  });
  return readResponse<InvoiceInferenceResponse>(response);
}
