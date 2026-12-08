import React, { useEffect, useMemo, useState } from "react";
import { AlertCircle, ArrowRight, Database, FileSpreadsheet, History, Loader2, TrendingDown, TrendingUp } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { PageHeader } from "../components/ui/PageHeader";
import { ML_MODELS } from "../data/models";
import { getPredictionHistory } from "../services/modelApi";
import { formatPercent } from "../utils/analytics";
import { buildPredictionHistoryRows, latestPredictionRow, PredictionHistoryRow } from "../utils/predictionHistory";
import { ChurnModelId, PredictionHistoryEntry, RiskLevel } from "../types/cirp";

const RISK_CLASSES: Record<RiskLevel | "Unavailable", string> = {
  High: "bg-rose-100 text-rose-700",
  Medium: "bg-amber-100 text-amber-700",
  Low: "bg-emerald-100 text-emerald-700",
  Unavailable: "bg-slate-100 text-slate-600",
};

function formatCreatedAt(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return value;
  return date.toLocaleString("en-US", { year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function changeLabel(changePts: number | null): string {
  if (changePts === null) return "—";
  const rounded = Math.round(changePts * 10) / 10;
  if (rounded === 0) return "0 pts";
  return `${rounded > 0 ? "+" : ""}${rounded.toFixed(1)} pts`;
}

const RiskPill: React.FC<{ level: RiskLevel | "Unavailable" }> = ({ level }) => (
  <span className={`inline-flex rounded-full px-2 py-0.5 text-[11px] font-semibold ${RISK_CLASSES[level]}`}>{level}</span>
);

export const PredictionHistoryTable: React.FC<{ rows: PredictionHistoryRow[]; modelName: string }> = ({ rows, modelName }) => (
  <div className="overflow-x-auto">
    <table className="min-w-full text-left text-sm">
      <thead className="bg-[#F8FAFC] text-[11px] uppercase tracking-wide text-slate-500">
        <tr>
          <th scope="col" className="px-4 py-2.5 font-medium">Analysis date</th>
          <th scope="col" className="px-4 py-2.5 font-medium">Workbook</th>
          <th scope="col" className="px-4 py-2.5 font-medium text-right">{modelName}</th>
          <th scope="col" className="px-4 py-2.5 font-medium">Risk</th>
          <th scope="col" className="px-4 py-2.5 font-medium text-right">Change</th>
          <th scope="col" className="px-4 py-2.5 font-medium text-right">P(alive)</th>
          <th scope="col" className="px-4 py-2.5 font-medium">Saved</th>
          <th scope="col" className="px-4 py-2.5 font-medium">Notes</th>
        </tr>
      </thead>
      <tbody className="divide-y divide-slate-100">
        {rows.map((row) => (
          <tr key={row.analysisId} className={row.present ? undefined : "bg-slate-50/60"}>
            <td className="px-4 py-3 align-top text-slate-700 whitespace-nowrap">
              {row.analysisDate ?? (row.analysisMode === "custom" ? row.requestedDate : null) ?? "—"}
            </td>
            <td className="px-4 py-3 align-top text-slate-700">
              <span className="inline-flex items-start gap-1.5">
                <FileSpreadsheet className="w-3.5 h-3.5 mt-0.5 text-slate-400 shrink-0" aria-hidden="true" />
                <span className="break-all">{row.sourceFile}</span>
              </span>
            </td>
            <td className="px-4 py-3 align-top text-right font-medium text-[#101828] whitespace-nowrap">
              {formatPercent(row.probability, 1)}
            </td>
            <td className="px-4 py-3 align-top"><RiskPill level={row.riskLevel} /></td>
            <td className="px-4 py-3 align-top text-right whitespace-nowrap">
              {row.changePts === null ? (
                <span className="text-slate-400">—</span>
              ) : (
                <span className={`inline-flex items-center gap-1 font-medium ${row.changePts > 0 ? "text-rose-600" : row.changePts < 0 ? "text-emerald-600" : "text-slate-500"}`}>
                  {row.changePts > 0 ? <TrendingUp className="w-3.5 h-3.5" aria-hidden="true" /> : row.changePts < 0 ? <TrendingDown className="w-3.5 h-3.5" aria-hidden="true" /> : null}
                  {changeLabel(row.changePts)}
                </span>
              )}
            </td>
            <td className="px-4 py-3 align-top text-right text-slate-700 whitespace-nowrap">{formatPercent(row.pAlive, 1)}</td>
            <td className="px-4 py-3 align-top text-slate-500 whitespace-nowrap">{formatCreatedAt(row.createdAt)}</td>
            <td className="px-4 py-3 align-top text-xs text-slate-500 max-w-[220px]">
              {!row.present
                ? "Customer not in this analysis"
                : row.status === "missing"
                  ? "Classifier not in this analysis"
                  : row.error
                    ? row.error
                    : row.status === "available"
                      ? "—"
                      : "Unavailable for this customer"}
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  </div>
);

export const PredictionHistoryPage: React.FC = () => {
  const { scoredCustomers, selectedCustomerId, activeModelId, riskThresholds, savedAnalyses, isLoadingHistory, setActivePage } = useCirp();
  const defaultCustomerId = selectedCustomerId ?? scoredCustomers[0]?.customerId ?? "";
  const [customerIdInput, setCustomerIdInput] = useState(defaultCustomerId);
  const [lookupId, setLookupId] = useState(defaultCustomerId);
  const [modelId, setModelId] = useState<ChurnModelId>(activeModelId);
  const [entries, setEntries] = useState<PredictionHistoryEntry[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!lookupId) {
      setEntries([]);
      setError(null);
      return;
    }
    let ignore = false;
    setIsLoading(true);
    setError(null);
    getPredictionHistory(lookupId)
      .then((rows) => {
        if (!ignore) setEntries(rows);
      })
      .catch((err: unknown) => {
        if (!ignore) {
          setEntries([]);
          setError(err instanceof Error ? err.message : "Unable to read the prediction history.");
        }
      })
      .finally(() => {
        if (!ignore) setIsLoading(false);
      });
    return () => { ignore = true; };
  }, [lookupId, savedAnalyses.length]);

  const rows = useMemo(
    () => buildPredictionHistoryRows(entries, modelId, riskThresholds),
    [entries, modelId, riskThresholds],
  );
  const latest = latestPredictionRow(rows);
  const presentCount = rows.filter((row) => row.present).length;
  const selectedModel = ML_MODELS[modelId];

  const submitLookup = (event: React.FormEvent) => {
    event.preventDefault();
    const trimmed = customerIdInput.trim();
    if (!trimmed) {
      setError("Choose a customer to view prediction history.");
      return;
    }
    setLookupId(trimmed);
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Prediction History"
        subtitle="How one customer's churn prediction changed across the saved analyses on this device. Values come from saved results only; restoring or viewing history never re-runs the models."
      />

      {savedAnalyses.length === 0 && !isLoadingHistory ? (
        <div className="bg-white border border-slate-200 rounded-xl p-10 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-slate-100">
            <Database className="w-5 h-5 text-slate-500" aria-hidden="true" />
          </div>
          <h2 className="mt-3 text-base font-semibold text-[#101828]">No prediction history yet</h2>
          <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
            Upload an invoice Excel file in Data Management. Each saved analysis adds one point of prediction history for its customers.
          </p>
          <button
            onClick={() => setActivePage("data-management")}
            className="mt-4 px-3.5 py-2 text-xs font-medium text-white bg-[#101828] rounded-lg inline-flex items-center gap-1.5"
          >
            <ArrowRight className="w-3.5 h-3.5" />
            Go to Data Management
          </button>
        </div>
      ) : (
        <>
          <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
            <form onSubmit={submitLookup} className="flex flex-col gap-3 sm:flex-row sm:items-end">
              <div className="min-w-0 flex-1">
                <label htmlFor="prediction-history-customer" className="block text-xs font-semibold text-[#101828]">Customer ID</label>
                <input
                  id="prediction-history-customer"
                  list="prediction-history-customers"
                  value={customerIdInput}
                  onChange={(event) => setCustomerIdInput(event.target.value)}
                  placeholder="e.g. 00127"
                  className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-sm"
                />
                <datalist id="prediction-history-customers">
                  {scoredCustomers.slice(0, 500).map((customer) => (
                    <option key={customer.customerId} value={customer.customerId} />
                  ))}
                </datalist>
              </div>
              <button
                type="submit"
                disabled={isLoading}
                className="px-3.5 py-2 text-xs font-medium text-white bg-[#101828] rounded-lg inline-flex items-center justify-center gap-1.5 disabled:opacity-50"
              >
                {isLoading ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <History className="w-3.5 h-3.5" aria-hidden="true" />}
                View history
              </button>
            </form>
            <div>
              <p className="text-xs font-semibold text-[#101828]">Churn classifier</p>
              <div className="mt-1.5 flex flex-wrap gap-2">
                {(["random_forest", "deep_learning_ftt"] as ChurnModelId[]).map((id) => (
                  <button
                    key={id}
                    type="button"
                    aria-pressed={modelId === id}
                    onClick={() => setModelId(id)}
                    className={`px-3 py-1.5 text-xs font-medium rounded-lg border inline-flex items-center gap-1.5 ${
                      modelId === id ? "border-[#2563EB] bg-blue-50 text-[#2563EB]" : "border-slate-200 bg-white text-slate-600"
                    }`}
                  >
                    {ML_MODELS[id].name}
                  </button>
                ))}
              </div>
            </div>
          </section>

          {error && (
            <div role="alert" className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
              <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" aria-hidden="true" />
              <div className="min-w-0 flex-1">{error}</div>
            </div>
          )}

          {isLoading && entries.length === 0 ? (
            <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500 inline-flex w-full items-center justify-center gap-2">
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              Loading prediction history…
            </div>
          ) : rows.length === 0 && !error ? (
            <div className="bg-white border border-slate-200 rounded-xl p-10 text-center">
              <h2 className="text-base font-semibold text-[#101828]">{lookupId ? "No saved predictions for this customer" : "Choose a customer"}</h2>
              <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
                {lookupId
                  ? `None of the saved analyses include customer ${lookupId}. Check the ID or upload a workbook that contains this customer.`
                  : "Enter a customer ID from a saved analysis, or pick one of the customers in the current invoice file."}
              </p>
            </div>
          ) : rows.length > 0 ? (
            <>
              <section className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="bg-white border border-slate-200 rounded-xl p-4">
                  <p className="text-xs text-slate-500">Latest {selectedModel.shortName} probability</p>
                  <div className="mt-1 flex items-center gap-2">
                    <p className="text-2xl font-bold text-[#101828]">{formatPercent(latest?.probability ?? null, 1)}</p>
                    {latest && <RiskPill level={latest.riskLevel} />}
                  </div>
                  <p className="mt-1 text-xs text-slate-500">{latest ? `Analysis date ${latest.analysisDate ?? "—"}` : "No classified prediction saved"}</p>
                </div>
                <div className="bg-white border border-slate-200 rounded-xl p-4">
                  <p className="text-xs text-slate-500">Change vs previous analysis</p>
                  <p className={`mt-1 text-2xl font-bold ${latest?.changePts && latest.changePts > 0 ? "text-rose-600" : latest?.changePts && latest.changePts < 0 ? "text-emerald-600" : "text-[#101828]"}`}>
                    {changeLabel(latest?.changePts ?? null)}
                  </p>
                  <p className="mt-1 text-xs text-slate-500">Positive means higher predicted churn risk.</p>
                </div>
                <div className="bg-white border border-slate-200 rounded-xl p-4">
                  <p className="text-xs text-slate-500">Saved analyses with this customer</p>
                  <p className="mt-1 text-2xl font-bold text-[#101828]">{presentCount} of {rows.length}</p>
                  <p className="mt-1 text-xs text-slate-500">The newest five analyses are kept.</p>
                </div>
              </section>

              <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3">
                  <h2 className="text-sm font-semibold text-[#101828]">History for customer {lookupId}</h2>
                  <p className="text-xs text-slate-500">{selectedModel.name} · newest first</p>
                </div>
                <PredictionHistoryTable rows={rows} modelName={selectedModel.shortName} />
                <p className="border-t border-slate-100 px-5 py-3 text-xs text-slate-500">
                  Risk levels use the current thresholds (high ≥ {riskThresholds.high}%, medium ≥ {riskThresholds.medium}%). BG/NBD P(alive) is shown for context and is not a churn score.
                </p>
              </section>
            </>
          ) : null}
        </>
      )}
    </div>
  );
};
