import React, { useEffect } from "react";
import { AlertCircle, CalendarDays, CheckCircle2, Database, FileSpreadsheet, Loader2, RefreshCw, RotateCcw } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { PageHeader } from "../components/ui/PageHeader";
import { formatNumber } from "../utils/analytics";
import { AnalysisDateMode, SavedAnalysisSummary } from "../types/cirp";

const MODE_LABELS: Record<AnalysisDateMode, string> = {
  latest: "Latest valid date",
  today: "Today (UTC)",
  custom: "Custom date",
};

function formatCreatedAt(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.valueOf())) return value;
  return date.toLocaleString("en-US", {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  });
}

function dateLabel(item: SavedAnalysisSummary): string {
  if (item.analysisDate) return item.analysisDate;
  if (item.analysisMode === "custom" && item.requestedDate) return item.requestedDate;
  return "—";
}

export const DatabaseHistoryPage: React.FC = () => {
  const {
    savedAnalyses,
    isLoadingHistory,
    historyError,
    restoringAnalysisId,
    activeSavedAnalysisId,
    isProcessingUpload,
    refreshSavedAnalyses,
    restoreSavedAnalysis,
    clearHistoryError,
    setActivePage,
  } = useCirp();

  useEffect(() => {
    // The provider already loads history on mount; refresh when the page opens so it stays current.
    void refreshSavedAnalyses();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isRestoring = restoringAnalysisId !== null;

  return (
    <div className="space-y-6">
      <PageHeader
        title="Database History"
        subtitle="Saved invoice analyses on this device, newest first. The most recent five are kept so you can reopen one without uploading the workbook again. Restoring never re-runs the models or saves a new record."
        actions={
          <button
            onClick={() => void refreshSavedAnalyses()}
            disabled={isLoadingHistory}
            className="px-3.5 py-2 text-xs font-medium bg-white border border-slate-200 rounded-lg inline-flex items-center gap-1.5 disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoadingHistory ? "animate-spin" : ""}`} />
            Refresh
          </button>
        }
      />

      {historyError && (
        <div role="alert" className="flex items-start gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" aria-hidden="true" />
          <div className="min-w-0 flex-1">{historyError}</div>
          <button onClick={clearHistoryError} className="text-xs font-medium text-rose-700 underline">Dismiss</button>
        </div>
      )}

      {isLoadingHistory && savedAnalyses.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-xl p-10 text-center text-sm text-slate-500 inline-flex w-full items-center justify-center gap-2">
          <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
          Loading saved analyses…
        </div>
      ) : savedAnalyses.length === 0 ? (
        <div className="bg-white border border-slate-200 rounded-xl p-10 text-center">
          <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-slate-100">
            <Database className="w-5 h-5 text-slate-500" aria-hidden="true" />
          </div>
          <h2 className="mt-3 text-base font-semibold text-[#101828]">No saved analyses yet</h2>
          <p className="mx-auto mt-1 max-w-md text-sm text-slate-500">
            Upload an invoice Excel file in Data Management. Every successful analysis is saved here automatically.
          </p>
          <button
            onClick={() => setActivePage("data-management")}
            className="mt-4 px-3.5 py-2 text-xs font-medium text-white bg-[#101828] rounded-lg inline-flex items-center gap-1.5"
          >
            <FileSpreadsheet className="w-3.5 h-3.5" />
            Go to Data Management
          </button>
        </div>
      ) : (
        <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-5 py-3">
            <h2 className="text-sm font-semibold text-[#101828]">Saved analyses</h2>
            <p className="text-xs text-slate-500">
              {savedAnalyses.length} of 5 kept · newest first
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full text-left text-sm">
              <thead className="bg-[#F8FAFC] text-[11px] uppercase tracking-wide text-slate-500">
                <tr>
                  <th scope="col" className="px-4 py-2.5 font-medium">Workbook</th>
                  <th scope="col" className="px-4 py-2.5 font-medium">Analysis date</th>
                  <th scope="col" className="px-4 py-2.5 font-medium">Saved</th>
                  <th scope="col" className="px-4 py-2.5 font-medium text-right">Invoice rows</th>
                  <th scope="col" className="px-4 py-2.5 font-medium text-right">Customers</th>
                  <th scope="col" className="px-4 py-2.5 font-medium text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {savedAnalyses.map((item, index) => {
                  const isActive = item.id === activeSavedAnalysisId;
                  const isRowRestoring = item.id === restoringAnalysisId;
                  return (
                    <tr key={item.id} className={isActive ? "bg-blue-50/40" : undefined}>
                      <td className="px-4 py-3 align-top">
                        <div className="flex items-start gap-2">
                          <FileSpreadsheet className="w-4 h-4 mt-0.5 text-slate-400 shrink-0" aria-hidden="true" />
                          <div className="min-w-0">
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="font-medium text-[#101828] break-all">{item.sourceFile}</span>
                              {index === 0 && (
                                <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-slate-600">Latest</span>
                              )}
                              {isActive && (
                                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-emerald-700">
                                  <CheckCircle2 className="w-3 h-3" aria-hidden="true" /> Current
                                </span>
                              )}
                            </div>
                            <div className="mt-1 text-xs text-slate-500">
                              {MODE_LABELS[item.analysisMode]}{item.requestedDate ? ` · ${item.requestedDate}` : ""}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="px-4 py-3 align-top text-slate-700 whitespace-nowrap">
                        <span className="inline-flex items-center gap-1.5">
                          <CalendarDays className="w-3.5 h-3.5 text-slate-400" aria-hidden="true" />
                          {dateLabel(item)}
                        </span>
                      </td>
                      <td className="px-4 py-3 align-top text-slate-600 whitespace-nowrap">{formatCreatedAt(item.createdAt)}</td>
                      <td className="px-4 py-3 align-top text-right text-slate-700">{formatNumber(item.invoiceRows)}</td>
                      <td className="px-4 py-3 align-top text-right text-slate-700">{formatNumber(item.customerCount)}</td>
                      <td className="px-4 py-3 align-top text-right">
                        <button
                          onClick={() => void restoreSavedAnalysis(item.id)}
                          disabled={isRestoring || isActive || isProcessingUpload}
                          className="px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-200 bg-white inline-flex items-center gap-1.5 disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {isRowRestoring ? <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" /> : <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />}
                          {isRowRestoring ? "Restoring…" : isActive ? "Current" : "Restore"}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="border-t border-slate-100 px-5 py-3 text-xs text-slate-500">
            Restoring loads the saved result into the dashboard without re-running the models. Use Data Management to analyse a different date or upload a new workbook.
          </p>
        </section>
      )}
    </div>
  );
};
