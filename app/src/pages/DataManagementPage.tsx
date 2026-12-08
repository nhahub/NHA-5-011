import React, { useEffect, useRef, useState } from "react";
import { AlertCircle, CalendarDays, Download, RefreshCw, RotateCcw, Upload } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { AnalysisDateMode } from "../types/cirp";
import { FEATURE_LABELS, MODEL_LIST } from "../data/models";
import { downloadInvoiceTemplate } from "../utils/invoiceTemplate";
import { formatNumber } from "../utils/analytics";
import { KpiStatCard } from "../components/ui/KpiStatCard";
import { PageHeader } from "../components/ui/PageHeader";

export const DataManagementPage: React.FC = () => {
  const { datasetMeta, inferenceResponse, scoredCustomers, uploadDatasetFile, recalculateAnalysis, clearDataset, isProcessingUpload, isRecalculating, uploadError, clearUploadError } = useCirp();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragActive, setDragActive] = useState(false);
  const [analysisMode, setAnalysisMode] = useState<AnalysisDateMode>(datasetMeta.analysisMode ?? "latest");
  const [customDate, setCustomDate] = useState(datasetMeta.analysisMode === "custom" ? datasetMeta.analysisRequestedDate ?? "" : "");

  useEffect(() => {
    if (datasetMeta.sourceType !== "uploaded" || !datasetMeta.analysisMode) return;
    setAnalysisMode(datasetMeta.analysisMode);
    if (datasetMeta.analysisMode === "custom") {
      setCustomDate(datasetMeta.analysisRequestedDate ?? "");
    }
  }, [datasetMeta.sourceType, datasetMeta.analysisMode, datasetMeta.analysisRequestedDate]);

  const analysisDateOptions = { mode: analysisMode, customDate };
  const isBusy = isProcessingUpload || isRecalculating;
  const analysisSubtext = analysisMode === "latest"
    ? "Latest valid invoice date; no wall-clock recency"
    : analysisMode === "today"
      ? "Today (UTC); later invoice rows excluded"
      : customDate
        ? `Custom date ${customDate}; later invoice rows excluded`
        : "Custom date; choose a valid date before upload";
  const previewRows = inferenceResponse?.customers.slice(0, 12) ?? [];
  const featureKeys = Object.keys(FEATURE_LABELS) as Array<keyof typeof FEATURE_LABELS>;

  return (
    <div className="space-y-6">
      <PageHeader title="Data Management" subtitle="Upload invoice-level Excel to run the four existing models locally. The latest workbook and results are saved on this device so they reappear when you reopen the app. No training or user-uploaded model files."
        actions={<>
          <button onClick={downloadInvoiceTemplate} className="px-3.5 py-2 text-xs font-medium bg-white border border-slate-200 rounded-lg inline-flex items-center gap-1.5"><Download className="w-3.5 h-3.5" />Invoice Excel Template</button>
          {inferenceResponse && <button onClick={clearDataset} disabled={isBusy} className="px-3.5 py-2 text-xs font-medium text-white bg-[#101828] rounded-lg inline-flex items-center gap-1.5 disabled:opacity-50"><RotateCcw className="w-3.5 h-3.5" />Clear Data / Start Over</button>}
        </>} />
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">Upload Invoice Excel</h2>
          <p className="text-xs text-slate-500 mt-1 mb-4">One row per invoice line; first sheet only. Up to 25 MB and 25,000 rows. Replace template example rows with your actual invoices.</p>
          <div className="mb-4 rounded-lg border border-slate-200 bg-[#F8FAFC] p-3">
            <div className="flex items-center gap-2">
              <CalendarDays className="w-4 h-4 text-[#2563EB]" aria-hidden="true" />
              <label htmlFor="analysis-date-mode" className="text-xs font-semibold text-[#101828]">Analysis date</label>
            </div>
            <select
              id="analysis-date-mode"
              aria-label="Analysis date mode"
              value={analysisMode}
              disabled={isBusy}
              onChange={event => setAnalysisMode(event.target.value as AnalysisDateMode)}
              className="mt-2 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs"
            >
              <option value="latest">Latest valid invoice date (current behaviour)</option>
              <option value="today">Today (UTC)</option>
              <option value="custom">Custom date</option>
            </select>
            <div className="mt-2">
              <label htmlFor="custom-analysis-date" className="block text-[11px] text-slate-600">Custom date</label>
              <input
                id="custom-analysis-date"
                aria-label="Custom analysis date"
                type="date"
                value={customDate}
                disabled={analysisMode !== "custom" || isProcessingUpload}
                onChange={event => setCustomDate(event.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-200 bg-white px-2.5 py-2 text-xs disabled:bg-slate-100"
              />
              <p className="mt-1 text-[11px] text-slate-500">Sets the snapshot date for recency and 30/60/90-day windows.</p>
            </div>
            <button
              type="button"
              onClick={() => void recalculateAnalysis(analysisDateOptions)}
              disabled={!inferenceResponse || isBusy || (analysisMode === "custom" && !customDate)}
              className="mt-3 w-full px-3 py-2 text-xs font-medium text-[#101828] bg-white border border-slate-300 rounded-lg inline-flex items-center justify-center gap-1.5 hover:bg-slate-50 disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isRecalculating ? "animate-spin" : ""}`} />
              <span>{isRecalculating ? "Recalculating saved workbook…" : "Recalculate saved workbook with selected date"}</span>
            </button>
            <p className="mt-2 text-[11px] text-slate-500 leading-relaxed">
              Re-runs the saved workbook with the selected date without uploading it again. Each upload is one complete dataset; a different workbook replaces the current analysis and customers are not merged across files. The same workbook and date reuse the saved result only when its inference revision is current; older revisions are recalculated.
            </p>
          </div>
          <input ref={fileInputRef} type="file" accept=".xlsx,.xls" aria-label="Invoice Excel file" disabled={isBusy} className="hidden" onChange={event => {
            const file = event.target.files?.[0];
            if (file) void uploadDatasetFile(file, analysisDateOptions);
            event.target.value = "";
          }} />
          <div onDragOver={event => { event.preventDefault(); if (!isBusy) setDragActive(true); }} onDragLeave={() => setDragActive(false)}
            onDrop={event => { event.preventDefault(); setDragActive(false); const file = event.dataTransfer.files[0]; if (file && !isBusy) void uploadDatasetFile(file, analysisDateOptions); }}
            className={`border-2 border-dashed rounded-xl p-7 text-center ${dragActive ? "border-[#2563EB] bg-blue-50/40" : "border-slate-300 bg-[#F8FAFC]"}`}>
            <Upload className="w-7 h-7 text-[#2563EB] mx-auto mb-3" />
            <p role="status" className="text-sm font-semibold text-[#101828]">{isProcessingUpload ? "Running the four model artifacts…" : "Drop an .xlsx or .xls invoice file here"}</p>
            <p className="mt-2 text-xs text-slate-500 leading-relaxed">Invoice, Customer ID, InvoiceDate, Quantity, Price, StockCode; Country is optional. Alternate supported headers include InvoiceNo, CustomerID, and UnitPrice.</p>
            <button disabled={isBusy} onClick={() => fileInputRef.current?.click()} className="mt-4 px-4 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg disabled:opacity-60">Select File from Computer</button>
          </div>
          {uploadError && <div role="alert" className="mt-3 p-3 rounded-lg border border-red-200 bg-red-50 text-xs text-red-700 flex gap-2"><AlertCircle className="w-4 h-4 shrink-0" /><span className="flex-1">{uploadError}</span><button onClick={clearUploadError} className="underline">Dismiss</button></div>}
          <p className="mt-4 text-xs text-slate-500">Current source: <strong>{datasetMeta.name}</strong></p>
          {datasetMeta.sourceType === "uploaded" && <p className="mt-1 text-[11px] text-slate-400">Saved locally{datasetMeta.uploadedAt ? ` at ${datasetMeta.uploadedAt}` : ""}. Use Clear Data / Start Over to remove the saved workbook and results.</p>}
        </div>
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">Feature & Model Pipeline</h2>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 mt-4">{datasetMeta.transformationSteps.map(step => <div key={step.step} className="p-3.5 rounded-lg border border-slate-200 bg-[#F8FAFC]">
            <h3 className="text-xs font-semibold text-[#101828]">{step.step}. {step.title}</h3><p className="mt-1 text-xs text-slate-600">{step.detail}</p>
          </div>)}</div>
          <div className="mt-4 divide-y divide-slate-100 text-xs">{MODEL_LIST.map(model => <div key={model.id} className="py-3 flex justify-between gap-4"><strong>{model.name}</strong><span className="text-slate-600">{model.role === "classifier" ? "22 features → churn probability" : model.role === "segmentation" ? "9 features → customer segment" : "frequency / recency / tenure → repeat purchase"}</span></div>)}</div>
          <p className="mt-3 text-xs text-slate-600 leading-relaxed">Missing required features are not invented. {inferenceResponse
            ? <>Feature pipeline: {inferenceResponse.feature_version}. {inferenceResponse.diagnostics.training_parity_verified
              ? "Reference-pipeline parity is verified on the preserved training snapshots, not on individual uploads. See Model Insights for the verification scope."
              : "Training parity is not verified for this saved analysis. Recalculate to use the current pipeline."}</>
            : "Upload or restore an analysis to view its feature-pipeline verification status."}</p>
        </div>
      </section>
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <KpiStatCard label="Accepted Invoice Lines" value={formatNumber(datasetMeta.rowCount)} subtext="Validated before inference" />
        <KpiStatCard label="Purchase Customers" value={formatNumber(scoredCustomers.length)} subtext="Customer IDs preserved from the workbook" />
        <KpiStatCard label="Model Artifacts" value={formatNumber(MODEL_LIST.length)} subtext="2 classifiers · 1 segmenter · 1 repeat-purchase model" />
        <KpiStatCard label="Analysis As Of" value={inferenceResponse?.analysis_date?.slice(0, 10) ?? "—"} subtext={analysisSubtext} />
      </section>
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200"><h2 className="text-base font-semibold text-[#101828]">Customer Feature Preview (22)</h2><p className="text-xs text-slate-500 mt-1">First {previewRows.length} customer snapshots. Numeric gaps stay blank (—); Country shows <code>none</code> when absent. Monetary values use source units.</p></div>
        <div className="overflow-x-auto"><table className="w-full text-left text-xs">
          <thead className="bg-[#F8FAFC] text-slate-600"><tr><th className="px-4 py-3 whitespace-nowrap">Customer ID</th>{featureKeys.map(key => <th key={key} className="px-4 py-3 text-right whitespace-nowrap">{key}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-100 font-mono-tabular">{previewRows.length ? previewRows.map(row => <tr key={row.customer_id}><td className="px-4 py-3 font-semibold">{row.customer_id}</td>{featureKeys.map(key => {
            const value = row.features[key];
            return <td key={key} className="px-4 py-3 text-right whitespace-nowrap">{typeof value === "string" ? value : formatNumber(value, 2)}</td>;
          })}</tr>) : <tr><td className="px-4 py-10 text-center text-slate-500" colSpan={23}>Upload invoice Excel to prepare real model features.</td></tr>}</tbody>
        </table></div>
      </section>
    </div>
  );
};
