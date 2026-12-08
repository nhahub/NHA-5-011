import React, { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ChevronRight,
  Loader2,
  Mail,
  Sparkles,
  AlertCircle,
} from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { RetentionPlaybook } from "../types/cirp";
import { PageHeader } from "../components/ui/PageHeader";
import { RiskBadge } from "../components/ui/RiskBadge";
import { MODEL_LIST } from "../data/models";
import { formatNumber, formatPercent } from "../utils/analytics";

export const CustomerDetailsPage: React.FC = () => {
  const {
    scoredCustomers,
    selectedCustomerId,
    setActivePage,
    activeModel,
    datasetMeta,
    inferenceResponse,
  } = useCirp();

  const customer = scoredCustomers.find((c) => c.customerId === selectedCustomerId);

  const [playbook, setPlaybook] = useState<RetentionPlaybook | null>(null);
  const [isGenerating, setIsGenerating] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);
  const requestId = useRef(0);
  useEffect(() => {
    requestId.current++;
    setPlaybook(null);
    setAiError(null);
    setIsGenerating(false);
    return () => { requestId.current++; };
  }, [selectedCustomerId, activeModel.id, inferenceResponse]);

  if (!customer) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-8 text-center">
        <p className="text-sm text-slate-600">No customer record selected.</p>
        <button
          type="button"
          onClick={() => setActivePage("customers")}
          className="mt-4 px-4 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg"
        >
          Back to Customer Explorer
        </button>
      </div>
    );
  }

  const handleGeneratePlaybook = async () => {
    if (customer.churnProbability === null) return;
    const request = ++requestId.current;
    setIsGenerating(true);
    setAiError(null);
    try {
      const response = await fetch("/api/retention-playbook", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customer: {
            customerId: customer.customerId,
            segment: customer.segment,
            churnProbability: customer.churnProbability,
            riskLevel: customer.riskLevel,
            recencyDays: customer.features.recencyDays,
            frequencyCount: customer.features.frequencyCount,
            monetaryTotal: customer.features.monetaryTotal,
            avgOrderValue: customer.features.avgOrderValue,
            returnRate: customer.features.returnRate,
          },
          activeModelName: activeModel.name,
          datasetSource: datasetMeta.name,
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Unable to generate AI retention playbook.");
      }
      if (requestId.current === request) setPlaybook(data.playbook as RetentionPlaybook);
    } catch (err: unknown) {
      if (requestId.current === request) setAiError(err instanceof Error ? err.message : "Failed to reach AI retention service.");
    } finally {
      if (requestId.current === request) setIsGenerating(false);
    }
  };

  const probPct = formatPercent(customer.churnProbability);
  const primaryResult = customer.modelResults.find(result => result.model_id === activeModel.id);
  const primary = primaryResult && "churn_probability" in primaryResult ? primaryResult : undefined;

  return (
    <div className="space-y-6">
      <PageHeader
        title={customer.name ? `${customer.name} (${customer.customerId})` : `Customer ${customer.customerId}`}
        subtitle={`${customer.segment} · Invoice snapshot: ${datasetMeta.analysisDate?.slice(0, 10) ?? "Not loaded"}`}
        breadcrumb={
          <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-xs text-slate-500">
            <button
              type="button"
              onClick={() => setActivePage("customers")}
              className="hover:text-[#101828] font-medium inline-flex items-center gap-1"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              <span>Customer Explorer</span>
            </button>
            <ChevronRight className="w-3.5 h-3.5 text-slate-400" />
            <span className="font-mono-tabular font-semibold text-[#101828]">
              {customer.customerId}
            </span>
          </nav>
        }
        actions={
          <button
            type="button"
            onClick={() => setActivePage("customers")}
            className="px-3.5 py-2 text-xs font-medium text-[#101828] bg-white border border-slate-200 rounded-lg hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            Back to List
          </button>
        }
      />

      {/* Top Risk & RFM Summary Grid */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium text-slate-500">Predicted Churn Risk</span>
              <RiskBadge level={customer.riskLevel} />
            </div>
            <div className="mt-3 text-4xl font-bold tracking-tight text-[#101828] font-mono-tabular">
              {probPct}
            </div>
            <div className="mt-3 h-2 bg-slate-100 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full ${
                  customer.riskLevel === "High"
                    ? "bg-[#DC2626]"
                    : customer.riskLevel === "Medium"
                    ? "bg-[#F59E0B]"
                    : "bg-[#16A34A]"
                }`}
                style={{ width: `${Math.min(100, (customer.churnProbability ?? 0) * 100)}%` }}
              />
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-100 space-y-2 text-xs">
            <div className="flex justify-between">
              <span className="text-slate-500">Assigned Segment</span>
              <span className="font-semibold text-[#101828]">{customer.segment}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Artifact Churn Decision</span>
              <span className="font-mono-tabular font-semibold text-[#101828]">
                {primary?.churn_prediction === 1 ? "Churn" : primary?.churn_prediction === 0 ? "Not churn" : "Unavailable"}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Prediction Horizon</span>
              <span className="font-mono-tabular font-semibold text-[#101828]">
                {primary?.horizon_days ? `${formatNumber(primary.horizon_days)} days` : "—"}
              </span>
            </div>
          </div>
        </div>

        {/* 8 Engineered Feature Readout */}
        <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">
            Engineered RFM & Behavioral Features
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Selected invoice-derived features. The classifiers use 22 features; the full snapshot is available in Data Management. Monetary values use source units.
          </p>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-2 border-t border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Recency</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.recencyDays, 1)}d
              </div>
              <div className="text-[11px] text-slate-400">Since last purchase</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Frequency</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.frequencyCount)}
              </div>
              <div className="text-[11px] text-slate-400">Distinct purchase invoices</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Monetary Total</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.monetaryTotal, 2)}
              </div>
              <div className="text-[11px] text-slate-400">Cumulative spend</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Avg Order Value</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.avgOrderValue, 2)}
              </div>
              <div className="text-[11px] text-slate-400">Per order basket</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Tenure (days)</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.tenureDays, 1)}
              </div>
              <div className="text-[11px] text-slate-400">
                Since first observed purchase
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Order Cadence</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.avgDaysBetweenOrders, 1)}d
              </div>
              <div className="text-[11px] text-slate-400">Avg days between</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Return Rate</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatPercent(customer.features.returnRate)}
              </div>
              <div className="text-[11px] text-slate-400">Returned / purchased + returned units</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Unique Products</div>
              <div className="mt-1 text-lg font-bold text-[#101828] font-mono-tabular">
                {formatNumber(customer.features.uniqueProducts)}
              </div>
              <div className="text-[11px] text-slate-400">Observed product IDs</div>
            </div>
          </div>
        </div>
      </section>

      {/* Model Attribution & Retention Playbook */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Individual Model Feature Drivers */}
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">
            Four-Model Results
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Separate model roles; no fabricated feature contributions or CLV
          </p>

          <div className="space-y-3.5">
            {MODEL_LIST.map(model => {
              const result = customer.modelResults.find(row => row.model_id === model.id);
              return <div key={model.id} className="border-b border-slate-100 pb-3 text-xs space-y-1">
                <div className="flex justify-between gap-2"><strong>{model.name}</strong><span>{result?.status ?? "Unavailable"}</span></div>
                {result?.status === "available" && ("churn_probability" in result
                  ? <p>{formatPercent(result.churn_probability)}</p>
                  : "cluster_name" in result
                    ? <p>{result.cluster_name ?? `Cluster ${result.cluster}`}</p>
                    : <div className="space-y-0.5">
                      <p>P(alive): {formatPercent(result.p_alive)}</p>
                      <p>
                        Expected purchases · 30d {formatNumber(result.expected_purchases_by_horizon?.["30"], 2)}
                        {" · "}60d {formatNumber(result.expected_purchases_by_horizon?.["60"], 2)}
                        {" · "}90d {formatNumber(result.expected_purchases_by_horizon?.["90"], 2)}
                      </p>
                      <p className="text-[11px] text-slate-500">No-purchase probability (90d): {formatPercent(result.bgnbd_no_purchase_probability)}</p>
                    </div>)}
                {result?.error && <p className="text-red-700">{result.error}</p>}
              </div>;
            })}
          </div>
        </div>

        {/* Retention Playbook Panel (Deterministic + Optional Gemini AI) */}
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-100">
              <div>
                <h2 className="text-base font-semibold text-[#101828]">
                  Retention Action & AI Playbook
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Optional: clicking Generate sends this customer's selected metrics to Gemini. No invoice file is sent.
                </p>
              </div>
              <button
                type="button"
                onClick={handleGeneratePlaybook}
                disabled={isGenerating || customer.churnProbability === null}
                className="px-4 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg hover:bg-blue-700 disabled:opacity-60 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0"
              >
                {isGenerating ? (
                  <>
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    <span>Generating Playbook...</span>
                  </>
                ) : (
                  <>
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>{playbook ? "Regenerate AI Playbook" : "Generate AI Playbook"}</span>
                  </>
                )}
              </button>
            </div>

            {aiError && (
              <div className="mt-4 p-3.5 rounded-lg border border-red-200 bg-red-50/70 text-xs text-[#DC2626] flex items-start gap-2">
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                <span>{aiError}</span>
              </div>
            )}

            {!playbook && !isGenerating && (
              <div className="py-8 text-center">
                <Mail className="w-8 h-8 text-slate-300 mx-auto mb-2.5" />
                <div className="text-sm font-medium text-[#101828]">
                  Ready to Build Personalized Retention Strategy
                </div>
                <p className="mt-1 text-xs text-slate-500 max-w-md mx-auto leading-relaxed">
                  Uses observed invoice metrics and the {activeModel.shortName} result, including its input limitations. Missing discount, support, and attribution data are not invented.
                </p>
              </div>
            )}

            {playbook && (
              <div className="mt-4 space-y-4">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pb-4 border-b border-slate-100">
                  <div>
                    <div className="text-[11px] text-slate-500">Action Urgency</div>
                    <div className="mt-0.5 text-sm font-semibold text-[#101828]">
                      {playbook.urgency}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Primary Outreach Channel</div>
                    <div className="mt-0.5 text-sm font-semibold text-[#101828]">
                      {playbook.primaryChannel}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="text-xs font-semibold text-[#101828]">Diagnosis</div>
                  <p className="mt-1 text-xs text-slate-600 leading-relaxed">{playbook.summary}</p>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div className="p-3.5 bg-[#F8FAFC] border border-slate-200 rounded-lg">
                    <div className="text-[11px] font-medium text-slate-500">Recommended Offer</div>
                    <div className="mt-1 text-xs font-semibold text-[#101828]">
                      {playbook.recommendedOffer}
                    </div>
                  </div>
                  <div className="p-3.5 bg-[#F8FAFC] border border-slate-200 rounded-lg">
                    <div className="text-[11px] font-medium text-slate-500">Expected Impact</div>
                    <div className="mt-1 text-xs font-semibold text-[#16A34A]">
                      {playbook.expectedImpact}
                    </div>
                  </div>
                </div>

                <div>
                  <div className="text-xs font-semibold text-[#101828]">Suggested Subject Line</div>
                  <div className="mt-1 px-3 py-2 bg-[#F8FAFC] border border-slate-200 rounded-lg text-xs font-medium text-[#101828]">
                    {playbook.subjectLine}
                  </div>
                </div>

                <div>
                  <div className="text-xs font-semibold text-[#101828]">CRM Execution Steps</div>
                  <ul className="mt-1.5 space-y-1.5 text-xs text-slate-600 list-disc pl-4">
                    {playbook.talkingPoints.map((pt, i) => (
                      <li key={i}>{pt}</li>
                    ))}
                  </ul>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
