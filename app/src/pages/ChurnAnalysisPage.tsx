import React, { useMemo } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ArrowRight } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { CLASSIFIER_MODELS } from "../data/models";
import { formatNumber, formatPercent, mean } from "../utils/analytics";
import { KpiStatCard } from "../components/ui/KpiStatCard";
import { PageHeader } from "../components/ui/PageHeader";

export const ChurnAnalysisPage: React.FC = () => {
  const { scoredCustomers, activeModel, setActivePage, setExplorerRiskFilter, riskThresholds } = useCirp();
  const analytics = useMemo(() => {
    const scored = scoredCustomers.filter(customer => customer.churnProbability !== null);
    const atRisk = scored.filter(customer => customer.riskLevel === "High" || customer.riskLevel === "Medium");
    const lowRisk = scored.filter(customer => customer.riskLevel === "Low");
    const probabilityDistribution = Array.from({ length: 10 }, (_, index) => {
      const start = index / 10, end = (index + 1) / 10;
      return { bucket: `${index * 10}–${(index + 1) * 10}%`, ...Object.fromEntries(CLASSIFIER_MODELS.map(model => [model.shortName,
        scoredCustomers.filter(customer => customer.modelResults.some(result => result.model_id === model.id && "churn_probability" in result && result.status === "available" && result.churn_probability !== null && result.churn_probability >= start && (index === 9 ? result.churn_probability <= end : result.churn_probability < end))).length,
      ])) };
    });
    const recencyBuckets = [
      { bucket: "0–15d", min: 0, max: 15 }, { bucket: "15–30d", min: 15, max: 30 },
      { bucket: "30–60d", min: 30, max: 60 }, { bucket: "60–90d", min: 60, max: 90 }, { bucket: "90d+", min: 90, max: Infinity },
    ].map((bucket, index) => {
      const members = scored.filter(customer => customer.features.recencyDays !== null && (index === 0 ? customer.features.recencyDays >= bucket.min : customer.features.recencyDays > bucket.min) && customer.features.recencyDays <= bucket.max);
      const average = mean(members.map(customer => customer.churnProbability));
      return { bucket: bucket.bucket, customers: members.length, avgChurnPct: average === null ? null : average * 100 };
    });
    const cohortComparison = [
      { metric: "Recency (days)", key: "recencyDays" as const },
      { metric: "Orders (count)", key: "frequencyCount" as const },
      { metric: "Cadence (days)", key: "avgDaysBetweenOrders" as const },
    ].map(({ metric, key }) => ({ metric, "At-risk tiers": mean(atRisk.map(customer => customer.features[key])), "Low-risk tier": mean(lowRisk.map(customer => customer.features[key])) }));
    return { scored, atRisk, lowRisk, probabilityDistribution, recencyBuckets, cohortComparison };
  }, [scoredCustomers]);

  return <div className="space-y-6">
    <PageHeader title="Churn Analysis" subtitle="Real classifier probabilities from the current invoice snapshot. These are risk estimates, not observed churn labels or a historical time series."
      actions={<button onClick={() => { setExplorerRiskFilter("High"); setActivePage("customers"); }} className="px-4 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg inline-flex items-center gap-1.5">Inspect At-Risk Customers<ArrowRight className="w-3.5 h-3.5" /></button>} />
    <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
      <KpiStatCard label="Mean Churn Probability" value={formatPercent(mean(analytics.scored.map(customer => customer.churnProbability)))} subtext={activeModel.name} />
      <KpiStatCard label="High + Medium Risk" value={analytics.scored.length ? formatNumber(analytics.atRisk.length) : "—"} subtext="Display tiers, not confirmed churn" />
      <KpiStatCard label="Low-Risk Customers" value={analytics.scored.length ? formatNumber(analytics.lowRisk.length) : "—"} subtext="Unavailable results are excluded" />
      <KpiStatCard label="Churn Result Coverage" value={`${analytics.scored.length} / ${scoredCustomers.length}`} subtext="Available results / customer snapshots" />
    </section>
    <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h2 className="text-base font-semibold text-[#101828]">Random Forest vs. Deep Learning</h2><p className="text-xs text-slate-500 mt-1 mb-4">Customer counts by predicted probability interval; unavailable results excluded.</p>
        <div className="h-[270px] w-full"><ResponsiveContainer width="100%" height="100%"><BarChart data={analytics.probabilityDistribution} margin={{ left: -20, right: 8 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="bucket" tick={{ fontSize: 10 }} /><YAxis allowDecimals={false} tick={{ fontSize: 11 }} /><Tooltip /><Legend wrapperStyle={{ fontSize: 12 }} /><Bar dataKey="Random Forest" fill="#2563EB" radius={[3, 3, 0, 0]} /><Bar dataKey="Deep Learning" fill="#101828" radius={[3, 3, 0, 0]} /></BarChart></ResponsiveContainer></div>
      </div>
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h2 className="text-base font-semibold text-[#101828]">At-Risk vs. Low-Risk Cohorts</h2><p className="text-xs text-slate-500 mt-1 mb-4">Known-value means; each metric is labelled with its units.</p>
        <div className="h-[270px] w-full"><ResponsiveContainer width="100%" height="100%"><BarChart data={analytics.cohortComparison} margin={{ left: -20, right: 8 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="metric" tick={{ fontSize: 11 }} /><YAxis tick={{ fontSize: 11 }} /><Tooltip /><Legend wrapperStyle={{ fontSize: 12 }} /><Bar dataKey="At-risk tiers" fill="#DC2626" radius={[3, 3, 0, 0]} /><Bar dataKey="Low-risk tier" fill="#16A34A" radius={[3, 3, 0, 0]} /></BarChart></ResponsiveContainer></div>
      </div>
      <div className="bg-white border border-slate-200 rounded-xl p-5">
        <h2 className="text-base font-semibold text-[#101828]">Mean Churn Probability by Recency</h2><p className="text-xs text-slate-500 mt-1 mb-4">Empty groups have no probability; they are not assigned zero risk.</p>
        <div className="h-[235px] w-full"><ResponsiveContainer width="100%" height="100%"><BarChart data={analytics.recencyBuckets} margin={{ left: -20, right: 8 }}><CartesianGrid strokeDasharray="3 3" vertical={false} /><XAxis dataKey="bucket" tick={{ fontSize: 11 }} /><YAxis unit="%" domain={[0, 100]} tick={{ fontSize: 11 }} /><Tooltip /><Bar dataKey="avgChurnPct" name="Mean churn %" fill="#2563EB" radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer></div>
      </div>
      <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <h2 className="text-base font-semibold text-[#101828]">Decision Thresholds & Input Policy</h2>
        <p className="text-xs text-slate-600 leading-relaxed">{activeModel.name} artifact threshold: <strong>{formatPercent(activeModel.threshold)}</strong>. Dashboard tiers use your separate cutoffs: High ≥ {riskThresholds.high}%, Medium ≥ {riskThresholds.medium}%.</p>
        <p className="text-xs text-slate-600 leading-relaxed">Missing Country is handled by averaging genuine UK and non-UK predictions with equal weights. This is an uncalibrated missing-country estimate, not an assumed nationality. Customer details show both predictions and decision sensitivity.</p>
        <p className="text-xs text-slate-600 leading-relaxed">No monthly churn history, validation metrics, or local explanations are invented from this single unlabeled invoice snapshot.</p>
        <button onClick={() => setActivePage("model-insights")} className="text-xs font-medium text-[#2563EB] hover:underline">Inspect model status and limitations</button>
      </div>
    </section>
  </div>;
};
