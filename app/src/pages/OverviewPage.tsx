import React, { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, ArrowUpRight, Upload } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { formatNumber, formatPercent, mean, sumKnown } from "../utils/analytics";
import { KpiStatCard } from "../components/ui/KpiStatCard";
import { PageHeader } from "../components/ui/PageHeader";
import { RiskBadge } from "../components/ui/RiskBadge";

const RISK_COLORS = {
  High: "#DC2626",
  Medium: "#F59E0B",
  Low: "#16A34A",
};

export const OverviewPage: React.FC = () => {
  const {
    scoredCustomers,
    activeModel,
    setActivePage,
    setExplorerRiskFilter,
    setExplorerSegmentFilter,
    openCustomerDetails,
  } = useCirp();

  const stats = useMemo(() => {
    const total = scoredCustomers.length || 1;
    const scoredCount = scoredCustomers.filter(c => c.churnProbability !== null).length;
    const avgChurnProb = mean(scoredCustomers.map(c => c.churnProbability));
    const highRisk = scoredCustomers.filter((c) => c.riskLevel === "High");
    const mediumRisk = scoredCustomers.filter((c) => c.riskLevel === "Medium");
    const lowRisk = scoredCustomers.filter((c) => c.riskLevel === "Low");
    const activeCustomers = scoredCustomers.filter((c) => c.features.recencyDays !== null && c.features.recencyDays <= 45);

    const totalRevenue = sumKnown(scoredCustomers.map(c => c.features.monetaryTotal));
    const totalOrders = sumKnown(scoredCustomers.map(c => c.features.frequencyCount));
    const revenueAtRisk = sumKnown(highRisk.map(c => c.features.monetaryTotal));
    const knownFrequency = scoredCustomers.filter(c => c.features.frequencyCount !== null);
    const repeatBuyers = knownFrequency.filter(c => c.features.frequencyCount! >= 2).length;

    const segmentCounts = [...new Set(scoredCustomers.map(c => c.segment))].sort().map((seg) => {
      const members = scoredCustomers.filter((c) => c.segment === seg);
      return {
        segment: seg.replace(" / ", " "),
        rawSegment: seg,
        count: members.length,
        avgChurn: mean(members.map(c => c.churnProbability)),
      };
    });

    const riskDistribution = [
      { name: "High Risk", level: "High" as const, value: highRisk.length, color: RISK_COLORS.High },
      { name: "Medium Risk", level: "Medium" as const, value: mediumRisk.length, color: RISK_COLORS.Medium },
      { name: "Low Risk", level: "Low" as const, value: lowRisk.length, color: RISK_COLORS.Low },
      { name: "Unavailable", level: "Unavailable" as const, value: scoredCustomers.length - scoredCount, color: "#94A3B8" },
    ];

    const topAtRisk = [...highRisk]
      .sort((a, b) => (b.churnProbability ?? 0) - (a.churnProbability ?? 0))
      .slice(0, 4);

    return {
      totalCustomers: scoredCustomers.length,
      scoredCount,
      predictedChurnRatePct: formatPercent(avgChurnProb),
      highRiskCount: highRisk.length,
      highRiskPct: scoredCount ? formatPercent(highRisk.length / scoredCount) : "—",
      activeCount: activeCustomers.length,
      activePct: ((activeCustomers.length / total) * 100).toFixed(1),
      revenueAtRisk,
      aov: totalOrders !== null && totalOrders > 0 && totalRevenue !== null ? totalRevenue / totalOrders : null,
      totalRevenue,
      repeatRatePct: knownFrequency.length ? repeatBuyers / knownFrequency.length : null,
      segmentCounts,
      riskDistribution,
      topAtRisk,
    };
  }, [scoredCustomers]);

  const recentInsights = useMemo(
    () => [
      {
        id: "ins-1",
        title: `${stats.highRiskCount} customers flagged as High Risk (${stats.highRiskPct} of scored customers)`,
        detail: `Historical spend for this cohort: ${formatNumber(stats.revenueAtRisk, 2)} in source monetary units. This is not future CLV or expected lost revenue.`,
        actionLabel: "Inspect High-Risk Queue",
        onAction: () => {
          setExplorerRiskFilter("High");
          setExplorerSegmentFilter("All");
          setActivePage("customers");
        },
      },
      {
        id: "ins-2",
        title: `${stats.segmentCounts.filter(segment => segment.rawSegment !== "Unavailable").length} K-Means segments represented`,
        detail: "Segment labels come from the saved K-Means artifact, not hard-coded RFM or discount rules.",
        actionLabel: "View Segmentation",
        onAction: () => {
          setActivePage("segmentation");
        },
      },
      {
        id: "ins-3",
        title: `Primary churn classifier: ${activeModel.shortName}`,
        detail: "Random Forest and Deep Learning produce churn estimates; K-Means and BG/NBD have separate roles. Missing predictions are never treated as low risk.",
        actionLabel: "Inspect Four Models",
        onAction: () => setActivePage("model-insights"),
      },
    ],
    [stats, activeModel, setActivePage, setExplorerRiskFilter, setExplorerSegmentFilter]
  );

  return (
    <div className="space-y-6">
      <PageHeader
        title="Overview Dashboard"
        subtitle="Executive pulse on customer retention health, predicted churn exposure, and segment distribution."
        actions={
          <>
            <button
              type="button"
              onClick={() => setActivePage("data-management")}
              className="px-3.5 py-2 text-xs font-medium text-[#101828] bg-white border border-slate-200 rounded-lg hover:bg-slate-50 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Upload Invoice Excel</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setExplorerRiskFilter("High");
                setExplorerSegmentFilter("All");
                setActivePage("customers");
              }}
              className="px-4 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg hover:bg-blue-700 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0"
            >
              <span>Review High-Risk Customers</span>
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          </>
        }
      />

      {/* Level 2: Primary 4-KPI Strip */}
      <section aria-label="Key Customer Intelligence Metrics" className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <KpiStatCard
          label="Total Customers"
          value={stats.totalCustomers.toLocaleString("en-US")}
          subtext={`${stats.scoredCount} available churn results from real artifacts`}
          onClick={() => {
            setExplorerRiskFilter("All");
            setExplorerSegmentFilter("All");
            setActivePage("customers");
          }}
        />
        <KpiStatCard
          label="Mean Churn Probability"
          value={stats.predictedChurnRatePct}
          subtext={`Mean probability computed by ${activeModel.shortName}`}
          onClick={() => setActivePage("churn-analysis")}
        />
        <KpiStatCard
          label="High-Risk Customers"
          value={stats.scoredCount ? formatNumber(stats.highRiskCount) : "—"}
          subtext={`${formatNumber(stats.revenueAtRisk, 2)} historical spend (source units)`}
          delta={{ text: `${stats.highRiskPct} of scored`, tone: "neutral" }}
          onClick={() => {
            setExplorerRiskFilter("High");
            setExplorerSegmentFilter("All");
            setActivePage("customers");
          }}
        />
        <KpiStatCard
          label="Active Customers (<= 45d)"
          value={stats.activeCount.toLocaleString("en-US")}
          subtext="Purchased within the last 45-day active window"
          delta={{ text: `${stats.activePct}% active`, tone: "positive" }}
          onClick={() => setActivePage("segmentation")}
        />
      </section>

      {/* Level 3: Customer Distribution & Churn Risk Distribution */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-5">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-[#101828]">Customer Distribution by Segment</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                 Assignments returned by the saved K-Means model
              </p>
            </div>
            <button
              type="button"
              onClick={() => setActivePage("segmentation")}
              className="text-xs font-medium text-[#2563EB] hover:underline whitespace-nowrap shrink-0"
            >
              Explore Segments
            </button>
          </div>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={stats.segmentCounts}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                <XAxis
                  type="number"
                  tick={{ fill: "#64748B", fontSize: 12 }}
                  axisLine={{ stroke: "#CBD5E1" }}
                  tickLine={false}
                />
                <YAxis
                  type="category"
                  dataKey="segment"
                  width={145}
                  tick={{ fill: "#101828", fontSize: 12 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: "#F8FAFC" }}
                  contentStyle={{
                    backgroundColor: "#101828",
                    border: "none",
                    borderRadius: "8px",
                    color: "#FFFFFF",
                    fontSize: "12px",
                  }}
                  formatter={(value) => [`${value ?? 0} customers`, "Segment Size"]}
                />
                <Bar dataKey="count" fill="#2563EB" radius={[0, 6, 6, 0]} barSize={24} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-[#101828]">Churn Risk Distribution</h2>
            <p className="text-xs text-slate-500 mt-0.5">
               Display tiers use Settings cutoffs; unavailable results are counted separately
            </p>
          </div>

          <div className="h-[195px] w-full my-2">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={stats.riskDistribution}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={52}
                  outerRadius={78}
                  paddingAngle={2}
                >
                  {stats.riskDistribution.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#101828",
                    border: "none",
                    borderRadius: "8px",
                    color: "#FFFFFF",
                    fontSize: "12px",
                  }}
                  formatter={(value) => [`${value ?? 0} customers`, "Count"]}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>

          <div className="divide-y divide-slate-100 border-t border-slate-100 pt-2">
            {stats.riskDistribution.map((item) => (
              <button
                key={item.name}
                type="button"
                onClick={() => {
                  setExplorerRiskFilter(item.level);
                  setExplorerSegmentFilter("All");
                  setActivePage("customers");
                }}
                className="w-full py-2 flex items-center justify-between text-xs hover:bg-slate-50 px-1.5 rounded transition-colors"
              >
                <RiskBadge level={item.level} />
                <span className="font-mono-tabular font-semibold text-[#101828]">
                  {item.value} ({((item.value / Math.max(1, stats.totalCustomers)) * 100).toFixed(0)}%)
                </span>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Level 4: Recent Insights + Key Business Metrics + Priority Queue */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Recent Insights */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-base font-semibold text-[#101828]">Recent Insights</h2>
            <span className="text-xs text-slate-500">Live diagnostics</span>
          </div>
          <div className="divide-y divide-slate-100">
            {recentInsights.map((insight) => (
              <div key={insight.id} className="py-3.5 first:pt-0 last:pb-0">
                <div className="text-sm font-semibold text-[#101828]">{insight.title}</div>
                <p className="mt-1 text-xs text-slate-600 leading-relaxed">{insight.detail}</p>
                <button
                  type="button"
                  onClick={insight.onAction}
                  className="mt-2 inline-flex items-center gap-1 text-xs font-medium text-[#2563EB] hover:underline"
                >
                  <span>{insight.actionLabel}</span>
                  <ArrowUpRight className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Key Business Metrics & Top At-Risk Customers */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between gap-5">
          <div>
            <h2 className="text-base font-semibold text-[#101828]">Key Business Metrics</h2>
            <p className="text-xs text-slate-500 mt-0.5">Commercial & retention unit economics</p>
            <div className="mt-3 grid grid-cols-2 gap-x-6 gap-y-3 border-t border-slate-100 pt-3">
              <div>
                <div className="text-xs text-slate-500">Average Order Value</div>
                <div className="mt-0.5 text-lg font-bold text-[#101828] font-mono-tabular">
                   {formatNumber(stats.aov, 2)}
                </div>
              </div>
              <div>
                 <div className="text-xs text-slate-500">Historical Spend (Source Units)</div>
                <div className="mt-0.5 text-lg font-bold text-[#101828] font-mono-tabular">
                   {formatNumber(stats.totalRevenue, 2)}
                </div>
              </div>
              <div>
                <div className="text-xs text-slate-500">Repeat Buyer Rate</div>
                <div className="mt-0.5 text-lg font-bold text-[#101828] font-mono-tabular">
                   {formatPercent(stats.repeatRatePct)}
                </div>
              </div>
              <div>
                 <div className="text-xs text-slate-500">Churn Result Coverage</div>
                <div className="mt-0.5 text-lg font-bold text-[#101828] font-mono-tabular">
                   {stats.scoredCount} / {stats.totalCustomers}
                </div>
              </div>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-4">
            <div className="flex items-center justify-between mb-2.5">
              <h3 className="text-xs font-semibold text-slate-700">
                 Highest Churn-Probability Accounts
              </h3>
              <button
                type="button"
                onClick={() => {
                  setExplorerRiskFilter("High");
                  setActivePage("customers");
                }}
                className="text-xs font-medium text-[#2563EB] hover:underline"
              >
                View All
              </button>
            </div>
            <div className="divide-y divide-slate-100">
              {stats.topAtRisk.length === 0 ? (
                <p className="text-xs text-slate-500 py-2">
                  No customers currently cross the High-Risk probability threshold.
                </p>
              ) : (
                stats.topAtRisk.map((c) => (
                  <button
                    key={c.customerId}
                    type="button"
                    onClick={() => openCustomerDetails(c.customerId)}
                    className="w-full py-2 flex items-center justify-between gap-3 text-left hover:bg-slate-50 px-1.5 rounded transition-colors"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-[#101828] truncate">
                        <span className="font-mono-tabular font-semibold">{c.customerId}</span>{" "}
                        <span className="text-slate-600">· {c.name}</span>
                      </div>
                      <div className="text-[11px] text-slate-500">
                         {formatNumber(c.features.recencyDays, 1)}d since order · {formatNumber(c.features.monetaryTotal, 2)} historical spend
                      </div>
                    </div>
                    <span className="text-xs font-semibold text-[#DC2626] font-mono-tabular shrink-0">
                       {formatPercent(c.churnProbability)}
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
