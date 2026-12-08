import React, { useMemo } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { CustomerSegment } from "../types/cirp";
import { KpiStatCard } from "../components/ui/KpiStatCard";
import { PageHeader } from "../components/ui/PageHeader";
import { compareNullable, formatNumber, mean, sumKnown } from "../utils/analytics";

export const SegmentationPage: React.FC = () => {
  const { scoredCustomers, setExplorerSegmentFilter, setExplorerRiskFilter, setActivePage } =
    useCirp();

  const segmentStats = useMemo(() => {
    const totalCount = Math.max(1, scoredCustomers.length);
    const totalRevenue = sumKnown(scoredCustomers.map(c => c.features.monetaryTotal));

    return [...new Set(scoredCustomers.map(c => c.segment))].sort().map((name) => {
      const members = scoredCustomers.filter((c) => c.segment === name);
      const count = members.length;
      const revenue = sumKnown(members.map(c => c.features.monetaryTotal));
      const avgRecency = mean(members.map(c => c.features.recencyDays));
      const avgFrequency = mean(members.map(c => c.features.frequencyCount));
      const avgSpend = mean(members.map(c => c.features.monetaryTotal));
      const avgReturn = mean(members.map(c => c.features.returnRate));
      const avgChurn = mean(members.map(c => c.churnProbability));

      return {
        name,
        description: name === "Unavailable" ? "K-Means inputs or runtime unavailable" : "Assignment from the saved K-Means artifact",
        shortLabel: name.replace(" / ", " "),
        count,
        customerSharePct: Number(((count / totalCount) * 100).toFixed(1)),
        revenue,
        revenueSharePct: revenue !== null && totalRevenue !== null && totalRevenue > 0 ? revenue / totalRevenue * 100 : null,
        avgRecency,
        avgFrequency,
        avgSpend,
        avgReturnPct: avgReturn === null ? null : avgReturn * 100,
        avgChurnPct: avgChurn === null ? null : avgChurn * 100,
      };
    });
  }, [scoredCustomers]);

  const topHeadcount = [...segmentStats].sort((a, b) => b.count - a.count)[0];
  const topRevenue = segmentStats.filter(segment => segment.revenue !== null).sort((a, b) => compareNullable(a.revenue, b.revenue, "desc"))[0];
  const highestRiskSeg = segmentStats.filter(segment => segment.avgChurnPct !== null).sort((a, b) => compareNullable(a.avgChurnPct, b.avgChurnPct, "desc"))[0];

  const handleViewSegment = (seg: CustomerSegment) => {
    setExplorerSegmentFilter(seg);
    setExplorerRiskFilter("All");
    setActivePage("customers");
  };

  return (
    <div className="space-y-6">
      <PageHeader
        title="Customer Segmentation"
        subtitle="Segments assigned by the saved K-Means model using its nine-feature contract, with observed RFM summaries."
      />

      {/* Segment Overview KPIs */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <KpiStatCard
          label="Active Behavioral Segments"
          value={String(segmentStats.filter(segment => segment.name !== "Unavailable").length)}
          subtext="K-Means segments represented in this upload"
        />
        <KpiStatCard
          label="Largest Customer Cohort"
          value={topHeadcount ? topHeadcount.shortLabel : "—"}
          subtext={`${topHeadcount?.count ?? 0} customers (${topHeadcount?.customerSharePct ?? 0}% of base)`}
        />
        <KpiStatCard
          label="Top Revenue Contributor"
          value={topRevenue ? topRevenue.shortLabel : "—"}
          subtext={`${formatNumber(topRevenue?.revenue, 2)} source monetary units`}
        />
        <KpiStatCard
          label="Highest Churn-Risk Segment"
          value={highestRiskSeg ? `${formatNumber(highestRiskSeg.avgChurnPct, 1)}%` : "—"}
          subtext={`${highestRiskSeg?.shortLabel ?? "—"} mean predicted churn`}
        />
      </section>

      {/* Visual Comparison Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">
            Customer Share vs. Revenue Share (%)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Contrasts headcount volume against cumulative revenue contribution per segment
          </p>
          <div className="h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={segmentStats} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="shortLabel"
                  tick={{ fill: "#64748B", fontSize: 10.5 }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis unit="%" tick={{ fill: "#64748B", fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#101828",
                    border: "none",
                    borderRadius: "8px",
                    color: "#FFFFFF",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="customerSharePct" name="Customer Share %" fill="#2563EB" radius={[4, 4, 0, 0]} barSize={20} />
                <Bar dataKey="revenueSharePct" name="Revenue Share %" fill="#101828" radius={[4, 4, 0, 0]} barSize={20} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">
            Return Rate vs. Mean Churn Probability (%)
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Observed returned-unit rates alongside available classifier probabilities
          </p>
          <div className="h-[270px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={segmentStats} margin={{ top: 8, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis
                  dataKey="shortLabel"
                  tick={{ fill: "#64748B", fontSize: 10.5 }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis unit="%" tick={{ fill: "#64748B", fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#101828",
                    border: "none",
                    borderRadius: "8px",
                    color: "#FFFFFF",
                    fontSize: "12px",
                  }}
                />
                <Legend wrapperStyle={{ fontSize: "12px" }} />
                <Bar dataKey="avgReturnPct" name="Return Rate %" fill="#F59E0B" radius={[4, 4, 0, 0]} barSize={20} />
                <Bar dataKey="avgChurnPct" name="Avg Churn Prob %" fill="#DC2626" radius={[4, 4, 0, 0]} barSize={20} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Segment Characteristics & Statistics Table */}
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200">
          <h2 className="text-base font-semibold text-[#101828]">
            Segment Characteristics & Statistics
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Artifact segment labels and means across known feature values only
          </p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-[#F8FAFC] text-[12px] font-semibold text-slate-600">
                <th className="py-3 px-4">Segment</th>
                <th className="py-3 px-4 text-right">Customers</th>
                <th className="py-3 px-4 text-right">Avg Recency</th>
                <th className="py-3 px-4 text-right">Avg Orders</th>
                <th className="py-3 px-4 text-right">Avg Spend</th>
                <th className="py-3 px-4 text-right">Return %</th>
                <th className="py-3 px-4 text-right">Avg Churn</th>
                <th className="py-3 px-4 text-right">Explorer</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-[13px]">
              {segmentStats.map((seg) => (
                <tr key={seg.name} className="hover:bg-slate-50/70">
                  <td className="py-3 px-4">
                    <div className="font-semibold text-[#101828]">{seg.name}</div>
                    <div className="text-[11px] text-slate-500 max-w-xs">{seg.description}</div>
                  </td>
                  <td className="py-3 px-4 text-right font-mono-tabular font-medium text-[#101828]">
                    {seg.count} ({seg.customerSharePct}%)
                  </td>
                  <td className="py-3 px-4 text-right font-mono-tabular text-slate-700">
                    {formatNumber(seg.avgRecency, 1)}d
                  </td>
                  <td className="py-3 px-4 text-right font-mono-tabular text-slate-700">
                    {formatNumber(seg.avgFrequency, 1)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono-tabular font-medium text-[#101828]">
                    {formatNumber(seg.avgSpend, 2)}
                  </td>
                  <td className="py-3 px-4 text-right font-mono-tabular text-slate-700">
                    {seg.avgReturnPct === null ? "—" : `${formatNumber(seg.avgReturnPct, 1)}%`}
                  </td>
                  <td className="py-3 px-4 text-right font-mono-tabular font-semibold text-[#101828]">
                    {seg.avgChurnPct === null ? "—" : `${formatNumber(seg.avgChurnPct, 1)}%`}
                  </td>
                  <td className="py-3 px-4 text-right whitespace-nowrap">
                    <button
                      type="button"
                      onClick={() => handleViewSegment(seg.name)}
                      className="inline-flex items-center gap-1 text-xs font-medium text-[#2563EB] hover:underline"
                    >
                      <span>View Cohort</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
