import React, { useMemo, useState } from "react";
import { ArrowDownUp, ArrowRight, Download, Search } from "lucide-react";
import * as XLSX from "xlsx";
import { useCirp } from "../context/CirpContext";
import { CustomerSegment, RiskLevel } from "../types/cirp";
import { PageHeader } from "../components/ui/PageHeader";
import { RiskBadge } from "../components/ui/RiskBadge";
import { SegmentedControl } from "../components/ui/SegmentedControl";
import { compareNullable, formatNumber, formatPercent } from "../utils/analytics";

type SortKey = "churnProbability" | "recencyDays" | "frequencyCount" | "monetaryTotal";

export const CustomerExplorerPage: React.FC = () => {
  const {
    scoredCustomers,
    openCustomerDetails,
    explorerRiskFilter,
    setExplorerRiskFilter,
    explorerSegmentFilter,
    setExplorerSegmentFilter,
  } = useCirp();
  const segments = ["All", ...new Set(scoredCustomers.map(customer => customer.segment))];

  const [query, setQuery] = useState("");
  const [sortBy, setSortBy] = useState<SortKey>("churnProbability");
  const [sortDir, setSortDir] = useState<"desc" | "asc">("desc");
  const [page, setPage] = useState(1);
  const pageSize = 15;

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return scoredCustomers
      .filter((c) => {
        if (explorerRiskFilter !== "All" && c.riskLevel !== explorerRiskFilter) return false;
        if (explorerSegmentFilter !== "All" && c.segment !== explorerSegmentFilter) return false;
        if (
          q &&
          !c.customerId.toLowerCase().includes(q) &&
          !(c.name ?? "").toLowerCase().includes(q) &&
          !c.segment.toLowerCase().includes(q)
        ) {
          return false;
        }
        return true;
      })
      .sort((a, b) => {
        const valA =
          sortBy === "churnProbability"
            ? a.churnProbability
            : a.features[sortBy];
        const valB =
          sortBy === "churnProbability"
            ? b.churnProbability
            : b.features[sortBy];
        return compareNullable(valA, valB, sortDir);
      });
  }, [scoredCustomers, explorerRiskFilter, explorerSegmentFilter, query, sortBy, sortDir]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(page, totalPages);
  const pageRows = filtered.slice((safePage - 1) * pageSize, safePage * pageSize);

  const toggleSort = (col: SortKey) => {
    if (sortBy === col) {
      setSortDir((d) => (d === "desc" ? "asc" : "desc"));
    } else {
      setSortBy(col);
      setSortDir("desc");
    }
    setPage(1);
  };

  const handleExportFiltered = () => {
    const exportRows = filtered.map((c) => ({
      Customer_ID: c.customerId,
      Name: c.name ?? "",
      Segment: c.segment,
      Churn_Probability_Pct: c.churnProbability === null ? null : Number((c.churnProbability * 100).toFixed(1)),
      Risk_Level: c.riskLevel,
      Recency_Days: c.features.recencyDays,
      Frequency_Orders: c.features.frequencyCount,
      Monetary_Spend_Source_Units: c.features.monetaryTotal,
      ...Object.fromEntries(c.modelResults.flatMap(result => "churn_probability" in result ? [
        [`${result.model_id}_probability`, result.churn_probability],
      ] : [])),
    }));
    // Prevent spreadsheet applications treating customer-controlled text as formulas.
    const safeRows = exportRows.map(row => Object.fromEntries(Object.entries(row).map(([key, value]) =>
      [key, typeof value === "string" && /^[\s]*[=+\-@\t\r\n]/.test(value) ? `'${value}` : value])));
    const ws = XLSX.utils.json_to_sheet(safeRows);
    const wb = XLSX.utils.book_new();
    XLSX.utils.book_append_sheet(wb, ws, "Risk_Explorer");
    XLSX.writeFile(wb, "cirp_customer_risk_export.csv", { bookType: "csv" });
  };

  return (
    <div className="space-y-5">
      <PageHeader
        title="Customer Risk Explorer"
        subtitle="Search, filter, and triage customers by model-predicted churn probability, risk level, and RFM metrics."
        actions={
          <button
            type="button"
            onClick={handleExportFiltered}
            disabled={filtered.length === 0}
            className="px-3.5 py-2 text-xs font-medium text-[#101828] bg-white border border-slate-200 rounded-lg hover:bg-slate-50 disabled:opacity-50 transition-colors inline-flex items-center gap-1.5 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Export Filtered CSV</span>
          </button>
        }
      />

      {/* Filter Toolbar */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="relative w-full sm:w-64">
            <Search
              className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
              aria-hidden="true"
            />
            <input
              type="search"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Filter ID, name, segment..."
              aria-label="Filter customer table"
              className="w-full h-9 pl-9 pr-3 text-xs bg-[#F8FAFC] border border-slate-200 rounded-lg text-[#101828] placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-[#2563EB]"
            />
          </div>

          <SegmentedControl<RiskLevel | "Unavailable" | "All">
            ariaLabel="Filter by Risk Level"
            value={explorerRiskFilter}
            onChange={(val) => {
              setExplorerRiskFilter(val);
              setPage(1);
            }}
            options={[
              { value: "All", label: "All Risk" },
              { value: "High", label: "High" },
              { value: "Medium", label: "Medium" },
              { value: "Low", label: "Low" },
              { value: "Unavailable", label: "Unavailable" },
            ]}
          />
        </div>

        <div className="flex items-center gap-2.5">
          <label htmlFor="segment-select" className="text-xs font-medium text-slate-600 whitespace-nowrap">
            Segment:
          </label>
          <select
            id="segment-select"
            value={explorerSegmentFilter}
            onChange={(e) => {
              setExplorerSegmentFilter(e.target.value as CustomerSegment | "All");
              setPage(1);
            }}
            className="h-9 px-3 text-xs bg-[#F8FAFC] border border-slate-200 rounded-lg text-[#101828] focus:outline-none focus:border-[#2563EB]"
          >
            {segments.map((s) => (
              <option key={s} value={s}>
                {s === "All" ? "All Segments" : s}
              </option>
            ))}
          </select>
        </div>
      </div>

      {/* High-Density Customer Risk Table */}
      <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-[#F8FAFC] text-[12px] font-semibold text-slate-600">
                <th className="py-3 px-4 whitespace-nowrap">Customer ID</th>
                <th className="py-3 px-4 whitespace-nowrap">Customer & Segment</th>
                <th className="py-3 px-4 whitespace-nowrap">
                  <button
                    type="button"
                    onClick={() => toggleSort("churnProbability")}
                    className="inline-flex items-center gap-1 hover:text-[#101828]"
                  >
                    <span>Churn Probability</span>
                    <ArrowDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-4 whitespace-nowrap">Risk Level</th>
                <th className="py-3 px-4 text-right whitespace-nowrap">
                  <button
                    type="button"
                    onClick={() => toggleSort("recencyDays")}
                    className="inline-flex items-center gap-1 hover:text-[#101828]"
                  >
                    <span>Recency</span>
                    <ArrowDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-4 text-right whitespace-nowrap">
                  <button
                    type="button"
                    onClick={() => toggleSort("frequencyCount")}
                    className="inline-flex items-center gap-1 hover:text-[#101828]"
                  >
                    <span>Frequency</span>
                    <ArrowDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-4 text-right whitespace-nowrap">
                  <button
                    type="button"
                    onClick={() => toggleSort("monetaryTotal")}
                    className="inline-flex items-center gap-1 hover:text-[#101828]"
                  >
                    <span>Monetary Value</span>
                    <ArrowDownUp className="w-3 h-3" />
                  </button>
                </th>
                <th className="py-3 px-4 text-right whitespace-nowrap">Details</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 text-[13px]">
              {pageRows.length === 0 ? (
                <tr>
                  <td colSpan={8} className="py-12 px-4 text-center">
                    <div className="text-sm font-medium text-[#101828]">
                      No customers match the current filters
                    </div>
                    <p className="text-xs text-slate-500 mt-1">
                      Adjust your search query, risk filter, or segment filter to view customer records.
                    </p>
                    <button
                      type="button"
                      onClick={() => {
                        setQuery("");
                        setExplorerRiskFilter("All");
                        setExplorerSegmentFilter("All");
                      }}
                      className="mt-3 px-3.5 py-1.5 text-xs font-medium text-[#2563EB] border border-blue-200 rounded-lg hover:bg-blue-50"
                    >
                      Reset Filters
                    </button>
                  </td>
                </tr>
              ) : (
                pageRows.map((c) => {
                  const pct = formatPercent(c.churnProbability);
                  const barColor =
                    c.riskLevel === "High"
                      ? "bg-[#DC2626]"
                      : c.riskLevel === "Medium"
                      ? "bg-[#F59E0B]"
                      : "bg-[#16A34A]";

                  return (
                    <tr
                      key={c.customerId}
                      onClick={() => openCustomerDetails(c.customerId)}
                      className="hover:bg-slate-50/80 cursor-pointer transition-colors"
                    >
                      <td className="py-2.5 px-4 font-mono-tabular font-semibold text-[#101828] whitespace-nowrap">
                        {c.customerId}
                      </td>
                      <td className="py-2.5 px-4">
                        <div className="font-medium text-[#101828] leading-snug">{c.name ?? c.customerId}</div>
                        <div className="text-[11px] text-slate-500">
                          {c.segment}
                        </div>
                      </td>
                      <td className="py-2.5 px-4">
                        <div className="flex items-center gap-2.5 min-w-[120px]">
                          <div className="w-20 h-1.5 bg-slate-100 rounded-full overflow-hidden shrink-0">
                            <div
                              className={`h-full rounded-full ${barColor}`}
                              style={{ width: `${Math.min(100, (c.churnProbability ?? 0) * 100)}%` }}
                            />
                          </div>
                          <span className="font-mono-tabular font-semibold text-[#101828]">
                            {pct}
                          </span>
                        </div>
                      </td>
                      <td className="py-2.5 px-4 whitespace-nowrap">
                        <RiskBadge level={c.riskLevel} compact />
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-tabular text-slate-700 whitespace-nowrap">
                        {formatNumber(c.features.recencyDays, 1)}d
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-tabular text-slate-700 whitespace-nowrap">
                        {formatNumber(c.features.frequencyCount)} orders
                      </td>
                      <td className="py-2.5 px-4 text-right font-mono-tabular font-medium text-[#101828] whitespace-nowrap">
                        {formatNumber(c.features.monetaryTotal, 2)}
                      </td>
                      <td className="py-2.5 px-4 text-right whitespace-nowrap">
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            openCustomerDetails(c.customerId);
                          }}
                          className="inline-flex items-center gap-1 text-xs font-medium text-[#2563EB] hover:underline"
                        >
                          <span>Inspect</span>
                          <ArrowRight className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        {/* Pagination Footer */}
        <div className="px-4 py-3 border-t border-slate-200 bg-[#F8FAFC] flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs text-slate-600">
          <div className="font-mono-tabular">
            Showing {filtered.length === 0 ? 0 : (safePage - 1) * pageSize + 1}–
            {Math.min(safePage * pageSize, filtered.length)} of {filtered.length} customers
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={safePage <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="px-3 py-1 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-45"
            >
              Previous
            </button>
            <span className="font-mono-tabular px-1">
              Page {safePage} / {totalPages}
            </span>
            <button
              type="button"
              disabled={safePage >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="px-3 py-1 bg-white border border-slate-200 rounded-md hover:bg-slate-50 disabled:opacity-45"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
