import React from "react";
import { ArrowLeft, BookOpen, Cpu, Database, Layers } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { FEATURE_LABELS, MODEL_LIST } from "../data/models";
import { PageHeader } from "../components/ui/PageHeader";

type FeatureKey = keyof typeof FEATURE_LABELS;

const FEATURE_NOTES: Record<FeatureKey, string> = {
  recency: "Days from the last purchase to the selected analysis date (latest invoice date, today, or a custom date).",
  frequency: "Count of distinct purchase occasions reconstructed from invoice lines.",
  monetary: "Historical spend in the source workbook's monetary units; no currency conversion is applied.",
  avg_order_value: "Mean spend per purchase occasion in source monetary units.",
  std_order_value: "Dispersion of order values; a stability signal, not a score.",
  tenure: "Days between the customer's first purchase and the selected analysis date.",
  avg_days_between_orders: "Mean gap between consecutive purchase occasions.",
  std_days_between_orders: "Variability of customer purchase cadence.",
  recency_to_gap_ratio: "Recency compared with the customer's typical ordering gap.",
  is_single_order: "Flag for customers with only one observed purchase occasion.",
  n_unique_products: "Distinct StockCode values purchased by the customer.",
  avg_basket_size: "Mean purchased units per invoice line.",
  avg_unit_price: "Mean unit price in source monetary units.",
  return_rate: "Returned units divided by purchased plus returned units.",
  orders_last_30d: "Purchase occasions in the final 30 days of the selected analysis window.",
  orders_last_60d: "Purchase occasions in the final 60 days of the selected analysis window.",
  orders_last_90d: "Purchase occasions in the final 90 days of the selected analysis window.",
  spend_last_90d: "Spend in the final 90 days of the selected analysis window.",
  spend_trend: "Direction of recent spend relative to earlier observed spend.",
  frequency_trend: "Direction of recent purchase frequency relative to earlier behaviour.",
  country: "none when the workbook omits Country; otherwise UK or non-UK.",
  weekend_share: "Share of purchase occasions occurring on a weekend.",
};

const SEGMENT_PROFILES = [
  { name: "Weekend Shoppers (Lapsing)", share: "9.4%", customers: "493", description: "Almost all orders on weekends" },
  { name: "At-Risk Occasionals", share: "30.8%", customers: "1,616", description: "A few orders, spending going down, fairly long absence" },
  { name: "One-Time Lapsed", share: "25.7%", customers: "1,349", description: "One purchase, long ago, small spend" },
  { name: "Loyal Champions", share: "20.3%", customers: "1,068", description: "Recent, frequent, high spend" },
  { name: "New / Rising Customers", share: "13.8%", customers: "727", description: "Recent, with spending going up fast" },
] as const;

const SECTIONS = [
  { id: "data-dictionary", title: "Data Dictionary", icon: Database, detail: "The 22 reconstructed customer features used by the classifier artifacts." },
  { id: "segments", title: "Segments", icon: Layers, detail: "Five K-Means customer profiles with plain-language descriptions." },
  { id: "model-guide", title: "Model Guide", icon: Cpu, detail: "What each of the four local artifacts does and what it must not be used for." },
] as const;

export const HelpPage: React.FC = () => {
  const { setActivePage } = useCirp();
  const featureKeys = Object.keys(FEATURE_LABELS) as FeatureKey[];

  return (
    <div className="space-y-6">
      <PageHeader
        title="Help & Reference"
        subtitle="Data dictionary, segment meanings, and the role of each local model artifact."
        actions={
          <button
            type="button"
            onClick={() => setActivePage("settings")}
            className="px-3.5 py-2 text-xs font-medium bg-white border border-slate-200 rounded-lg inline-flex items-center gap-1.5"
          >
            <ArrowLeft className="w-3.5 h-3.5" /> Back to Settings
          </button>
        }
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {SECTIONS.map(({ id, title, icon: Icon, detail }) => (
          <a
            key={id}
            href={`#${id}`}
            className="bg-white border border-slate-200 rounded-xl p-5 hover:border-[#2563EB] transition-colors"
          >
            <Icon className="w-5 h-5 text-[#2563EB]" aria-hidden="true" />
            <h2 className="mt-3 text-sm font-semibold text-[#101828]">{title}</h2>
            <p className="mt-1 text-xs text-slate-600 leading-relaxed">{detail}</p>
          </a>
        ))}
      </div>

      <section id="data-dictionary" className="bg-white border border-slate-200 rounded-xl overflow-hidden scroll-mt-24">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center gap-2">
          <Database className="w-4 h-4 text-[#2563EB]" aria-hidden="true" />
          <div>
            <h2 className="text-base font-semibold text-[#101828]">1. Data Dictionary</h2>
            <p className="text-xs text-slate-500 mt-0.5">Values are reconstructed from invoice lines in memory. Monetary values keep the source units.</p>
          </div>
        </div>
        <p className="px-5 py-3 text-xs text-slate-600 border-b border-slate-100">Choose the analysis date in Data Management: latest valid invoice date, today (UTC), or a custom YYYY-MM-DD date. Invoice rows after the selected date are excluded before features are built.</p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#F8FAFC] text-slate-600">
              <tr><th className="px-5 py-3">Feature</th><th className="px-5 py-3">Label</th><th className="px-5 py-3">Meaning</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {featureKeys.map((key) => (
                <tr key={key}>
                  <td className="px-5 py-2.5 font-mono text-[11px] text-slate-500">{key}</td>
                  <td className="px-5 py-2.5 font-medium text-[#101828]">{FEATURE_LABELS[key]}</td>
                  <td className="px-5 py-2.5 text-slate-600">{FEATURE_NOTES[key]}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section id="segments" className="bg-white border border-slate-200 rounded-xl p-5 scroll-mt-24">
        <div className="flex items-center gap-2">
          <Layers className="w-4 h-4 text-[#2563EB]" aria-hidden="true" />
          <h2 className="text-base font-semibold text-[#101828]">2. Segments</h2>
        </div>
        <p className="mt-2 text-xs text-slate-500">Profiles come from the saved K-Means artifact; descriptions use the project&apos;s segment notes.</p>
        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {SEGMENT_PROFILES.map((profile) => (
            <div key={profile.name} className="border border-slate-200 rounded-lg p-4 bg-[#F8FAFC]">
              <div className="flex items-start justify-between gap-3">
                <h3 className="text-sm font-semibold text-[#101828]">{profile.name}</h3>
                <span className="shrink-0 rounded-full bg-white border border-slate-200 px-2 py-0.5 text-[11px] font-medium text-[#2563EB]">{profile.share}</span>
              </div>
              <p className="mt-2 text-xs text-slate-600 leading-relaxed">{profile.description}</p>
              <p className="mt-3 text-[11px] text-slate-500">{profile.customers} customers</p>
            </div>
          ))}
        </div>
      </section>

      <section id="model-guide" className="bg-white border border-slate-200 rounded-xl overflow-hidden scroll-mt-24">
        <div className="px-5 py-4 border-b border-slate-200 flex items-center gap-2">
          <Cpu className="w-4 h-4 text-[#2563EB]" aria-hidden="true" />
          <h2 className="text-base font-semibold text-[#101828]">3. Model Guide</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-[#F8FAFC] text-slate-600">
              <tr><th className="px-5 py-3">Artifact</th><th className="px-5 py-3">Role</th><th className="px-5 py-3">Output & limits</th></tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {MODEL_LIST.map((model) => (
                <tr key={model.id}>
                  <td className="px-5 py-3 font-medium text-[#101828]">{model.name}</td>
                  <td className="px-5 py-3 text-slate-600">{model.role === "classifier" ? "Churn classifier (selectable as primary)" : model.role === "segmentation" ? "Segmentation sidecar" : "Repeat-purchase sidecar"}</td>
                  <td className="px-5 py-3 text-slate-600">
                    {model.role === "classifier"
                      ? "22 features → churn probability and threshold decision. No per-customer feature attribution; see Model Insights for feature-pipeline verification scope."
                      : model.role === "segmentation"
                        ? "9 features → cluster label used for segmentation only."
                        : "Frequency / recency / tenure → P(alive) and expected purchases for 30, 60 and 90 days in Customer Details."}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="px-5 py-4 border-t border-slate-100 flex items-start gap-2 text-xs text-slate-600 leading-relaxed">
          <BookOpen className="w-4 h-4 text-[#2563EB] shrink-0 mt-0.5" aria-hidden="true" />
          <p>Inference is read-only: invoice Excel in memory, no training, no writes to the source model folder, no user-uploaded model files, and no fabricated scores. The optional AI playbook uses only the metrics shown on the customer page.</p>
        </div>
      </section>
    </div>
  );
};
