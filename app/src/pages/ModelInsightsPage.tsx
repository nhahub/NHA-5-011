import React, { useState } from "react";
import { useCirp } from "../context/CirpContext";
import { ML_MODELS, MODEL_LIST } from "../data/models";
import { ModelId } from "../types/cirp";
import { KpiStatCard } from "../components/ui/KpiStatCard";
import { PageHeader } from "../components/ui/PageHeader";
import { SegmentedControl } from "../components/ui/SegmentedControl";
import { formatNumber, formatPercent, mean } from "../utils/analytics";

export const ModelInsightsPage: React.FC = () => {
  const { activeModelId, switchPrimaryModel, modelStatuses, scoredCustomers, inferenceResponse } = useCirp();
  const [inspectedModelId, setInspectedModelId] = useState<ModelId>(activeModelId);
  const inspected = ML_MODELS[inspectedModelId];
  const status = modelStatuses.find(row => row.model_id === inspectedModelId);
  const results = scoredCustomers.flatMap(customer => customer.modelResults.filter(row => row.model_id === inspectedModelId));
  const available = results.filter(row => row.status === "available");
  const probabilities = available.flatMap(row => "churn_probability" in row ? [row.churn_probability] : []);
  const isClassifier = inspectedModelId === "random_forest" || inspectedModelId === "deep_learning_ftt";

  return (
    <div className="space-y-6">
      <PageHeader title="Model Insights" subtitle="Four existing artifacts: two churn classifiers, K-Means segmentation, and a separate BG/NBD repeat-purchase model." />
      <div className="bg-white border border-slate-200 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
        <SegmentedControl<ModelId> ariaLabel="Select model to inspect" value={inspectedModelId} onChange={setInspectedModelId}
          options={MODEL_LIST.map(model => ({ value: model.id, label: model.shortName }))} />
        {isClassifier && (inspectedModelId === activeModelId
          ? <span className="text-xs font-semibold text-[#16A34A]">Primary churn classifier</span>
          : <button type="button" onClick={() => switchPrimaryModel(inspectedModelId)} className="px-3.5 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg">Set {inspected.shortName} as Primary</button>)}
      </div>
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <KpiStatCard label="Artifact Runtime" value={status?.health ?? "Checking"} subtext={inspected.algorithmFamily} />
        <KpiStatCard label="Available Results" value={`${available.length} / ${results.length}`} subtext="Current invoice analysis only" />
        <KpiStatCard label={isClassifier ? "Mean Churn Probability" : "Model Role"} value={isClassifier ? formatPercent(mean(probabilities)) : inspected.role === "segmentation" ? "Segmentation" : "Repeat purchase"} subtext={isClassifier ? "Available classifier results only" : "Not used as a churn classifier"} />
        <KpiStatCard label="Artifact Horizon" value={status?.horizon_days ? `${formatNumber(status.horizon_days)} days` : "Not applicable"} subtext={isClassifier ? `Artifact decision threshold: ${formatPercent(status?.threshold)}` : "Separate model output contract"} />
      </section>
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <h2 className="text-base font-semibold text-[#101828]">{inspected.name}</h2>
          <p className="text-xs text-slate-600 leading-relaxed">{inspected.description}</p>
          <p className="text-xs text-slate-500 break-all">Artifact version: {status?.model_version ?? "Not loaded"}</p>
          {(status?.error || status?.warning) && <p className="text-xs text-amber-800 leading-relaxed">{status.error || status.warning}</p>}
          {status?.info && <p className="text-xs text-slate-600 leading-relaxed">{status.info}</p>}
          {inspectedModelId === "bgnbd_improved" && <p className="text-xs text-slate-600">BG/NBD runs independently for every customer. P(alive) and expected purchases for 30, 60 and 90 days are shown in Customer Details; this model never drives churn.</p>}
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-5 space-y-3">
          <h2 className="text-base font-semibold text-[#101828]">Prediction limitations</h2>
          <p className="text-xs text-slate-600 leading-relaxed">Only the two classifier artifacts produce churn probabilities; segmentation and repeat-purchase outputs keep their own roles. Missing required inputs remain unavailable.</p>
          <p className="text-xs text-slate-600 leading-relaxed">{inferenceResponse
            ? <>Feature pipeline: {inferenceResponse.feature_version}. {inferenceResponse.diagnostics.training_parity_verified
              ? <>Numerical parity verified on the preserved training snapshots. {inferenceResponse.diagnostics.training_parity_scope}</>
              : <>Numerical parity with training has not been verified for this saved analysis. Recalculate the saved workbook to use the current pipeline.</>}
            </>
            : "Upload or restore an analysis to inspect its feature pipeline and verification status."}</p>
          <p className="text-xs text-slate-600 leading-relaxed">Accuracy, F1, ROC-AUC, confusion matrices, and individual feature contributions are not computed from unlabeled invoices. The previous demonstration metrics are no longer displayed.</p>
        </div>
      </section>
      <section className="bg-white border border-slate-200 rounded-xl overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200"><h2 className="text-base font-semibold text-[#101828]">Four-Model Runtime & Results</h2></div>
        <div className="overflow-x-auto"><table className="w-full text-left text-xs">
          <thead className="bg-[#F8FAFC] text-slate-600"><tr>{["Model", "Role", "Runtime", "Available / Total", "Primary Churn"].map(label => <th key={label} className="px-4 py-3">{label}</th>)}</tr></thead>
          <tbody className="divide-y divide-slate-100">{MODEL_LIST.map(model => {
            const runtime = modelStatuses.find(row => row.model_id === model.id);
            const rows = scoredCustomers.flatMap(customer => customer.modelResults.filter(row => row.model_id === model.id));
            const classifierId = model.id === "random_forest" || model.id === "deep_learning_ftt" ? model.id : null;
            return <tr key={model.id} className={model.id === activeModelId ? "bg-blue-50/40" : ""}>
              <td className="px-4 py-3"><button className="font-semibold text-[#2563EB]" onClick={() => setInspectedModelId(model.id)}>{model.name}</button></td>
              <td className="px-4 py-3">{model.algorithmFamily}</td><td className="px-4 py-3">{runtime?.health ?? "Checking"}</td>
              <td className="px-4 py-3 font-mono-tabular">{rows.filter(row => row.status === "available").length} / {rows.length}</td>
              <td className="px-4 py-3">{classifierId ? classifierId === activeModelId ? "Primary" : <button onClick={() => switchPrimaryModel(classifierId)} className="text-[#2563EB] font-medium">Activate</button> : "Not applicable"}</td>
            </tr>;
          })}</tbody>
        </table></div>
      </section>
    </div>
  );
};
