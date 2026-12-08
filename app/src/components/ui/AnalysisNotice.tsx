import React from "react";
import { useCirp } from "../../context/CirpContext";

export const AnalysisNotice: React.FC = () => {
  const { inferenceResponse, scoredCustomers, setActivePage, isRestoringAnalysis } = useCirp();
  const unavailable = scoredCustomers.filter(customer => customer.churnProbability === null).length;
  if (isRestoringAnalysis) return <div role="status" className="mb-5 rounded-lg border border-slate-200 bg-slate-50 px-4 py-3 text-xs text-slate-700">
    Restoring the last saved invoice analysis…
  </div>;
  if (!inferenceResponse) return <div role="status" className="mb-5 rounded-lg border border-blue-200 bg-blue-50 px-4 py-3 text-xs text-blue-900 flex flex-wrap items-center justify-between gap-3">
    <span>No invoice analysis loaded. Upload Excel to run the real model artifacts; no demonstration predictions are shown.</span>
    <button onClick={() => setActivePage("data-management")} className="font-semibold underline">Upload invoice Excel</button>
  </div>;
  if (inferenceResponse.diagnostics.training_parity_verified && unavailable === 0) return null;
  return <div role="status" className="mb-5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900 space-y-1 leading-relaxed">
    {!inferenceResponse.diagnostics.training_parity_verified && <p>Feature pipeline: {inferenceResponse.feature_version}. Numerical parity with training has not been verified.</p>}
    {unavailable > 0 && <p>{unavailable} customers have no result from the selected churn classifier. They remain Unavailable, not Low Risk.</p>}
  </div>;
};
