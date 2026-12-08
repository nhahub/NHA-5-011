import React, { useMemo } from "react";
import { CheckCircle2, CircleHelp, RotateCcw } from "lucide-react";
import { useCirp } from "../context/CirpContext";
import { CLASSIFIER_MODELS } from "../data/models";
import { mapInferenceCustomers } from "../utils/modelResults";
import { formatPercent, mean } from "../utils/analytics";
import { PageHeader } from "../components/ui/PageHeader";

export const SettingsPage: React.FC = () => {
  const {
    activeModelId,
    switchPrimaryModel,
    riskThresholds,
    updateRiskThresholds,
    inferenceResponse,
    modelStatuses,
    datasetMeta,
    clearDataset,
    isProcessingUpload,
    alertPrefs,
    setAlertPrefs,
    setActivePage,
  } = useCirp();

  // Switch between classifier results already returned by the real registry.
  const modelPreviews = useMemo(() => {
    return CLASSIFIER_MODELS.map((model) => {
      const scored = inferenceResponse ? mapInferenceCustomers(inferenceResponse, model.id, riskThresholds) : [];
      const highCount = scored.filter((c) => c.riskLevel === "High").length;
      const avgProb = mean(scored.map(customer => customer.churnProbability));
      return {
        model,
        highCount,
        avgChurnPct: formatPercent(avgProb),
        available: scored.filter(customer => customer.churnProbability !== null).length,
        runtime: modelStatuses.find(row => row.model_id === model.id),
      };
    });
  }, [inferenceResponse, modelStatuses, riskThresholds]);

  return (
    <div className="space-y-6">
      <PageHeader
        title="Settings"
        subtitle="Switch the primary ML model used across CIRP, calibrate churn risk thresholds, and manage workspace data."
      />

      {/* Help & Reference */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="flex items-start gap-3">
          <CircleHelp className="w-5 h-5 text-[#2563EB] shrink-0 mt-0.5" aria-hidden="true" />
          <div>
            <h2 className="text-base font-semibold text-[#101828]">Help & Reference</h2>
            <p className="text-xs text-slate-500 mt-0.5">Open the data dictionary, segment meanings, and model guide.</p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => setActivePage("help")}
          className="px-3.5 py-2 text-xs font-medium text-white bg-[#2563EB] rounded-lg inline-flex items-center gap-1.5 self-start sm:self-auto"
        >
          <CircleHelp className="w-3.5 h-3.5" /> Open Help
        </button>
      </section>

      {/* Primary ML Model Switcher */}
      <section className="bg-white border border-slate-200 rounded-xl p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-4 border-b border-slate-100">
          <div>
            <h2 className="text-base font-semibold text-[#101828]">
              Primary Churn Prediction Model Switcher
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
               Select Random Forest or Deep Learning for churn scores. K-Means always handles segmentation;
               BG/NBD runs separately and is never converted into a churn score.
            </p>
          </div>
          <span className="text-xs font-mono-tabular text-slate-500">4 artifacts · 2 churn classifiers</span>
        </div>

        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
          {modelPreviews.map(({ model, highCount, avgChurnPct, available, runtime }) => {
            const isSelected = model.id === activeModelId;
            return (
              <div
                key={model.id}
                className={`rounded-xl border p-4 transition-colors flex flex-col justify-between gap-4 ${
                  isSelected
                    ? "border-[#2563EB] bg-blue-50/35"
                    : "border-slate-200 bg-white hover:border-slate-300"
                }`}
              >
                <div>
                  <div className="flex items-start justify-between gap-3">
                    <div>
                      <div className="text-sm font-semibold text-[#101828]">{model.name}</div>
                      <div className="text-xs text-slate-500 mt-0.5">{model.algorithmFamily}</div>
                    </div>

                    <button
                      type="button"
                      role="switch"
                      aria-checked={isSelected}
                      onClick={() => switchPrimaryModel(model.id)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 inline-flex items-center gap-1.5 ${
                        isSelected
                          ? "bg-[#2563EB] text-white"
                          : "bg-slate-100 text-[#101828] hover:bg-slate-200"
                      }`}
                    >
                      {isSelected && <CheckCircle2 className="w-3.5 h-3.5" />}
                      <span>{isSelected ? "Active Primary" : "Switch to Model"}</span>
                    </button>
                  </div>

                  <p className="mt-2.5 text-xs text-slate-600 leading-relaxed">
                    {model.description}
                  </p>
                </div>

                <div className="pt-3 border-t border-slate-200/70 grid grid-cols-4 gap-2 text-xs">
                  <div>
                    <div className="text-[11px] text-slate-500">Runtime</div>
                    <div className="font-mono-tabular font-semibold text-[#101828]">
                      {runtime?.health ?? "Checking"}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Scored</div>
                    <div className="font-mono-tabular font-semibold text-[#101828]">
                      {available}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">Pred. Churn</div>
                    <div className="font-mono-tabular font-semibold text-[#101828]">
                      {avgChurnPct}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-slate-500">High-Risk</div>
                    <div className="font-mono-tabular font-semibold text-[#DC2626]">
                      {highCount} accts
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Risk Threshold Calibration & Alerts */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5">
          <h2 className="text-base font-semibold text-[#101828]">Risk Tier Thresholds</h2>
          <p className="text-xs text-slate-500 mt-0.5 mb-5">
             Adjust display tiers only; this does not alter probabilities, artifact decision thresholds, or model calibration.
          </p>

          <div className="space-y-5">
            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <label htmlFor="high-threshold" className="font-medium text-[#101828]">
                  High Risk Minimum Probability
                </label>
                <span className="font-mono-tabular font-semibold text-[#DC2626]">
                  &ge; {riskThresholds.high}%
                </span>
              </div>
              <input
                id="high-threshold"
                type="range"
                min={45}
                max={85}
                step={1}
                value={riskThresholds.high}
                onChange={(e) =>
                  updateRiskThresholds({
                    high: Number(e.target.value),
                    medium: riskThresholds.medium,
                  })
                }
                className="w-full accent-[#2563EB]"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <label htmlFor="medium-threshold" className="font-medium text-[#101828]">
                  Medium Risk Minimum Probability
                </label>
                <span className="font-mono-tabular font-semibold text-[#D97706]">
                  {riskThresholds.medium}% – {riskThresholds.high - 1}%
                </span>
              </div>
              <input
                id="medium-threshold"
                type="range"
                min={15}
                max={Math.max(20, riskThresholds.high - 5)}
                step={1}
                value={riskThresholds.medium}
                onChange={(e) =>
                  updateRiskThresholds({
                    high: riskThresholds.high,
                    medium: Number(e.target.value),
                  })
                }
                className="w-full accent-[#2563EB]"
              />
            </div>

            <div className="pt-3 border-t border-slate-100 flex items-center justify-between text-xs">
              <span className="text-slate-500">
                Low Risk applies automatically below {riskThresholds.medium}%.
              </span>
              <button
                type="button"
                onClick={() => updateRiskThresholds({ high: 65, medium: 35 })}
                className="text-[#2563EB] font-medium hover:underline"
              >
                Reset Defaults (65% / 35%)
              </button>
            </div>
          </div>
        </div>

        {/* Alert Preferences & Data Reset */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-5 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-[#101828]">
              Alert Rules & Dataset Management
            </h2>
            <p className="text-xs text-slate-500 mt-0.5 mb-4">
              Configure operational notifications and manage active dataset state
            </p>

            <div className="divide-y divide-slate-100">
              <label className="py-3 flex items-center justify-between gap-4 cursor-pointer">
                <div>
                  <div className="text-xs font-semibold text-[#101828]">
                    High-Risk Cohort Spike Alerts
                  </div>
                  <div className="text-[11px] text-slate-500">
                    Notify when High-Risk accounts exceed 25% of total customer base
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={alertPrefs.highRiskSpikeAlert}
                  onChange={(e) =>
                    setAlertPrefs((p) => ({ ...p, highRiskSpikeAlert: e.target.checked }))
                  }
                  className="w-4 h-4 accent-[#2563EB]"
                />
              </label>

              <label className="py-3 flex items-center justify-between gap-4 cursor-pointer">
                <div>
                  <div className="text-xs font-semibold text-[#101828]">
                    Excel Invoice Pipeline Digest
                  </div>
                  <div className="text-[11px] text-slate-500">
                    Record notification summary whenever uploaded files are transformed
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={alertPrefs.batchUploadDigest}
                  onChange={(e) =>
                    setAlertPrefs((p) => ({ ...p, batchUploadDigest: e.target.checked }))
                  }
                  className="w-4 h-4 accent-[#2563EB]"
                />
              </label>

              <label className="py-3 flex items-center justify-between gap-4 cursor-pointer">
                <div>
                  <div className="text-xs font-semibold text-[#101828]">
                    Model Comparison Variance Notice
                  </div>
                  <div className="text-[11px] text-slate-500">
                    Highlight when switching models shifts predicted churn by more than 3%
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={alertPrefs.modelDriftNotice}
                  onChange={(e) =>
                    setAlertPrefs((p) => ({ ...p, modelDriftNotice: e.target.checked }))
                  }
                  className="w-4 h-4 accent-[#2563EB]"
                />
              </label>
            </div>
          </div>

          <div className="mt-4 pt-4 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs text-slate-600">
              Current Dataset:{" "}
              <strong className="text-[#101828]">{datasetMeta.name}</strong>
            </div>
            {datasetMeta.sourceType === "uploaded" && (
              <button
                type="button"
                onClick={clearDataset}
                disabled={isProcessingUpload}
                className="px-3.5 py-1.5 text-xs font-medium text-[#101828] bg-slate-100 rounded-lg hover:bg-slate-200 inline-flex items-center gap-1.5"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Clear Saved Data / Start Over</span>
              </button>
            )}
          </div>
        </div>
      </section>
    </div>
  );
};
