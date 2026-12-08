import React, { createContext, useContext, useEffect, useMemo, useRef, useState } from "react";
import { MODEL_LIST, ML_MODELS } from "../data/models";
import {
  AlertPreferences,
  AnalysisDateMode,
  AnalysisDateOptions,
  ChurnModelId,
  CustomerSegment,
  DatasetMetadata,
  ModelDefinition,
  ModelStatusRecord,
  InvoiceInferenceResponse,
  NavPage,
  NotificationItem,
  RawCustomerRecord,
  RiskLevel,
  RiskThresholds,
  ScoredCustomer,
  SavedAnalysisSummary,
} from "../types/cirp";
import { getModelStatuses, runInvoiceInference, getLatestSavedAnalysis, getSavedAnalyses, getSavedAnalysis, clearSavedAnalyses, recalculateSavedAnalysis } from "../services/modelApi";
import { mapInferenceCustomers } from "../utils/modelResults";

interface CirpContextValue {
  activePage: NavPage;
  setActivePage: (page: NavPage) => void;
  selectedCustomerId: string | null;
  openCustomerDetails: (customerId: string) => void;
  explorerRiskFilter: RiskLevel | "Unavailable" | "All";
  setExplorerRiskFilter: (risk: RiskLevel | "Unavailable" | "All") => void;
  explorerSegmentFilter: CustomerSegment | "All";
  setExplorerSegmentFilter: (segment: CustomerSegment | "All") => void;
  activeModelId: ChurnModelId;
  activeModel: ModelDefinition;
  switchPrimaryModel: (modelId: ChurnModelId) => void;
  riskThresholds: RiskThresholds;
  updateRiskThresholds: (thresholds: RiskThresholds) => void;
  rawCustomers: RawCustomerRecord[];
  scoredCustomers: ScoredCustomer[];
  datasetMeta: DatasetMetadata;
  inferenceResponse: InvoiceInferenceResponse | null;
  modelStatuses: ModelStatusRecord[];
  uploadDatasetFile: (file: File, dateOptions?: AnalysisDateOptions) => Promise<void>;
  recalculateAnalysis: (dateOptions?: AnalysisDateOptions) => Promise<void>;
  clearDataset: () => void;
  isProcessingUpload: boolean;
  isRestoringAnalysis: boolean;
  isRecalculating: boolean;
  savedAnalyses: SavedAnalysisSummary[];
  isLoadingHistory: boolean;
  restoringAnalysisId: number | null;
  activeSavedAnalysisId: number | null;
  historyError: string | null;
  refreshSavedAnalyses: () => Promise<void>;
  restoreSavedAnalysis: (id: number) => Promise<void>;
  clearHistoryError: () => void;
  uploadError: string | null;
  clearUploadError: () => void;
  notifications: NotificationItem[];
  markAllNotificationsRead: () => void;
  alertPrefs: AlertPreferences;
  setAlertPrefs: React.Dispatch<React.SetStateAction<AlertPreferences>>;
  toastMessage: string | null;
  dismissToast: () => void;
}

export const CirpContext = createContext<CirpContextValue | null>(null);

const EMPTY_DATASET_METADATA: DatasetMetadata = {
  sourceType: "empty",
  name: "No invoice file loaded",
  uploadedAt: "",
  rowCount: 0,
  columnCount: null,
  qualityScore: null,
  missingValuesCount: null,
  duplicateIdsCount: null,
  outlierCount: null,
  columnMappings: [],
  transformationSteps: [],
};

export const CirpProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activePage, setActivePageState] = useState<NavPage>("overview");
  const [selectedCustomerId, setSelectedCustomerId] = useState<string | null>(null);
  const [explorerRiskFilter, setExplorerRiskFilter] = useState<RiskLevel | "Unavailable" | "All">("All");
  const [explorerSegmentFilter, setExplorerSegmentFilter] = useState<CustomerSegment | "All">("All");
  const [activeModelId, setActiveModelId] = useState<ChurnModelId>("random_forest");
  const [riskThresholds, setRiskThresholds] = useState<RiskThresholds>({ high: 65, medium: 35 });

  const [rawCustomers, setRawCustomers] = useState<RawCustomerRecord[]>([]);
  const [datasetMeta, setDatasetMeta] = useState<DatasetMetadata>(EMPTY_DATASET_METADATA);
  const [inferenceResponse, setInferenceResponse] = useState<InvoiceInferenceResponse | null>(null);
  const [modelStatuses, setModelStatuses] = useState<ModelStatusRecord[]>([]);
  const [isProcessingUpload, setIsProcessingUpload] = useState(false);
  const [isRestoringAnalysis, setIsRestoringAnalysis] = useState(true);
  const [isRecalculating, setIsRecalculating] = useState(false);
  const [savedAnalyses, setSavedAnalyses] = useState<SavedAnalysisSummary[]>([]);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [restoringAnalysisId, setRestoringAnalysisId] = useState<number | null>(null);
  const [activeSavedAnalysisId, setActiveSavedAnalysisId] = useState<number | null>(null);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [toastMessage, setToastMessage] = useState<string | null>(null);
  const uploadInProgress = useRef(false);
  const hasUploadedAnalysis = useRef(false);

  const [alertPrefs, setAlertPrefs] = useState<AlertPreferences>({
    highRiskSpikeAlert: true,
    batchUploadDigest: true,
    modelDriftNotice: false,
  });

  const [notifications, setNotifications] = useState<NotificationItem[]>([]);

  useEffect(() => {
    let ignore = false;
    getModelStatuses()
      .then((statuses) => {
        if (!ignore && !hasUploadedAnalysis.current) setModelStatuses(statuses);
      })
      .catch(() => {
        if (ignore || hasUploadedAnalysis.current) return;
        setModelStatuses(MODEL_LIST.map(({ id }) => ({
          model_id: id,
          model_version: "unavailable",
          status: "unavailable",
          health: "unavailable",
          threshold: null,
          horizon_days: null,
          warning: null,
          error: "The local model runtime is unavailable.",
        })));
      });
    return () => { ignore = true; };
  }, []);

  const activeModel = useMemo(() => {
    const definition = ML_MODELS[activeModelId];
    const status = modelStatuses.find((row) => row.model_id === activeModelId);
    return { ...definition, status: status?.health, modelVersion: status?.model_version,
      threshold: status?.threshold, horizonDays: status?.horizon_days, warning: status?.warning, error: status?.error };
  }, [activeModelId, modelStatuses]);

  const scoredCustomers = useMemo(() => {
    return inferenceResponse
      ? mapInferenceCustomers(inferenceResponse, activeModelId, riskThresholds)
      : [];
  }, [inferenceResponse, activeModelId, riskThresholds]);

  const showToast = (msg: string) => {
    setToastMessage(msg);
    setTimeout(() => {
      setToastMessage((prev) => (prev === msg ? null : prev));
    }, 4000);
  };

  const refreshSavedAnalyses = async () => {
    setIsLoadingHistory(true);
    try {
      const rows = await getSavedAnalyses();
      setSavedAnalyses(rows);
      setHistoryError(null);
    } catch (err: unknown) {
      setHistoryError(err instanceof Error ? err.message : "Unable to read the saved analysis history.");
    } finally {
      setIsLoadingHistory(false);
    }
  };

  const restoreSavedAnalysis = async (id: number) => {
    if (uploadInProgress.current) return;
    setRestoringAnalysisId(id);
    setHistoryError(null);
    try {
      const saved = await getSavedAnalysis(id);
      const uploadedAt = new Date(saved.createdAt).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
      applyAnalysisResponse(saved.response, uploadedAt, saved.analysisMode, saved.requestedDate);
      setActiveSavedAnalysisId(saved.id);
      showToast(`Restored the saved analysis: ${saved.sourceFile}.`);
    } catch (err: unknown) {
      setHistoryError(err instanceof Error ? err.message : "Unable to restore this saved analysis.");
    } finally {
      setRestoringAnalysisId(null);
    }
  };

  const setActivePage = (page: NavPage) => {
    setActivePageState(page);
    if (page !== "customer-detail") {
      setSelectedCustomerId(null);
    }
  };

  const openCustomerDetails = (customerId: string) => {
    setSelectedCustomerId(customerId);
    setActivePageState("customer-detail");
  };

  const switchPrimaryModel = (modelId: ChurnModelId) => {
    if (modelId !== "random_forest" && modelId !== "deep_learning_ftt") return;
    if (modelId === activeModelId) return;
    setActiveModelId(modelId);
    const chosen = ML_MODELS[modelId];
    setNotifications((prev) => [
      {
        id: `notif-model-${Date.now()}`,
        title: `Primary Model Switched to ${chosen.shortName}`,
        detail: inferenceResponse
          ? `Showing the ${chosen.name} results from the current invoice analysis.`
          : `The ${chosen.name} classifier is selected. Upload invoices to score customers.`,
        timestamp: "Just now",
        category: "model",
        read: false,
        targetPage: "model-insights",
      },
      ...prev,
    ]);
    showToast(`Primary churn classifier: ${chosen.name}.`);
  };

  const updateRiskThresholds = (thresholds: RiskThresholds) => {
    const cleanHigh = Math.max(40, Math.min(90, thresholds.high));
    const cleanMedium = Math.max(10, Math.min(cleanHigh - 5, thresholds.medium));
    setRiskThresholds({ high: cleanHigh, medium: cleanMedium });
  };

  const applyAnalysisResponse = (
    response: InvoiceInferenceResponse,
    uploadedAt: string,
    analysisMode: AnalysisDateMode,
    requestedDate: string | null,
  ) => {
    hasUploadedAnalysis.current = true;
    setInferenceResponse(response);
    setSelectedCustomerId(null);
    setModelStatuses(response.model_statuses);
    setRawCustomers(response.customers.map(({ customer_id }) => ({ customerId: customer_id })));
    setDatasetMeta({
      sourceType: "uploaded",
      name: response.source_file,
      uploadedAt,
      rowCount: response.invoice_rows,
      columnCount: null,
      qualityScore: null,
      missingValuesCount: response.diagnostics.unavailable_features.length,
      duplicateIdsCount: null,
      outlierCount: null,
      columnMappings: [],
      analysisDate: response.analysis_date,
      analysisMode,
      analysisRequestedDate: requestedDate,
      featureVersion: response.feature_version,
      diagnostics: response.diagnostics,
      modelStatuses: response.model_statuses,
      transformationSteps: [
        { step: 1, title: "Invoice rows validated", status: "completed", detail: `${response.invoice_rows} invoice rows accepted from Excel.` },
        { step: 2, title: "Customer features prepared", status: "completed", detail: `${response.customer_count} customers summarized using ${response.feature_version}.` },
        { step: 3, title: "Existing models evaluated", status: "completed", detail: "Four existing artifacts evaluated; no model training was run." },
        { step: 4, title: "Input limitations reported", status: response.diagnostics.unavailable_features.length ? "warning" : "completed", detail: response.diagnostics.unavailable_features.length ? `Missing features: ${response.diagnostics.unavailable_features.join(", " )}.` : "No required model features are missing." },
      ],
    });
    setExplorerRiskFilter("All");
    setExplorerSegmentFilter("All");
  };

  useEffect(() => {
    let ignore = false;
    getLatestSavedAnalysis()
      .then((saved) => {
        if (ignore || !saved || hasUploadedAnalysis.current || uploadInProgress.current) return;
        const uploadedAt = new Date(saved.createdAt).toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
        applyAnalysisResponse(saved.response, uploadedAt, saved.analysisMode, saved.requestedDate);
        setActiveSavedAnalysisId(saved.id);
        showToast(`Restored the last saved analysis: ${saved.sourceFile}.`);
      })
      .catch(() => {
        // The saved analysis is optional; keep the empty state if it cannot be read.
      })
      .finally(() => {
        if (!ignore) setIsRestoringAnalysis(false);
      });
    return () => { ignore = true; };
    // Hydrate once on mount using the latest saved analysis.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    let ignore = false;
    getSavedAnalyses()
      .then((rows) => {
        if (!ignore) {
          setSavedAnalyses(rows);
          setHistoryError(null);
        }
      })
      .catch((err: unknown) => {
        if (!ignore) setHistoryError(err instanceof Error ? err.message : "Unable to read the saved analysis history.");
      })
      .finally(() => {
        if (!ignore) setIsLoadingHistory(false);
      });
    return () => { ignore = true; };
  }, []);

  const requestedAnalysisDate = (mode: AnalysisDateMode, response: InvoiceInferenceResponse, customDate?: string): string | null =>
    mode === "custom" ? (customDate?.trim() || null) : mode === "today" ? response.analysis_date : null;

  const uploadDatasetFile = async (file: File, dateOptions?: AnalysisDateOptions) => {
    if (uploadInProgress.current) return;
    uploadInProgress.current = true;
    setIsProcessingUpload(true);
    setUploadError(null);
    try {
      const response = await runInvoiceInference(file, dateOptions);
      const currentTime = new Date().toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
      const requestedMode = dateOptions?.mode ?? "latest";
      applyAnalysisResponse(response, currentTime, requestedMode, requestedAnalysisDate(requestedMode, response, dateOptions?.customDate));
      void refreshSavedAnalyses();
      if (response.deduplicated) {
        showToast(`This workbook was already analysed for this date. Showing the saved result; no duplicate was added.`);
      } else {
        setNotifications((prev) => [
          {
            id: `notif-upload-${Date.now()}`,
            title: `Invoice analysis ready: ${response.source_file}`,
            detail: `${response.customer_count} customers scored against the four existing model artifacts.`,
            timestamp: "Just now",
            category: "data",
            read: false,
            targetPage: "customers",
          },
          ...prev,
        ]);
        showToast(`Analysed ${response.invoice_rows} invoice rows across ${response.customer_count} customers.`);
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Unable to analyse this Excel invoice file.";
      setUploadError(message);
    } finally {
      uploadInProgress.current = false;
      setIsProcessingUpload(false);
    }
  };

  const recalculateAnalysis = async (dateOptions?: AnalysisDateOptions) => {
    if (uploadInProgress.current) return;
    uploadInProgress.current = true;
    setIsRecalculating(true);
    setUploadError(null);
    try {
      const response = await recalculateSavedAnalysis(dateOptions);
      const currentTime = new Date().toLocaleTimeString("en-US", { hour: "2-digit", minute: "2-digit" });
      const requestedMode = dateOptions?.mode ?? "latest";
      applyAnalysisResponse(response, currentTime, requestedMode, requestedAnalysisDate(requestedMode, response, dateOptions?.customDate));
      void refreshSavedAnalyses();
      if (response.deduplicated) {
        showToast(`The saved workbook is already analysed for this date. Showing the existing result; no duplicate was added.`);
      } else {
        setNotifications((prev) => [
          {
            id: `notif-recalc-${Date.now()}`,
            title: `Invoice analysis recalculated: ${response.source_file}`,
            detail: `${response.customer_count} customers re-scored as of ${response.analysis_date?.slice(0, 10) ?? "the latest valid invoice date"}.`,
            timestamp: "Just now",
            category: "data",
            read: false,
            targetPage: "data-management",
          },
          ...prev,
        ]);
        showToast(`Recalculated ${response.invoice_rows} invoice rows as of ${response.analysis_date?.slice(0, 10) ?? "the latest valid invoice date"}.`);
      }
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Unable to recalculate the saved workbook.";
      setUploadError(message);
    } finally {
      uploadInProgress.current = false;
      setIsRecalculating(false);
    }
  };

  const clearDataset = () => {
    if (uploadInProgress.current) return;
    hasUploadedAnalysis.current = false;
    setSelectedCustomerId(null);
    setRawCustomers([]);
    setInferenceResponse(null);
    setDatasetMeta(EMPTY_DATASET_METADATA);
    setUploadError(null);
    setExplorerRiskFilter("All");
    setExplorerSegmentFilter("All");
    setSavedAnalyses([]);
    setActiveSavedAnalysisId(null);
    setHistoryError(null);
    void clearSavedAnalyses().catch(() => {
      // Local state is already cleared; the next save replaces any unreadable record.
    });
    showToast("The saved invoice analysis and results were cleared.");
  };

  const markAllNotificationsRead = () => {
    setNotifications((prev) => prev.map((n) => ({ ...n, read: true })));
  };

  return (
    <CirpContext.Provider
      value={{
        activePage,
        setActivePage,
        selectedCustomerId,
        openCustomerDetails,
        explorerRiskFilter,
        setExplorerRiskFilter,
        explorerSegmentFilter,
        setExplorerSegmentFilter,
        activeModelId,
        activeModel,
        switchPrimaryModel,
        riskThresholds,
        updateRiskThresholds,
        rawCustomers,
        scoredCustomers,
        datasetMeta,
        inferenceResponse,
        modelStatuses,
        uploadDatasetFile,
        recalculateAnalysis,
        clearDataset,
        isProcessingUpload,
        isRestoringAnalysis,
        isRecalculating,
        savedAnalyses,
        isLoadingHistory,
        restoringAnalysisId,
        activeSavedAnalysisId,
        historyError,
        refreshSavedAnalyses,
        restoreSavedAnalysis,
        clearHistoryError: () => setHistoryError(null),
        uploadError,
        clearUploadError: () => setUploadError(null),
        notifications,
        markAllNotificationsRead,
        alertPrefs,
        setAlertPrefs,
        toastMessage,
        dismissToast: () => setToastMessage(null),
      }}
    >
      {children}
    </CirpContext.Provider>
  );
};

export function useCirp(): CirpContextValue {
  const ctx = useContext(CirpContext);
  if (!ctx) {
    throw new Error("useCirp must be used inside CirpProvider");
  }
  return ctx;
}
