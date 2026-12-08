import React, { useState } from "react";
import { CheckCircle2, X } from "lucide-react";
import { CirpProvider, useCirp } from "./context/CirpContext";
import { Sidebar } from "./components/layout/Sidebar";
import { TopBar } from "./components/layout/TopBar";
import { OverviewPage } from "./pages/OverviewPage";
import { ChurnAnalysisPage } from "./pages/ChurnAnalysisPage";
import { CustomerExplorerPage } from "./pages/CustomerExplorerPage";
import { CustomerDetailsPage } from "./pages/CustomerDetailsPage";
import { SegmentationPage } from "./pages/SegmentationPage";
import { ModelInsightsPage } from "./pages/ModelInsightsPage";
import { DataManagementPage } from "./pages/DataManagementPage";
import { DatabaseHistoryPage } from "./pages/DatabaseHistoryPage";
import { PredictionHistoryPage } from "./pages/PredictionHistoryPage";
import { SettingsPage } from "./pages/SettingsPage";
import { HelpPage } from "./pages/HelpPage";
import { AnalysisNotice } from "./components/ui/AnalysisNotice";

const CirpWorkspace: React.FC = () => {
  const { activePage, toastMessage, dismissToast } = useCirp();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const renderPage = () => {
    switch (activePage) {
      case "overview":
        return <OverviewPage />;
      case "churn-analysis":
        return <ChurnAnalysisPage />;
      case "customers":
        return <CustomerExplorerPage />;
      case "customer-detail":
        return <CustomerDetailsPage />;
      case "segmentation":
        return <SegmentationPage />;
      case "model-insights":
        return <ModelInsightsPage />;
      case "data-management":
        return <DataManagementPage />;
      case "database-history":
        return <DatabaseHistoryPage />;
      case "prediction-history":
        return <PredictionHistoryPage />;
      case "settings":
        return <SettingsPage />;
      case "help":
        return <HelpPage />;
      default:
        return <OverviewPage />;
    }
  };

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#101828] flex">
      <Sidebar
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        <TopBar onOpenMobileMenu={() => setMobileMenuOpen(true)} />

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1380px] w-full mx-auto">
          <AnalysisNotice />
          {renderPage()}
        </main>
      </div>

      {toastMessage && (
        <div
          role="status"
          className="fixed bottom-5 right-5 z-50 max-w-sm bg-[#101828] text-white px-4 py-3 rounded-xl shadow-lg border border-slate-700 flex items-center gap-3 text-xs"
        >
          <CheckCircle2 className="w-4 h-4 text-[#16A34A] shrink-0" />
          <span className="flex-1 leading-relaxed">{toastMessage}</span>
          <button
            type="button"
            onClick={dismissToast}
            aria-label="Dismiss notification"
            className="text-slate-400 hover:text-white"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
};

export default function App() {
  return (
    <CirpProvider>
      <CirpWorkspace />
    </CirpProvider>
  );
}
