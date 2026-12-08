import React from "react";
import {
  Activity,
  CircleHelp,
  Cpu,
  Database,
  History,
  LayoutDashboard,
  Layers,
  Settings,
  TrendingUp,
  Users,
  X,
} from "lucide-react";
import { useCirp } from "../../context/CirpContext";
import { NavPage } from "../../types/cirp";

const LOGO_URL = new URL("../../assets/images/cirp_logo_brand.png", import.meta.url).href;

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

interface NavItem {
  id: NavPage;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "churn-analysis", label: "Churn Analysis", icon: Activity },
  { id: "customers", label: "Customer Explorer", icon: Users },
  { id: "segmentation", label: "Segmentation", icon: Layers },
  { id: "model-insights", label: "Model Insights", icon: Cpu },
  { id: "data-management", label: "Data Management", icon: Database },
  { id: "database-history", label: "Database History", icon: History },
  { id: "prediction-history", label: "Prediction History", icon: TrendingUp },
  { id: "settings", label: "Settings", icon: Settings },
  { id: "help", label: "Help & Reference", icon: CircleHelp },
];

export const Sidebar: React.FC<SidebarProps> = ({ mobileOpen, onCloseMobile }) => {
  const { activePage, setActivePage, activeModel, datasetMeta } = useCirp();

  const handleSelect = (id: NavPage) => {
    setActivePage(id);
    onCloseMobile();
  };

  const sidebarContent = (
    <div className="flex flex-col h-full bg-[#101828] text-slate-200 w-[252px] select-none">
      {/* Brand Header */}
      <div className="h-16 px-5 flex items-center justify-between border-b border-slate-800/90 shrink-0">
        <button
          type="button"
          onClick={() => handleSelect("overview")}
          className="flex items-center gap-2.5 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB] rounded-md"
        >
          <img src={LOGO_URL} alt="CIRP logo" className="w-9 h-9 object-contain shrink-0" />
          <div className="leading-tight">
            <div className="text-sm font-bold tracking-tight text-white font-display whitespace-nowrap">
              CIRP
            </div>
            <div className="text-[11px] text-slate-400 whitespace-nowrap">
              Retention Intelligence
            </div>
          </div>
        </button>

        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="lg:hidden p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-slate-800"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Navigation Links */}
      <nav aria-label="Primary Sidebar" className="flex-1 px-3 py-4 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isCurrent =
            activePage === item.id ||
            (item.id === "customers" && activePage === "customer-detail");

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => handleSelect(item.id)}
              aria-current={isCurrent ? "page" : undefined}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-[13.5px] font-medium transition-colors duration-150 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB] ${
                isCurrent
                  ? "bg-[#2563EB] text-white"
                  : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
              }`}
            >
              <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Active Engine & Data Context Footer */}
      <div className="px-4 py-4 border-t border-slate-800/90 text-xs space-y-2.5 bg-slate-900/50">
        <div>
          <div className="text-[11px] text-slate-400">Active Scoring Model</div>
          <button
            type="button"
            onClick={() => handleSelect("settings")}
            className="mt-0.5 text-left font-medium text-white hover:text-blue-300 transition-colors flex items-center justify-between w-full"
          >
            <span className="truncate">{activeModel.shortName}</span>
            <span className="text-[11px] text-blue-400 ml-2 shrink-0">Switch</span>
          </button>
        </div>
        <div>
          <div className="text-[11px] text-slate-400">Dataset Origin</div>
          <div className="mt-0.5 text-slate-200 font-medium truncate">
            {datasetMeta.name}
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop Fixed Sidebar */}
      <aside className="hidden lg:block shrink-0 border-r border-slate-800">
        <div className="sticky top-0 h-screen">{sidebarContent}</div>
      </aside>

      {/* Tablet & Mobile Overlay Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-950/50"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full">{sidebarContent}</div>
        </div>
      )}
    </>
  );
};
