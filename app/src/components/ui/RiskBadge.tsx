import React from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import { RiskLevel } from "../../types/cirp";

interface RiskBadgeProps {
  level: RiskLevel | "Unavailable";
  compact?: boolean;
}

export const RiskBadge: React.FC<RiskBadgeProps> = ({ level, compact = false }) => {
  if (level === "Unavailable") {
    return <span className="text-xs font-semibold text-slate-500 whitespace-nowrap">Unavailable</span>;
  }
  if (level === "High") {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#DC2626] whitespace-nowrap">
        <ShieldAlert className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>{compact ? "High" : "High Risk"}</span>
      </span>
    );
  }

  if (level === "Medium") {
    return (
      <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#D97706] whitespace-nowrap">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
        <span>{compact ? "Medium" : "Medium Risk"}</span>
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#16A34A] whitespace-nowrap">
      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span>{compact ? "Low" : "Low Risk"}</span>
    </span>
  );
};
