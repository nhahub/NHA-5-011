import React from "react";

interface KpiStatCardProps {
  label: string;
  value: string;
  subtext: string;
  delta?: {
    text: string;
    tone: "positive" | "negative" | "neutral";
  };
  onClick?: () => void;
}

export const KpiStatCard: React.FC<KpiStatCardProps> = ({
  label,
  value,
  subtext,
  delta,
  onClick,
}) => {
  const toneClass =
    delta?.tone === "positive"
      ? "text-[#16A34A]"
      : delta?.tone === "negative"
      ? "text-[#DC2626]"
      : "text-slate-600";

  const Wrapper = onClick ? "button" : "div";

  return (
    <Wrapper
      type={onClick ? "button" : undefined}
      onClick={onClick}
      className={`w-full text-left bg-white border border-slate-200 rounded-xl p-5 transition-colors duration-150 ${
        onClick
          ? "hover:border-slate-300 hover:bg-slate-50/40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB]"
          : ""
      }`}
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium text-slate-600">{label}</span>
        {delta && (
          <span className={`text-xs font-medium font-mono-tabular whitespace-nowrap ${toneClass}`}>
            {delta.text}
          </span>
        )}
      </div>
      <div className="mt-2.5 text-[28px] leading-tight font-bold tracking-tight text-[#101828] font-mono-tabular">
        {value}
      </div>
      <p className="mt-1.5 text-xs text-slate-500 leading-relaxed">{subtext}</p>
    </Wrapper>
  );
};
