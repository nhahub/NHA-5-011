import React from "react";
import { useCirp } from "../../context/CirpContext";

interface PageHeaderProps {
  title: string;
  subtitle: string;
  actions?: React.ReactNode;
  breadcrumb?: React.ReactNode;
}

export const PageHeader: React.FC<PageHeaderProps> = ({
  title,
  subtitle,
  actions,
  breadcrumb,
}) => {
  const { activeModel, datasetMeta, scoredCustomers } = useCirp();

  return (
    <div className="flex flex-col gap-3 md:flex-row md:items-end md:justify-between pb-5 border-b border-slate-200">
      <div className="min-w-0">
        {breadcrumb && <div className="mb-2">{breadcrumb}</div>}
        <h1 className="text-2xl font-bold tracking-tight text-[#101828]">{title}</h1>
        <p className="mt-1 text-sm text-slate-600 max-w-2xl">{subtitle}</p>
        <div className="mt-2 flex flex-wrap items-center gap-2 text-xs text-slate-500">
          <span className="font-medium text-slate-700">
            {datasetMeta.sourceType === "empty" ? "No invoice file loaded" : `Uploaded Data: ${datasetMeta.name}`}
          </span>
          <span aria-hidden="true">·</span>
          <span className="font-mono-tabular">{scoredCustomers.length} customers · {datasetMeta.rowCount} invoice lines</span>
          <span aria-hidden="true">·</span>
          <span>
            Primary Model: <strong className="font-medium text-[#101828]">{activeModel.name}</strong>
          </span>
        </div>
      </div>
      {actions && <div className="flex items-center gap-2.5 shrink-0">{actions}</div>}
    </div>
  );
};
