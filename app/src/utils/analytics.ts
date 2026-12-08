type MaybeNumber = number | null | undefined;

export function mean(values: MaybeNumber[]): number | null {
  const known = values.filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  return known.length ? known.reduce((total, value) => total + value / known.length, 0) : null;
}

export function sumKnown(values: MaybeNumber[]): number | null {
  const known = values.filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  return known.length ? known.reduce((total, value) => total + value, 0) : null;
}

export function formatNumber(value: MaybeNumber, decimals = 0): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toLocaleString("en-US", { minimumFractionDigits: decimals, maximumFractionDigits: decimals })
    : "—";
}

export function formatPercent(value: MaybeNumber, decimals = 1): string {
  return typeof value === "number" && Number.isFinite(value) ? `${formatNumber(value * 100, decimals)}%` : "—";
}

export function compareNullable(a: number | null, b: number | null, direction: "asc" | "desc"): number {
  if (a === null) return b === null ? 0 : 1;
  if (b === null) return -1;
  return direction === "asc" ? a - b : b - a;
}
