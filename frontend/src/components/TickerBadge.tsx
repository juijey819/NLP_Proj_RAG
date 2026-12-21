import React from "react";
import { EmitenLogo } from "./EmitenLogo";
import { formatDeltaLabel } from "./format";

export function TickerBadge({
  ticker,
  logoPath,
  size = "sm",
}: {
  ticker: string;
  logoPath?: string | null;
  size?: "sm" | "lg";
}) {
  return (
    <EmitenLogo
      ticker={ticker}
      logoPath={logoPath}
      size={size === "lg" ? 36 : 24}
    />
  );
}

export function DeltaChip({
  delta,
  unit = "%",
}: {
  delta: number | null | undefined;
  unit?: string;
}) {
  const { text, tone } = formatDeltaLabel(delta, unit);
  const cls =
    tone === "up"
      ? "delta-chip delta-up"
      : tone === "down"
      ? "delta-chip delta-down"
      : "delta-chip delta-flat";
  return <span className={cls}>{text}</span>;
}

export function MiniSparkline({
  values,
  tone = "neutral",
  width = 44,
  height = 20,
}: {
  values: number[];
  tone?: "up" | "down" | "neutral";
  width?: number;
  height?: number;
}) {
  const clean = values.filter((v) => typeof v === "number" && Number.isFinite(v));
  if (clean.length < 2) {
    return <span style={{ width }} aria-hidden="true" />;
  }
  const min = Math.min(...clean);
  const max = Math.max(...clean);
  const span = max - min || 1;
  const padY = 2;
  const innerH = height - padY * 2;
  const pts = clean
    .map((v, idx) => {
      const x = (idx / (clean.length - 1)) * width;
      const y = padY + innerH - ((v - min) / span) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");

  const stroke =
    tone === "up"
      ? "var(--positive)"
      : tone === "down"
      ? "var(--negative)"
      : "var(--chart-primary)";

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      fill="none"
      aria-hidden="true"
    >
      <polyline
        points={pts}
        stroke={stroke}
        strokeWidth="1.75"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
