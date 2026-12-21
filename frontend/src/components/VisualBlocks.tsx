"use client";

import React, { useId, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  LabelList,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  ChartVisual,
  ComparisonTableVisual,
  MetricTilesVisual,
  TickerHeaderVisual,
  VisualBlock,
} from "../types/chat";
import { DeltaChip, MiniSparkline, TickerBadge } from "./TickerBadge";
import { formatAxisTick, formatMetricValue } from "./format";

const SERIES_COLORS = [
  "var(--chart-primary)",
  "var(--chart-secondary)",
  "#94A3B8",
];
const SWATCH_CLASSES = ["swatch-primary", "swatch-secondary", "swatch-muted"];

type ChartRow = Record<string, string | number | null>;

function isKnownTicker(
  label: string,
  logoMap?: Record<string, string | null>
): boolean {
  return Boolean(logoMap && Object.prototype.hasOwnProperty.call(logoMap, label));
}

interface ChartPointPayload {
  name?: string;
  dataKey?: string;
  value?: number | null;
  color?: string;
}

function canSplitAnnual(x: string[]): boolean {
  const q4Count = x.filter((p) => p.endsWith("-Q4")).length;
  const hasInterim = x.some((p) => !p.endsWith("-Q4"));
  return q4Count >= 2 && hasInterim;
}

function formatXAxisPeriod(label: string, annualOnly: boolean): string {
  if (annualOnly && label.endsWith("-Q4")) {
    return `FY${label.slice(0, 4)}`;
  }
  return label;
}

function CustomChartTooltip({
  active,
  payload,
  label,
  unit,
}: {
  active?: boolean;
  payload?: ChartPointPayload[];
  label?: string;
  unit: string;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const validItems = payload.filter((p) => p.value !== null && p.value !== undefined);
  if (validItems.length === 0) return null;

  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-period">{label}</div>
      {validItems.map((item, idx) => (
        <div key={idx} className="chart-tooltip-row">
          {validItems.length > 1 ? `${item.name ?? item.dataKey}: ` : ""}
          {formatMetricValue(item.value ?? null, unit)}
        </div>
      ))}
    </div>
  );
}

function LastPointPillDot({
  cx,
  cy,
  index,
  value,
  lastIdx,
  unit,
}: {
  cx?: number;
  cy?: number;
  index?: number;
  value?: number | null;
  lastIdx: number;
  unit: string;
}) {
  if (
    index !== lastIdx ||
    typeof cx !== "number" ||
    typeof cy !== "number" ||
    value === null ||
    value === undefined
  ) {
    return <g key={`dot-skip-${index ?? 0}`} />;
  }

  const label = formatMetricValue(value, unit);
  const pillW = Math.max(48, label.length * 7.2 + 16);
  const pillX = Math.max(4, cx - pillW + 10);
  const pillY = Math.max(2, cy - 28);

  return (
    <g key={`last-dot-${index}`}>
      <rect
        x={pillX}
        y={pillY}
        width={pillW}
        height={20}
        rx={10}
        fill="var(--surface)"
        stroke="var(--border)"
      />
      <text
        x={pillX + pillW / 2}
        y={pillY + 13.5}
        textAnchor="middle"
        fill="var(--text-strong)"
        fontSize={11}
        fontWeight={700}
      >
        {label}
      </text>
      <circle
        cx={cx}
        cy={cy}
        r={4.5}
        fill="var(--chart-primary)"
        stroke="var(--surface)"
        strokeWidth={2}
      />
    </g>
  );
}

function SelectedBarPillLabel({
  x,
  y,
  width,
  index,
  value,
  activeIdx,
  unit,
}: {
  x?: number;
  y?: number;
  width?: number;
  index?: number;
  value?: number | null;
  activeIdx: number;
  unit: string;
}) {
  if (
    typeof x !== "number" ||
    typeof y !== "number" ||
    typeof width !== "number" ||
    value === null ||
    value === undefined
  ) {
    return null;
  }

  const label = formatMetricValue(value, unit);
  const cx = x + width / 2;

  if (index !== activeIdx) {
    const ty = value >= 0 ? Math.max(14, y - 8) : y + 16;
    return (
      <text
        x={cx}
        y={ty}
        textAnchor="middle"
        fill="var(--text)"
        fontSize={11}
        fontWeight={600}
      >
        {label}
      </text>
    );
  }

  const pillW = Math.max(48, label.length * 7.1 + 14);
  const pillX = cx - pillW / 2;
  const pillY = value >= 0 ? Math.max(2, y - 26) : y + 8;

  return (
    <g>
      <rect
        x={pillX}
        y={pillY}
        width={pillW}
        height={20}
        rx={10}
        fill="var(--surface)"
        stroke="var(--border)"
      />
      <text
        x={cx}
        y={pillY + 13.5}
        textAnchor="middle"
        fill="var(--text-strong)"
        fontSize={11}
        fontWeight={700}
      >
        {label}
      </text>
    </g>
  );
}

function SegmentedPeriodToggle({
  mode,
  onChange,
}: {
  mode: "all" | "annual";
  onChange: (next: "all" | "annual") => void;
}) {
  return (
    <div className="segmented" role="group" aria-label="Rentang periode">
      <button
        type="button"
        className={mode === "annual" ? "seg-btn seg-btn-active" : "seg-btn"}
        onClick={() => onChange("annual")}
      >
        Tahunan
      </button>
      <button
        type="button"
        className={mode === "all" ? "seg-btn seg-btn-active" : "seg-btn"}
        onClick={() => onChange("all")}
      >
        Kuartalan
      </button>
    </div>
  );
}

function useFilteredChartData(block: ChartVisual) {
  const showToggle = useMemo(() => canSplitAnnual(block.x), [block.x]);
  const [periodMode, setPeriodMode] = useState<"all" | "annual">("all");

  const { rows, defaultHighlight } = useMemo(() => {
    const indices: number[] = [];
    block.x.forEach((lbl, idx) => {
      if (periodMode === "annual" && showToggle && !lbl.endsWith("-Q4")) return;
      indices.push(idx);
    });

    const mapped: ChartRow[] = indices.map((origIdx) => {
      const row: ChartRow = {
        period: formatXAxisPeriod(block.x[origIdx], periodMode === "annual"),
      };
      block.series.forEach((s) => {
        row[s.name] = s.values[origIdx] ?? null;
      });
      return row;
    });

    let hl = mapped.length - 1;
    if (
      block.highlight_index === -1 &&
      periodMode === "all"
    ) {
      hl = -1;
    } else if (
      typeof block.highlight_index === "number" &&
      periodMode === "all" &&
      block.highlight_index >= 0 &&
      block.highlight_index < mapped.length
    ) {
      hl = block.highlight_index;
    }
    return { rows: mapped, defaultHighlight: hl };
  }, [block, periodMode, showToggle]);

  return { showToggle, periodMode, setPeriodMode, rows, defaultHighlight };
}

function TrendVisualCard({
  block,
  logoMap,
}: {
  block: ChartVisual;
  logoMap?: Record<string, string | null>;
}) {
  const rawId = useId().replace(/:/g, "");
  const gradId = `trend-area-${rawId}`;
  const { showToggle, periodMode, setPeriodMode, rows, defaultHighlight } =
    useFilteredChartData(block);

  const visibleSeries = block.series.slice(0, 3);
  const isSingleSeries = visibleSeries.length === 1;
  const s0Name = visibleSeries[0]?.name ?? "";

  return (
    <section className="visual-card">
      <div className="visual-header">
        <div>
          <h3 className="visual-title">{block.title}</h3>
          <p className="visual-sub">{block.subtitle}</p>
        </div>
        {showToggle && (
          <SegmentedPeriodToggle mode={periodMode} onChange={setPeriodMode} />
        )}
      </div>

      {!isSingleSeries && (
        <div className="chart-legend">
          {visibleSeries.map((s, idx) => (
            <span key={s.name} className="legend-chip">
              <span className={`legend-swatch ${SWATCH_CLASSES[idx]}`} />
              {isKnownTicker(s.name, logoMap) && (
                <TickerBadge ticker={s.name} logoPath={logoMap?.[s.name]} />
              )}
              <span>{s.name}</span>
            </span>
          ))}
        </div>
      )}

      <div className="chart-box">
        <ResponsiveContainer width="100%" height={296}>
          {isSingleSeries ? (
            <AreaChart
              data={rows}
              margin={{ top: 30, right: 20, left: 4, bottom: 4 }}
            >
              <defs>
                <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor="var(--chart-primary)" stopOpacity={0.1} />
                  <stop offset="100%" stopColor="var(--chart-primary)" stopOpacity={0.01} />
                </linearGradient>
              </defs>
              <CartesianGrid vertical={false} stroke="var(--gridline)" />
              <XAxis
                dataKey="period"
                tickLine={false}
                axisLine={false}
                tick={{ fill: "var(--axis-tick)", fontSize: 12 }}
                dy={6}
              />
              <YAxis
                tickLine={false}
                axisLine={false}
                width={54}
                tick={{ fill: "var(--axis-tick)", fontSize: 12 }}
                tickFormatter={(v) => formatAxisTick(Number(v), block.unit)}
              />
              <Tooltip
                content={({ active, payload, label }) => (
                  <CustomChartTooltip
                    active={active}
                    payload={payload as ChartPointPayload[]}
                    label={String(label ?? "")}
                    unit={block.unit}
                  />
                )}
              />
              <Area
                type="monotone"
                dataKey={s0Name}
                stroke="var(--chart-primary)"
                strokeWidth={2.4}
                fill={`url(#${gradId})`}
                connectNulls
                dot={(props) => {
                  const rowObj = (props.payload ?? {}) as Record<string, unknown>;
                  const scalarVal =
                    typeof rowObj[s0Name] === "number"
                      ? (rowObj[s0Name] as number)
                      : Array.isArray(props.value)
                      ? (props.value[props.value.length - 1] as number | null)
                      : (props.value as number | null);
                  return (
                    <LastPointPillDot
                      cx={props.cx}
                      cy={props.cy}
                      index={props.index}
                      value={scalarVal}
                      lastIdx={defaultHighlight}
                      unit={block.unit}
                    />
                  );
                }}
                activeDot={{
                  r: 5,
                  fill: "var(--chart-primary)",
                  stroke: "var(--surface)",
                  strokeWidth: 2,
                }}
                isAnimationActive
                animationDuration={300}
                animationEasing="ease-out"
              />
            </AreaChart>
          ) : (
            <LineChart
              data={rows}
              margin={{ top: 18, right: 16, left: 4, bottom: 4 }}
            >
              <CartesianGrid vertical={false} stroke="var(--gridline)" />
              <XAxis
                dataKey="period"
                tickLine={false}
                axisLine={false}
                tick={{ fill: "var(--axis-tick)", fontSize: 12 }}
                dy={6}
              />
              <YAxis
                tickLine={false}
                axisLine={false}
                width={54}
                tick={{ fill: "var(--axis-tick)", fontSize: 12 }}
                tickFormatter={(v) => formatAxisTick(Number(v), block.unit)}
              />
              <Tooltip
                content={({ active, payload, label }) => (
                  <CustomChartTooltip
                    active={active}
                    payload={payload as ChartPointPayload[]}
                    label={String(label ?? "")}
                    unit={block.unit}
                  />
                )}
              />
              {visibleSeries.map((s, idx) => (
                <Line
                  key={s.name}
                  type="monotone"
                  dataKey={s.name}
                  stroke={SERIES_COLORS[idx]}
                  strokeWidth={2.4}
                  connectNulls
                  dot={false}
                  activeDot={{
                    r: 4.5,
                    fill: SERIES_COLORS[idx],
                    stroke: "var(--surface)",
                    strokeWidth: 2,
                  }}
                  isAnimationActive
                  animationDuration={300}
                  animationEasing="ease-out"
                />
              ))}
            </LineChart>
          )}
        </ResponsiveContainer>
      </div>
    </section>
  );
}

function BarVisualCard({
  block,
  logoMap,
}: {
  block: ChartVisual;
  logoMap?: Record<string, string | null>;
}) {
  const { showToggle, periodMode, setPeriodMode, rows, defaultHighlight } =
    useFilteredChartData(block);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const activeIdx =
    selectedIdx !== null && selectedIdx < rows.length
      ? selectedIdx
      : defaultHighlight;

  const isGrouped = block.type === "grouped_bar" || block.series.length > 1;
  const visibleSeries = block.series.slice(0, 3);
  const s0Name = visibleSeries[0]?.name ?? "";

  const allValues = useMemo(() => {
    const vals: number[] = [];
    rows.forEach((r) => {
      visibleSeries.forEach((s) => {
        const v = r[s.name];
        if (typeof v === "number" && Number.isFinite(v)) vals.push(v);
      });
    });
    return vals;
  }, [rows, visibleSeries]);

  const hasNegative = allValues.some((v) => v < 0);

  return (
    <section className="visual-card">
      <div className="visual-header">
        <div>
          <h3 className="visual-title">{block.title}</h3>
          <p className="visual-sub">{block.subtitle}</p>
        </div>
        {showToggle && (
          <SegmentedPeriodToggle
            mode={periodMode}
            onChange={(next) => {
              setSelectedIdx(null);
              setPeriodMode(next);
            }}
          />
        )}
      </div>

      {isGrouped && (
        <div className="chart-legend">
          {visibleSeries.map((s, idx) => (
            <span key={s.name} className="legend-chip">
              <span className={`legend-swatch ${SWATCH_CLASSES[idx]}`} />
              {isKnownTicker(s.name, logoMap) && (
                <TickerBadge ticker={s.name} logoPath={logoMap?.[s.name]} />
              )}
              <span>{s.name}</span>
            </span>
          ))}
        </div>
      )}

      <div className="chart-box">
        <ResponsiveContainer width="100%" height={296}>
          <BarChart
            data={rows}
            margin={{ top: 34, right: 16, left: 4, bottom: 4 }}
            barCategoryGap="24%"
          >
            <CartesianGrid vertical={false} stroke="var(--gridline)" />
            <XAxis
              dataKey="period"
              tickLine={false}
              axisLine={false}
              tick={{ fill: "var(--axis-tick)", fontSize: 12 }}
              dy={6}
            />
            <YAxis
              tickLine={false}
              axisLine={false}
              width={54}
              domain={hasNegative ? ["auto", "auto"] : [0, "auto"]}
              tick={{ fill: "var(--axis-tick)", fontSize: 12 }}
              tickFormatter={(v) => formatAxisTick(Number(v), block.unit)}
            />
            {hasNegative && <ReferenceLine y={0} stroke="var(--border)" />}
            <Tooltip
              cursor={{ fill: "var(--surface-muted)", opacity: 0.5 }}
              content={({ active, payload, label }) => (
                <CustomChartTooltip
                  active={active}
                  payload={payload as ChartPointPayload[]}
                  label={String(label ?? "")}
                  unit={block.unit}
                />
              )}
            />
            {isGrouped ? (
              visibleSeries.map((s, idx) => (
                <Bar
                  key={s.name}
                  dataKey={s.name}
                  fill={SERIES_COLORS[idx]}
                  radius={[6, 6, 0, 0]}
                  isAnimationActive
                  animationDuration={300}
                  animationEasing="ease-out"
                />
              ))
            ) : (
              <Bar
                dataKey={s0Name}
                radius={[6, 6, 0, 0]}
                isAnimationActive
                animationDuration={300}
                animationEasing="ease-out"
                onClick={(_, idx) => {
                  if (typeof idx === "number") setSelectedIdx(idx);
                }}
              >
                {rows.map((_, idx) => (
                  <Cell
                    key={`cell-${idx}`}
                    cursor="pointer"
                    fill={
                      activeIdx === -1 || idx === activeIdx
                        ? "var(--chart-primary)"
                        : "#94A3B8"
                    }
                  />
                ))}
                <LabelList
                  dataKey={s0Name}
                  content={(lblProps) => (
                    <SelectedBarPillLabel
                      x={Number(lblProps.x ?? 0)}
                      y={Number(lblProps.y ?? 0)}
                      width={Number(lblProps.width ?? 0)}
                      index={lblProps.index}
                      value={
                        typeof lblProps.value === "number"
                          ? lblProps.value
                          : null
                      }
                      activeIdx={activeIdx}
                      unit={block.unit}
                    />
                  )}
                />
              </Bar>
            )}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}

function ComparisonTableCard({
  block,
  logoMap,
}: {
  block: ComparisonTableVisual;
  logoMap?: Record<string, string | null>;
}) {
  return (
    <section className="visual-card">
      <div className="visual-header">
        <div>
          <h3 className="visual-title">{block.title}</h3>
          <p className="visual-sub">{block.subtitle}</p>
        </div>
      </div>

      <div className="cmp-table-wrap">
        <table className="cmp-table">
          <thead>
            <tr>
              <th>Metrik</th>
              {block.columns.map((col) => (
                <th key={col} className="col-num">
                  <span className="cmp-col-head">
                    {isKnownTicker(col, logoMap) && (
                      <TickerBadge ticker={col} logoPath={logoMap?.[col]} />
                    )}
                    <span>{col}</span>
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {block.rows.map((row) => {
              const numericEntries = row.values
                .map((val, idx) => ({ val, idx }))
                .filter(
                  (entry): entry is { val: number; idx: number } =>
                    typeof entry.val === "number" && Number.isFinite(entry.val)
                );

              let winnerIdx: number | null = null;
              if (row.better && numericEntries.length >= 2) {
                const target =
                  row.better === "higher"
                    ? Math.max(...numericEntries.map((e) => e.val))
                    : Math.min(...numericEntries.map((e) => e.val));
                const winners = numericEntries.filter((e) => e.val === target);
                if (winners.length === 1) {
                  winnerIdx = winners[0].idx;
                }
              }

              return (
                <tr key={row.metric}>
                  <td>{row.metric}</td>
                  {row.values.map((val, idx) => (
                    <td
                      key={idx}
                      className={
                        idx === winnerIdx ? "col-num cell-winner" : "col-num"
                      }
                    >
                      {formatMetricValue(val, row.unit)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function MetricTilesBlock({ block }: { block: MetricTilesVisual }) {
  return (
    <section aria-label={block.title}>
      <div className="metric-tiles-head">
        <h3 className="visual-title">{block.title}</h3>
        <p className="visual-sub">{block.subtitle}</p>
      </div>
      <div className="metric-tiles-grid">
        {block.tiles.map((tile) => (
          <div key={tile.label} className="metric-tile">
            <span className="metric-tile-label">{tile.label}</span>
            <span className="metric-tile-val">
              {formatMetricValue(tile.value, tile.unit)}
            </span>
            {tile.delta !== null && tile.delta !== undefined && (
              <div>
                <DeltaChip delta={tile.delta} />
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}

function TickerHeaderCard({
  block,
  logoMap,
}: {
  block: TickerHeaderVisual;
  logoMap?: Record<string, string | null>;
}) {
  const tone =
    block.delta === null || block.delta === undefined
      ? "neutral"
      : block.delta >= 0
      ? "up"
      : "down";

  return (
    <section className="visual-card">
      <div className="ticker-header-row">
        <div className="ticker-header-left">
          <TickerBadge
            ticker={block.ticker}
            logoPath={logoMap?.[block.ticker]}
            size="lg"
          />
          <div className="watch-meta">
            <div className="ticker-header-name">
              <strong>{block.ticker}</strong>
              <span className="ticker-company-sep">{block.name}</span>
            </div>
            <p className="visual-sub">
              {block.sector} ({block.period})
            </p>
          </div>
        </div>
        <div className="ticker-header-right">
          <MiniSparkline
            values={block.sparkline}
            tone={tone}
            width={64}
            height={24}
          />
          <div className="watch-figures">
            <div className="ticker-kpi-inline">
              {formatMetricValue(block.kpi_value, block.kpi_unit)}
            </div>
            <div className="ticker-kpi-meta">
              <span>{block.kpi_label}</span>
              {block.delta !== null && block.delta !== undefined && (
                <DeltaChip delta={block.delta} unit={block.delta_unit ?? "%"} />
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

export function VisualBlockRenderer({
  block,
  logoMap,
}: {
  block: VisualBlock;
  logoMap?: Record<string, string | null>;
}) {
  if (block.type === "line") {
    return <TrendVisualCard block={block} logoMap={logoMap} />;
  }
  if (block.type === "bar" || block.type === "grouped_bar") {
    return <BarVisualCard block={block} logoMap={logoMap} />;
  }
  if (block.type === "comparison_table") {
    return <ComparisonTableCard block={block} logoMap={logoMap} />;
  }
  if (block.type === "metric_tiles") {
    return <MetricTilesBlock block={block} />;
  }
  if (block.type === "ticker_header") {
    return <TickerHeaderCard block={block} logoMap={logoMap} />;
  }
  return null;
}
