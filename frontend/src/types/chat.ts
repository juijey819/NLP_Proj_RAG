export interface SourceRef {
  doc: string;
  filing_id?: string | null;
  page?: number | null;
  pdf_uri?: string | null;
  ticker?: string | null;
  period?: string | null;
  chunk_id?: string | null;
  excerpt?: string | null;
  score?: number | null;
}

export interface IssuerItem {
  ticker: string;
  name: string;
  short_name: string;
  sector: string;
  latest_period: string | null;
  logo_path: string | null;
}

export interface CoverageSummary {
  issuer_count: number;
  latest_period: string;
  updated_at: string;
  updated_iso: string;
}

export interface OverviewResponse {
  issuers: IssuerItem[];
  coverage: CoverageSummary;
}

export interface ChartSeries {
  name: string;
  values: Array<number | null>;
}

export interface ChartVisual {
  type: "line" | "bar" | "grouped_bar";
  title: string;
  subtitle: string;
  unit: string;
  x: string[];
  series: ChartSeries[];
  highlight_index?: number | null;
  notes?: string[];
  sources: SourceRef[];
}

export interface ComparisonTableRow {
  metric: string;
  unit: string;
  values: Array<string | number | null>;
  better: "higher" | "lower" | null;
}

export interface ComparisonTableVisual {
  type: "comparison_table";
  title: string;
  subtitle: string;
  columns: string[];
  rows: ComparisonTableRow[];
  sources: SourceRef[];
}

export interface MetricTileItem {
  label: string;
  value: number | null;
  unit: string;
  delta: number | null;
}

export interface MetricTilesVisual {
  type: "metric_tiles";
  title: string;
  subtitle: string;
  tiles: MetricTileItem[];
  sources: SourceRef[];
}

export interface TickerHeaderVisual {
  type: "ticker_header";
  ticker: string;
  name: string;
  sector: string;
  period: string;
  kpi_label: string;
  kpi_value: number | null;
  kpi_unit: string;
  delta: number | null;
  delta_unit?: string;
  sparkline: number[];
  sources: SourceRef[];
}

export type VisualBlock =
  | ChartVisual
  | ComparisonTableVisual
  | MetricTilesVisual
  | TickerHeaderVisual;

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  visuals?: VisualBlock[];
  citations?: SourceRef[];
  activeTicker?: string | null;
  isStreaming?: boolean;
  expectsVisuals?: boolean;
  wakingHint?: boolean;
  queueBusy?: boolean;
  queueAhead?: number;
  stopped?: boolean;
  error?: string | null;
}

export interface ConversationThread {
  id: string;
  title: string;
  activeTicker: string | null;
  updatedAt: number;
  messages: ChatMessage[];
}

export interface EvidenceDetail {
  doc: string;
  filing_id: string;
  ticker: string;
  company_name: string;
  period: string;
  sector: string;
  period_end?: string | null;
  page: number;
  sha256?: string | null;
  excerpt: string;
  page_text: string;
  pdf_url: string;
}

export interface KaggleSessionSnapshot {
  state: "idle" | "checking" | "waking" | "ready" | "stopping" | "error";
  detail: string;
  ready: boolean;
  tunnel_url: string | null;
  managed_lease: boolean;
  elapsed_sec: number;
}

export interface ModelOption {
  id: string;
  label: string;
  badge: string;
  description: string;
  is_default?: boolean;
}

export interface LlmServerStatus {
  mode: "direct" | "kaggle";
  connected: boolean;
  label: string;
  detail: string;
  host: string;
  default_model: string;
  models: ModelOption[];
}

export interface KaggleStatusResponse {
  status: string;
  configured?: boolean;
  session: KaggleSessionSnapshot;
  server?: LlmServerStatus;
}
