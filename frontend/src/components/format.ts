const num1 = new Intl.NumberFormat("id-ID", {
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

const num2 = new Intl.NumberFormat("id-ID", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

const num0 = new Intl.NumberFormat("id-ID", {
  maximumFractionDigits: 0,
});

export function formatIndonesianNumber(value: number, decimals = 1): string {
  if (!Number.isFinite(value)) return "-";
  if (decimals === 0) return num0.format(value);
  if (decimals === 2) return num2.format(value);
  return num1.format(value);
}

export function formatMetricValue(
  value: number | string | null | undefined,
  unit: string
): string {
  if (value === null || value === undefined || value === "") return "-";
  if (typeof value === "string") return value;
  if (!Number.isFinite(value)) return "-";

  const cleanUnit = (unit || "").trim();
  if (cleanUnit === "%") {
    return `${formatIndonesianNumber(value, 1)}%`;
  }
  if (cleanUnit === "pp") {
    const sign = value > 0 ? "+" : "";
    return `${sign}${formatIndonesianNumber(value, 1)} pp`;
  }
  if (cleanUnit === "x") {
    return `${formatIndonesianNumber(value, 2)}x`;
  }
  const abs = Math.abs(value);
  const digits = abs >= 100 ? 1 : 2;
  const formatted = formatIndonesianNumber(value, digits);
  if (cleanUnit === "Rp T") {
    return `Rp ${formatted} T`;
  }
  if (cleanUnit === "Rp M") {
    return `Rp ${formatted} M`;
  }
  if (cleanUnit === "Rp Jt") {
    return `Rp ${formatted} Jt`;
  }
  if (cleanUnit === "USD Jt") {
    return `USD ${formatted} Jt`;
  }
  if (cleanUnit === "USD M") {
    return `USD ${formatted} M`;
  }
  if (!cleanUnit) {
    return formatIndonesianNumber(value, 1);
  }
  return `${formatIndonesianNumber(value, 1)} ${cleanUnit}`;
}

export function formatAxisTick(value: number, unit: string): string {
  if (!Number.isFinite(value)) return "";
  const cleanUnit = (unit || "").trim();
  if (cleanUnit === "%") return `${formatIndonesianNumber(value, 1)}%`;
  if (cleanUnit === "x") return `${formatIndonesianNumber(value, 2)}x`;
  if (cleanUnit === "Rp T" || cleanUnit === "USD Jt" || cleanUnit === "USD M") {
    return formatIndonesianNumber(value, Math.abs(value) >= 100 ? 0 : 1);
  }
  return formatIndonesianNumber(value, 1);
}

export function formatDeltaLabel(
  delta: number | null | undefined,
  unit = "%"
): { text: string; tone: "up" | "down" | "flat" } {
  if (delta === null || delta === undefined || !Number.isFinite(delta)) {
    return { text: "-", tone: "flat" };
  }
  if (Math.abs(delta) < 0.05) {
    const zeroText = unit === "pp" ? "0,0 pp" : unit === "%" ? "0,0%" : "0,0";
    return { text: zeroText, tone: "flat" };
  }
  const arrow = delta > 0 ? "▲" : "▼";
  const tone = delta > 0 ? "up" : "down";
  const abs = Math.abs(delta);
  const formatted =
    unit === "pp"
      ? `${formatIndonesianNumber(abs, 1)} pp`
      : unit === "%"
      ? `${formatIndonesianNumber(abs, 1)}%`
      : `${formatIndonesianNumber(abs, 1)}${unit ? ` ${unit}` : ""}`;
  return { text: `${arrow} ${formatted}`, tone };
}
