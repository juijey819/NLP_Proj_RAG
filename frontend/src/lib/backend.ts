import { createHmac } from "node:crypto";

const DEFAULT_BACKEND_URL = "http://127.0.0.1:8000";
const CACHE_TTL_MS = 3_000;

let cachedUrl: string | null = null;
let cachedAt = 0;

function globalConfigItemUrl(): string | null {
  const conn = (process.env.GLOBAL_CONFIG || process.env.EDGE_CONFIG || "").trim();
  if (!conn) return null;
  try {
    const u = new URL(conn);
    u.pathname = `${u.pathname.replace(/\/+$/, "")}/item/backend_url`;
    return u.toString();
  } catch {
    return null;
  }
}

/** Resolve backend origin at runtime (Global Config override -> BACKEND_URL -> localhost). */
export async function resolveBackendBase(): Promise<string> {
  const now = Date.now();
  if (cachedUrl && now - cachedAt < CACHE_TTL_MS) {
    return cachedUrl;
  }

  const itemUrl = globalConfigItemUrl();
  if (itemUrl) {
    try {
      const res = await fetch(itemUrl, {
        cache: "no-store",
        signal: AbortSignal.timeout(2_000),
      });
      if (res.ok) {
        const val = await res.json();
        if (typeof val === "string" && /^https?:\/\//i.test(val.trim())) {
          const clean = val.trim().replace(/\/+$/, "");
          cachedUrl = clean;
          cachedAt = now;
          return clean;
        }
      }
    } catch {
      // Fall back to BACKEND_URL env var if Global Config fetch fails transiently.
    }
  }

  const raw = process.env.BACKEND_URL?.trim() || DEFAULT_BACKEND_URL;
  return raw.replace(/\/+$/, "");
}

export function isLocalBackend(baseUrl: string): boolean {
  try {
    const { hostname } = new URL(baseUrl);
    return hostname === "127.0.0.1" || hostname === "localhost" || hostname === "::1";
  } catch {
    return true;
  }
}

export function buildBackendHeaders(
  req: Request,
  extra?: Record<string, string>
): Headers {
  const headers = new Headers(extra);
  headers.set("ngrok-skip-browser-warning", "1");
  const secret = process.env.IDX_PROXY_SECRET?.trim();
  if (secret) {
    headers.set("X-Idx-Proxy-Secret", secret);
  }
  const xff = req.headers.get("x-forwarded-for");
  if (xff) {
    headers.set("X-Forwarded-For", xff);
  } else {
    const realIp = req.headers.get("x-real-ip");
    if (realIp) headers.set("X-Real-IP", realIp);
  }
  return headers;
}

export function buildSignedPdfUrl(backendBase: string, filingId: string, search = ""): string {
  const cleanId = filingId.toUpperCase();
  const base = `${backendBase}/api/pdf/${encodeURIComponent(cleanId)}`;
  const secret = process.env.IDX_PROXY_SECRET?.trim();
  if (!secret) {
    return `${base}${search}`;
  }
  const exp = Math.floor(Date.now() / 1000) + 120;
  const sig = createHmac("sha256", secret).update(`${cleanId}:${exp}`).digest("hex");
  const sep = search && search.includes("?") ? "&" : "?";
  return `${base}${search}${sep}exp=${exp}&sig=${sig}`;
}

export function backendErrorResponse(err: unknown, aborted: boolean): Response {
  if (aborted) {
    return new Response(null, { status: 499 });
  }
  console.error("[IdxFundamental Proxy] Upstream backend error:", err);
  return Response.json(
    { detail: "Layanan backend sedang tidak dapat dijangkau. Silakan coba lagi sebentar." },
    { status: 502 }
  );
}
