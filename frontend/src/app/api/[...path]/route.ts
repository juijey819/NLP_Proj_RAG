import {
  backendErrorResponse,
  buildBackendHeaders,
  buildSignedPdfUrl,
  isLocalBackend,
  resolveBackendBase,
} from "../../../lib/backend";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 60;

const MAX_POST_BYTES = 65_536;
const SAFE_SEGMENT_RE = /^[A-Za-z0-9._-]+$/;

function isAllowedProxyRoute(method: string, path: string[], backendBase: string): boolean {
  if (path.length === 0 || path.some((s) => !SAFE_SEGMENT_RE.test(s) || s.includes(".."))) {
    return false;
  }
  if (method === "GET") {
    if (path.length === 1 && (path[0] === "health" || path[0] === "overview" || path[0] === "coverage")) {
      return true;
    }
    if (path.length === 2 && path[0] === "kaggle" && path[1] === "status") {
      return true;
    }
    if (path.length === 2 && path[0] === "pdf") {
      return true;
    }
    if (path.length === 3 && path[0] === "evidence" && /^\d+$/.test(path[2])) {
      return true;
    }
    return false;
  }
  if (method === "POST") {
    if (path.length === 1 && path[0] === "chat") {
      return true;
    }
    if (path.length === 2 && path[0] === "chat" && path[1] === "cancel") {
      return true;
    }
    if (path.length === 2 && path[0] === "kaggle" && (path[1] === "wake" || path[1] === "shutdown")) {
      return isLocalBackend(backendBase) || process.env.IDX_ALLOW_PUBLIC_KAGGLE_CONTROL === "1";
    }
    return false;
  }
  return false;
}

type RouteContext = {
  params: Promise<{ path: string[] }>;
};

async function forward(req: Request, context: RouteContext): Promise<Response> {
  const { path } = await context.params;
  const backendBase = await resolveBackendBase();
  if (!isAllowedProxyRoute(req.method, path, backendBase)) {
    return Response.json({ detail: "Rute atau metode API tidak diizinkan." }, { status: 403 });
  }

  const incomingUrl = new URL(req.url);
  const subPath = path.map((seg) => encodeURIComponent(seg)).join("/");

  // Redirect public PDF downloads with a short-lived HMAC signature so >4.5 MB filings bypass Vercel limits.
  if (req.method === "GET" && path[0] === "pdf" && !isLocalBackend(backendBase)) {
    return Response.redirect(buildSignedPdfUrl(backendBase, path[1], incomingUrl.search), 307);
  }

  const targetUrl = `${backendBase}/api/${subPath}${incomingUrl.search}`;
  const headers = buildBackendHeaders(req, {
    Accept: req.headers.get("accept") || "application/json",
  });
  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("Content-Type", contentType);

  let body: ArrayBuffer | undefined;
  if (req.method === "POST") {
    body = await req.arrayBuffer();
    if (body.byteLength > MAX_POST_BYTES) {
      return Response.json({ detail: "Ukuran payload melebihi batas 64 KB." }, { status: 413 });
    }
  }

  let upstream: Response;
  try {
    upstream = await fetch(targetUrl, {
      method: req.method,
      headers,
      body: body && body.byteLength > 0 ? body : undefined,
      cache: "no-store",
      signal: req.signal,
    });
  } catch (err) {
    return backendErrorResponse(err, req.signal.aborted);
  }

  const outHeaders = new Headers();
  const upstreamType = upstream.headers.get("content-type");
  if (upstreamType) outHeaders.set("Content-Type", upstreamType);
  const upstreamDisp = upstream.headers.get("content-disposition");
  if (upstreamDisp) outHeaders.set("Content-Disposition", upstreamDisp);
  outHeaders.set("Cache-Control", "no-store");

  return new Response(upstream.body, {
    status: upstream.status,
    headers: outHeaders,
  });
}

export async function GET(req: Request, context: RouteContext): Promise<Response> {
  return forward(req, context);
}

export async function POST(req: Request, context: RouteContext): Promise<Response> {
  return forward(req, context);
}
