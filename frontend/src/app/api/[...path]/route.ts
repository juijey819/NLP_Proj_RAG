import {
  backendErrorResponse,
  isLocalBackend,
  resolveBackendBase,
} from "../../../lib/backend";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 60;

type RouteContext = {
  params: Promise<{ path: string[] }>;
};

async function forward(req: Request, context: RouteContext): Promise<Response> {
  const { path } = await context.params;
  const backendBase = await resolveBackendBase();
  const incomingUrl = new URL(req.url);
  const subPath = path.map((seg) => encodeURIComponent(seg)).join("/");
  const targetUrl = `${backendBase}/api/${subPath}${incomingUrl.search}`;

  // Redirect public PDF downloads directly so >4.5 MB filings bypass Vercel payload caps.
  if (req.method === "GET" && path[0] === "pdf" && !isLocalBackend(backendBase)) {
    return Response.redirect(targetUrl, 307);
  }

  const headers = new Headers();
  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("Content-Type", contentType);
  headers.set("Accept", req.headers.get("accept") || "application/json");
  headers.set("ngrok-skip-browser-warning", "1");

  const hasBody = req.method !== "GET" && req.method !== "HEAD";
  const body = hasBody ? await req.arrayBuffer() : undefined;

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

export async function PUT(req: Request, context: RouteContext): Promise<Response> {
  return forward(req, context);
}

export async function PATCH(req: Request, context: RouteContext): Promise<Response> {
  return forward(req, context);
}

export async function DELETE(req: Request, context: RouteContext): Promise<Response> {
  return forward(req, context);
}
