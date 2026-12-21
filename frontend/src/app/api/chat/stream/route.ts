import {
  backendErrorResponse,
  buildBackendHeaders,
  resolveBackendBase,
} from "../../../../lib/backend";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 300;

const MAX_STREAM_BODY_BYTES = 65_536;

/** Stream FastAPI SSE directly without Next.js rewrite gzip buffering. */
export async function POST(req: Request): Promise<Response> {
  const body = await req.text();
  if (Buffer.byteLength(body, "utf8") > MAX_STREAM_BODY_BYTES) {
    return Response.json({ detail: "Ukuran payload melebihi batas 64 KB." }, { status: 413 });
  }

  const backendBase = await resolveBackendBase();
  const headers = buildBackendHeaders(req, {
    "Content-Type": "application/json",
    "Accept": "text/event-stream",
    "Accept-Encoding": "identity",
  });
  let upstream: Response;

  try {
    upstream = await fetch(`${backendBase}/api/chat/stream`, {
      method: "POST",
      headers,
      body,
      cache: "no-store",
      signal: req.signal,
    });
  } catch (err) {
    return backendErrorResponse(err, req.signal.aborted);
  }

  if (!upstream.ok || !upstream.body) {
    const errText = await upstream.text().catch(() => "");
    return new Response(errText || upstream.statusText, {
      status: upstream.status || 502,
      headers: { "Content-Type": upstream.headers.get("content-type") || "application/json" },
    });
  }

  return new Response(upstream.body, {
    status: upstream.status,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      "X-Accel-Buffering": "no",
      "Connection": "keep-alive",
    },
  });
}
