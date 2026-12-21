import { backendErrorResponse, resolveBackendBase } from "../../../../lib/backend";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 300;

/** Stream FastAPI SSE directly without Next.js rewrite gzip buffering. */
export async function POST(req: Request): Promise<Response> {
  const body = await req.text();
  const backendBase = await resolveBackendBase();
  let upstream: Response;

  try {
    upstream = await fetch(`${backendBase}/api/chat/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Accept-Encoding": "identity",
        "ngrok-skip-browser-warning": "1",
      },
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
      headers: { "Content-Type": upstream.headers.get("content-type") || "text/plain" },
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
