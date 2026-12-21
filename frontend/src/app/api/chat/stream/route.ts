import {
  backendErrorResponse,
  buildBackendHeaders,
  resolveBackendBase,
} from "../../../../lib/backend";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";
export const maxDuration = 300;

const MAX_STREAM_BODY_BYTES = 65_536;

/** Stream FastAPI SSE directly and propagate client aborts immediately to upstream. */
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

  const upstreamController = new AbortController();
  const abortUpstream = () => {
    if (!upstreamController.signal.aborted) {
      upstreamController.abort();
    }
  };
  if (req.signal.aborted) {
    abortUpstream();
  } else {
    req.signal.addEventListener("abort", abortUpstream, { once: true });
  }

  let upstream: Response;
  try {
    upstream = await fetch(`${backendBase}/api/chat/stream`, {
      method: "POST",
      headers,
      body,
      cache: "no-store",
      signal: upstreamController.signal,
    });
  } catch (err) {
    req.signal.removeEventListener("abort", abortUpstream);
    return backendErrorResponse(err, req.signal.aborted || upstreamController.signal.aborted);
  }

  if (!upstream.ok || !upstream.body) {
    req.signal.removeEventListener("abort", abortUpstream);
    const errText = await upstream.text().catch(() => "");
    return new Response(errText || upstream.statusText, {
      status: upstream.status || 502,
      headers: { "Content-Type": upstream.headers.get("content-type") || "application/json" },
    });
  }

  const reader = upstream.body.getReader();
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      if (req.signal.aborted) {
        abortUpstream();
        await reader.cancel().catch(() => {});
        try {
          controller.close();
        } catch {
          // Ignore already-closed stream controller.
        }
        return;
      }
      try {
        const { done, value } = await reader.read();
        if (done) {
          req.signal.removeEventListener("abort", abortUpstream);
          controller.close();
          return;
        }
        controller.enqueue(value);
      } catch (err) {
        req.signal.removeEventListener("abort", abortUpstream);
        abortUpstream();
        if (req.signal.aborted || upstreamController.signal.aborted) {
          try {
            controller.close();
          } catch {
            // Ignore close errors after abort.
          }
          return;
        }
        controller.error(err);
      }
    },
    async cancel() {
      req.signal.removeEventListener("abort", abortUpstream);
      abortUpstream();
      await reader.cancel().catch(() => {});
    },
  });

  return new Response(stream, {
    status: upstream.status,
    headers: {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Cache-Control": "no-cache, no-transform",
      "X-Accel-Buffering": "no",
      "Connection": "keep-alive",
    },
  });
}
