"""Unit tests for Kaggle encrypted URL sync, lease control proxy, and notebook generation."""

from __future__ import annotations

import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from llm.kaggle_wake import (
    KAGGLE_PROXY_TEMPLATE,
    LEASE_TTL_SECONDS,
    build_kaggle_notebook_source,
    open_url,
    seal_url,
    update_dotenv_base_url,
    update_dotenv_value,
)


class SealedSyncTests(unittest.TestCase):
    def test_seal_and_open_url_roundtrip_and_tamper_rejection(self) -> None:
        secret = "ab" * 32
        sid = "sess1234"
        url = "https://abc-xyz.trycloudflare.com"
        payload = seal_url(url, secret, sid)
        self.assertNotIn("trycloudflare", json.dumps(payload))
        self.assertEqual(open_url(payload, secret, sid), url)

        bad_sid = dict(payload, sid="other")
        with self.assertRaises(ValueError):
            open_url(bad_sid, secret, sid)

        bad_sig = dict(payload, sig="0" * 64)
        with self.assertRaises(ValueError):
            open_url(bad_sig, secret, sid)

    def test_build_notebook_source_compiles_valid_python(self) -> None:
        nb_raw = build_kaggle_notebook_source(
            session_id="s1",
            drop_topic="topic-1",
            lease_secret="sec-1",
            chat_model="qwen3:8b",
            num_ctx=16384,
            lease_ttl_seconds=120,
        )
        nb = json.loads(nb_raw)
        py_src = nb["cells"][1]["source"]
        compile(py_src, "<kaggle_runtime>", "exec")

    def test_update_dotenv_base_url_preserves_other_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("OLLAMA_BASE_URL=http://old.local\nKAGGLE_API_TOKEN=keepme\n", encoding="utf-8")
            update_dotenv_base_url(env_file, "https://fresh.trycloudflare.com/")
            update_dotenv_value(env_file, "KAGGLE_LEASE_SECRET", "sec123")
            txt = env_file.read_text(encoding="utf-8")
            self.assertIn("OLLAMA_BASE_URL=https://fresh.trycloudflare.com", txt)
            self.assertIn("KAGGLE_LEASE_SECRET=sec123", txt)
            self.assertIn("KAGGLE_API_TOKEN=keepme", txt)
            update_dotenv_value(env_file, "KAGGLE_LEASE_SECRET", None)
            self.assertNotIn("KAGGLE_LEASE_SECRET", env_file.read_text(encoding="utf-8"))

    def test_idle_auto_shutdown_disabled_by_default(self) -> None:
        self.assertEqual(LEASE_TTL_SECONDS, 0)
        nb = json.loads(
            build_kaggle_notebook_source(
                session_id="s1",
                drop_topic="t1",
                lease_secret="sec-1",
            )
        )
        self.assertIn("LEASE_TTL_SECONDS = 0", nb["cells"][1]["source"])


class EmbeddedLeaseProxyTests(unittest.TestCase):
    def test_proxy_ping_heartbeat_streaming_and_shutdown(self) -> None:
        # Compile embedded template with an unused port for upstream mock Ollama
        class MockUpstream(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                ln = int(self.headers.get("Content-Length") or 0)
                if ln:
                    self.rfile.read(ln)
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Connection", "close")
                self.end_headers()
                for part in (b'{"message":{"content":"halo"}}\n', b'{"done":true}\n'):
                    self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        upstream = HTTPServer(("127.0.0.1", 0), MockUpstream)
        up_port = upstream.server_address[1]
        threading.Thread(target=upstream.serve_forever, daemon=True).start()

        ns: dict = {}
        py_src = (
            KAGGLE_PROXY_TEMPLATE
            .replace("__SESSION_ID__", '"s-test"')
            .replace("__DROP_TOPIC__", '"t-test"')
            .replace("__LEASE_SECRET__", '"secret-xyz"')
            .replace("__CHAT_MODEL__", '"qwen3:8b"')
            .replace("__NUM_CTX__", "16384")
            .replace("__LEASE_TTL__", "120")
            .replace('"127.0.0.1", 11435', f'"127.0.0.1", {up_port}')
        )
        exec(compile(py_src, "<lease_proxy_test>", "exec"), ns)

        proxy = ThreadingHTTPServer(("127.0.0.1", 0), ns["LeaseProxyHandler"])
        p_port = proxy.server_address[1]
        threading.Thread(target=proxy.serve_forever, daemon=True).start()

        try:
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            # Unauthorized ping fails
            conn.request("GET", "/_idx/ping")
            self.assertEqual(conn.getresponse().status, 403)
            conn.close()

            # Authorized ping + heartbeat work
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            conn.request("GET", "/_idx/ping", headers={"X-Idx-Lease": "secret-xyz"})
            r_ping = conn.getresponse()
            self.assertEqual(r_ping.status, 200)
            self.assertEqual(json.loads(r_ping.read().decode())["model"], "qwen3:8b")
            conn.close()

            # Streaming chunked proxy forwards live bytes
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            conn.request("POST", "/api/chat", body=b"{}", headers={"Content-Length": "2"})
            r_chat = conn.getresponse()
            self.assertEqual(r_chat.status, 200)
            body = r_chat.read().decode()
            self.assertIn('"content":"halo"', body)
            self.assertIn('"done":true', body)
            conn.close()

            # Shutdown sets STOP_EVENT
            self.assertFalse(ns["STOP_EVENT"].is_set())
            conn = http.client.HTTPConnection("127.0.0.1", p_port, timeout=5)
            conn.request("POST", "/_idx/shutdown", headers={"X-Idx-Lease": "secret-xyz"})
            self.assertEqual(conn.getresponse().status, 200)
            conn.close()
            self.assertTrue(ns["STOP_EVENT"].is_set())
        finally:
            proxy.shutdown()
            proxy.server_close()
            upstream.shutdown()
            upstream.server_close()


if __name__ == "__main__":
    unittest.main()
