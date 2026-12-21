#!/usr/bin/env bash
set -euo pipefail
umask 077

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p "$ROOT/logs"

VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
VENV_PY="$VENV_DIR/bin/python"
QDRANT_BIN="$ROOT/rag/qdrant_runtime/v1.20.4/qdrant"
ADAPTER_DIR="${ADAPTER_DIR:-/home/b5_qwen3_8b_qlora}"
B5_VENV_PY="${B5_VENV_PY:-/tmp/b5_venv/bin/python}"
LLM_PORT="${LLM_PORT:-11434}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
QDRANT_PORT="${QDRANT_PORT:-6341}"
PUBLIC_ORIGIN="${IDX_CORS_ORIGINS:-https://idxfundamental.vercel.app}"

log() {
  echo "[deploy] $*"
}

port_open() {
  "$VENV_PY" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc == 0 else 1)" "$1"
}

http_ok() {
  "$VENV_PY" - "$@" <<'PY'
import sys, urllib.request
url = sys.argv[1]
headers = {}
for item in sys.argv[2:]:
    k, v = item.split(":", 1)
    headers[k.strip()] = v.strip()
req = urllib.request.Request(url, headers=headers)
try:
    with urllib.request.urlopen(req, timeout=3) as r:
        sys.exit(0 if 200 <= r.status < 300 else 1)
except Exception:
    sys.exit(1)
PY
}

stop_matching() {
  "$VENV_PY" - "$1" <<'PY'
import os, signal, sys
from pathlib import Path

needle = sys.argv[1]
me = os.getpid()
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    pid = int(entry.name)
    if pid == me:
        continue
    try:
        cmd = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
    except OSError:
        continue
    if needle in cmd:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
PY
}

read_env_key() {
  local key="$1"
  [ -f "$ROOT/.env" ] || return 0
  "$VENV_PY" -c "
from pathlib import Path
import sys
k = sys.argv[1]
for line in Path(sys.argv[2]).read_text(encoding='utf-8').splitlines():
    s = line.strip()
    if not s or s.startswith('#') or '=' not in s:
        continue
    name, val = s.split('=', 1)
    if name.strip() == k:
        print(val.strip().strip('\"').strip(\"'\"))
        break
" "$key" "$ROOT/.env"
}

upsert_env_kv() {
  "$VENV_PY" - "$@" <<'PY'
from pathlib import Path
import sys

env_path = Path(sys.argv[1])
updates = {}
for pair in sys.argv[2:]:
    k, v = pair.split("=", 1)
    updates[k] = v

lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.is_file() else []
seen = set()
out = []
for line in lines:
    stripped = line.strip()
    if not stripped or stripped.startswith("#") or "=" not in stripped:
        out.append(line)
        continue
    key, _ = stripped.split("=", 1)
    key = key.strip()
    if key in updates:
        if key not in seen:
            out.append(f"{key}={updates[key]}")
            seen.add(key)
    else:
        out.append(line)

for k, v in updates.items():
    if k not in seen:
        out.append(f"{k}={v}")

env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
PY
}

detect_b5_key() {
  local key="${OLLAMA_API_KEY:-${B5_API_KEY:-}}"
  if [ -z "$key" ] && [ -f "$ROOT/.env" ]; then
    key="$(read_env_key OLLAMA_API_KEY)"
  fi
  if [ -z "$key" ] && [ -f /etc/systemd/system/idxfundamental-llm.service ]; then
    key="$(sed -n 's/^Environment=B5_API_KEY=//p' /etc/systemd/system/idxfundamental-llm.service | head -n1 || true)"
  fi
  if [ -z "$key" ]; then
    local llm_pid
    llm_pid="$(pgrep -f 'serve_peft\.py' | head -n1 || true)"
    if [ -n "$llm_pid" ] && [ -r "/proc/$llm_pid/environ" ]; then
      key="$(tr '\0' '\n' < "/proc/$llm_pid/environ" | sed -nE 's/^(B5_API_KEY|OLLAMA_API_KEY)=//p' | head -n1 || true)"
    fi
  fi
  printf '%s' "$key"
}

log "[1/6] Menyiapkan environment Python backend (.venv)..."
if [ ! -x "$VENV_PY" ]; then
  python3 -m venv "$VENV_DIR"
fi
if ! "$VENV_PY" -c "import fastapi,uvicorn,duckdb,qdrant_client,openvino,tokenizers,numpy,httpx,lxml,sklearn" >/dev/null 2>&1; then
  "$VENV_PY" -m pip install --upgrade pip -q
  "$VENV_PY" -m pip install -r "$ROOT/requirements.txt"
fi

log "[2/6] Memastikan model LLM lokal (127.0.0.1:$LLM_PORT) siap..."
API_KEY="$(detect_b5_key)"
REPO_SERVE_PEFT="$ROOT/training/artifacts/b5_qwen3_8b_qlora/serve_peft.py"
if [ -d "$ADAPTER_DIR" ] && [ -f "$REPO_SERVE_PEFT" ] && [ -f "$ADAPTER_DIR/serve_peft.py" ]; then
  if ! cmp -s "$REPO_SERVE_PEFT" "$ADAPTER_DIR/serve_peft.py"; then
    log "  -> Memperbarui $ADAPTER_DIR/serve_peft.py (dukungan pembatalan disconnect & TF32)..."
    cp "$REPO_SERVE_PEFT" "$ADAPTER_DIR/serve_peft.py"
    if command -v systemctl >/dev/null 2>&1 && systemctl is-active --quiet idxfundamental-llm.service 2>/dev/null; then
      systemctl restart idxfundamental-llm.service
    else
      stop_matching "serve_peft.py"
      for _ in $(seq 1 10); do
        port_open "$LLM_PORT" || break
        sleep 0.5
      done
    fi
  fi
fi
if ! port_open "$LLM_PORT"; then
  if [ -x "$B5_VENV_PY" ] && [ -f "$ADAPTER_DIR/serve_peft.py" ]; then
    if [ -z "$API_KEY" ]; then
      API_KEY="b5-$("$VENV_PY" -c 'import secrets; print(secrets.token_hex(12))')"
    fi
    log "  -> Menyalakan serve_peft.py ($ADAPTER_DIR) di port $LLM_PORT..."
    env B5_API_KEY="$API_KEY" HF_HOME="/tmp/hf_cache" PYTHONUNBUFFERED=1 \
      nohup "$B5_VENV_PY" -u "$ADAPTER_DIR/serve_peft.py" \
      --adapter-dir "$ADAPTER_DIR" --host 127.0.0.1 --port "$LLM_PORT" \
      > "$ROOT/logs/serve_peft.log" 2>&1 < /dev/null &
    disown || true
  elif command -v ollama >/dev/null 2>&1; then
    log "  -> Menyalakan Ollama server di port $LLM_PORT..."
    nohup ollama serve > "$ROOT/logs/ollama.log" 2>&1 < /dev/null &
    disown || true
    sleep 2
    ollama pull qwen3:8b || true
  else
    echo "[GAGAL] Tidak ada server LLM berjalan di port $LLM_PORT dan serve_peft.py/ollama tidak ditemukan." >&2
    exit 1
  fi
fi

llm_ok=0
for _ in $(seq 1 45); do
  if [ -n "$API_KEY" ]; then
    if http_ok "http://127.0.0.1:$LLM_PORT/api/tags" "Authorization: Bearer $API_KEY"; then
      llm_ok=1
      break
    fi
  elif http_ok "http://127.0.0.1:$LLM_PORT/api/tags"; then
    llm_ok=1
    break
  fi
  sleep 2
done
if [ "$llm_ok" -ne 1 ]; then
  echo "[GAGAL] Server LLM di 127.0.0.1:$LLM_PORT gagal merespons atau API key tidak cocok." >&2
  exit 1
fi
log "  -> LLM aktif di http://127.0.0.1:$LLM_PORT"

log "[3/6] Menyiapkan Qdrant & Data Pack runtime..."
if [ ! -x "$QDRANT_BIN" ]; then
  "$VENV_PY" "$ROOT/scripts/setup_data.py" --install-qdrant
fi
if ! port_open "$QDRANT_PORT"; then
  log "  -> Menyalakan Qdrant lokal di port $QDRANT_PORT..."
  (
    cd "$ROOT/rag/calk_335"
    nohup "$QDRANT_BIN" --config-path qdrant.yaml > "$ROOT/logs/qdrant.log" 2>&1 < /dev/null &
    disown || true
  )
  for _ in $(seq 1 30); do
    if http_ok "http://127.0.0.1:$QDRANT_PORT/collections"; then
      break
    fi
    sleep 1
  done
fi
if ! "$VENV_PY" "$ROOT/scripts/setup_data.py" --verify --qdrant-url "http://127.0.0.1:$QDRANT_PORT" >/dev/null 2>&1; then
  "$VENV_PY" "$ROOT/scripts/setup_data.py" --profile runtime --qdrant-url "http://127.0.0.1:$QDRANT_PORT"
fi
"$VENV_PY" "$ROOT/scripts/setup_data.py" --verify --qdrant-url "http://127.0.0.1:$QDRANT_PORT"

log "[4/6] Menyimpan konfigurasi hardening ke .env..."
if [ ! -f "$ROOT/.env" ] && [ -f "$ROOT/.env.example" ]; then
  cp "$ROOT/.env.example" "$ROOT/.env"
fi
touch "$ROOT/.env"
chmod 600 "$ROOT/.env"

PROXY_SECRET="${IDX_PROXY_SECRET:-}"
if [ -z "$PROXY_SECRET" ]; then
  PROXY_SECRET="$(read_env_key IDX_PROXY_SECRET)"
fi
if [ -z "$PROXY_SECRET" ]; then
  PROXY_SECRET="idx-proxy-$("$VENV_PY" -c 'import secrets; print(secrets.token_hex(24))')"
fi

upsert_env_kv "$ROOT/.env" \
  "OLLAMA_BASE_URL=http://127.0.0.1:$LLM_PORT" \
  "OLLAMA_API_KEY=$API_KEY" \
  "OLLAMA_CHAT_MODEL=${OLLAMA_CHAT_MODEL:-qwen3:8b}" \
  "OLLAMA_REASONING_MODEL=${OLLAMA_REASONING_MODEL:-qwen3:8b}" \
  "QDRANT_URL=http://127.0.0.1:$QDRANT_PORT" \
  "IDX_NO_AUTO_WAKE=1" \
  "IDX_PUBLIC_MODE=1" \
  "IDX_DISABLE_KAGGLE_ENDPOINTS=1" \
  "IDX_MAX_CONCURRENT_CHAT=${IDX_MAX_CONCURRENT_CHAT:-3}" \
  "IDX_CHAT_RATE_LIMIT_PER_MIN=${IDX_CHAT_RATE_LIMIT_PER_MIN:-10}" \
  "IDX_API_RATE_LIMIT_PER_MIN=${IDX_API_RATE_LIMIT_PER_MIN:-120}" \
  "IDX_CORS_ORIGINS=$PUBLIC_ORIGIN" \
  "IDX_PROXY_SECRET=$PROXY_SECRET"

log "[5/6] Menyalakan FastAPI backend di 127.0.0.1:$BACKEND_PORT..."
stop_matching "uvicorn backend.api:app"
for _ in $(seq 1 10); do
  port_open "$BACKEND_PORT" || break
  sleep 0.5
done
nohup "$VENV_PY" -m uvicorn backend.api:app --host 127.0.0.1 --port "$BACKEND_PORT" \
  > "$ROOT/logs/backend.log" 2>&1 < /dev/null &
disown || true

api_ok=0
for _ in $(seq 1 40); do
  if http_ok "http://127.0.0.1:$BACKEND_PORT/api/health" "X-Idx-Proxy-Secret: $PROXY_SECRET"; then
    api_ok=1
    break
  fi
  sleep 1
done
if [ "$api_ok" -ne 1 ]; then
  echo "[GAGAL] Backend FastAPI gagal sehat dalam 40 detik. Cek log: $ROOT/logs/backend.log" >&2
  tail -n 30 "$ROOT/logs/backend.log" >&2 || true
  exit 1
fi

log "[6/6] Membuka Cloudflare Quick Tunnel ke backend :$BACKEND_PORT..."
CF_BIN="$(command -v cloudflared || true)"
for cand in /usr/local/bin/cloudflared /tmp/cloudflared "$VENV_DIR/bin/cloudflared"; do
  if [ -z "$CF_BIN" ] && [ -x "$cand" ]; then
    CF_BIN="$cand"
  fi
done
if [ -z "$CF_BIN" ]; then
  TARGET_CF="/usr/local/bin/cloudflared"
  if [ ! -w /usr/local/bin ]; then
    TARGET_CF="$VENV_DIR/bin/cloudflared"
  fi
  log "  -> Mengunduh cloudflared ke $TARGET_CF..."
  "$VENV_PY" - "$TARGET_CF" <<'PY'
import os, sys, urllib.request
from pathlib import Path
dest = Path(sys.argv[1])
url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
urllib.request.urlretrieve(url, dest)
os.chmod(dest, 0o755)
PY
  CF_BIN="$TARGET_CF"
fi

if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
  systemctl stop idxfundamental-tunnel.service >/dev/null 2>&1 || true
fi
stop_matching "cloudflared tunnel"
sleep 1
: > "$ROOT/logs/tunnel.log"
nohup "$CF_BIN" tunnel --no-autoupdate --url "http://127.0.0.1:$BACKEND_PORT" \
  > "$ROOT/logs/tunnel.log" 2>&1 < /dev/null &
disown || true

TUNNEL_URL=""
for _ in $(seq 1 25); do
  TUNNEL_URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' "$ROOT/logs/tunnel.log" 2>/dev/null | head -n1 || true)"
  if [ -n "$TUNNEL_URL" ]; then
    break
  fi
  sleep 1
done
if [ -z "$TUNNEL_URL" ]; then
  echo "[GAGAL] Tunnel Cloudflare belum mengeluarkan URL. Cek log: $ROOT/logs/tunnel.log" >&2
  tail -n 30 "$ROOT/logs/tunnel.log" >&2 || true
  exit 1
fi

SYNC_STATUS="Belum disinkronkan (kirim BACKEND_URL & IDX_PROXY_SECRET ini ke saya untuk update Vercel)"
if [ -n "${VERCEL_TOKEN:-}" ] && [ -n "${VERCEL_EDGE_CONFIG_ID:-}" ]; then
  if "$VENV_PY" -c "
import os, sys
sys.path.insert(0, '.')
import run as r
ok = r._sync_vercel_backend(sys.argv[1])
sys.exit(0 if ok else 1)
" "$TUNNEL_URL"; then
    SYNC_STATUS="Tersinkron otomatis ke Vercel Edge Config"
  fi
fi

echo ""
echo "================================================================"
echo "  IdxFundamental Campus Backend AKTIF"
echo "================================================================"
echo "  Status Sync      : $SYNC_STATUS"
echo "  BACKEND_URL      : $TUNNEL_URL"
echo "  IDX_PROXY_SECRET : $PROXY_SECRET"
echo "  Log Files        : $ROOT/logs/{qdrant,backend,tunnel}.log"
echo "================================================================"
echo ""
