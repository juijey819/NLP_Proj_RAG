#!/usr/bin/env bash
set -euo pipefail

ADAPTER_DIR="${ADAPTER_DIR:-/home/b5_qwen3_8b_qlora}"
VENV_PY="${VENV_PY:-/tmp/b5_venv/bin/python}"
API_KEY="${B5_API_KEY:-}"
if [ -z "$API_KEY" ]; then
  API_KEY="b5-$(python3 -c 'import secrets; print(secrets.token_hex(12))')"
  echo "[INFO] B5_API_KEY tidak diset; memakai token acak baru untuk sesi ini."
fi
PORT="${PORT:-11434}"

if [ ! -x "$VENV_PY" ]; then
  echo "[ERROR] Python venv tidak ditemukan di $VENV_PY" >&2
  exit 1
fi
if [ ! -f "$ADAPTER_DIR/serve_peft.py" ]; then
  echo "[ERROR] serve_peft.py tidak ditemukan di $ADAPTER_DIR" >&2
  exit 1
fi

if [ -x /tmp/cloudflared ] && [ ! -x /usr/local/bin/cloudflared ]; then
  cp /tmp/cloudflared /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

cat > /etc/systemd/system/idxfundamental-llm.service <<EOF
[Unit]
Description=IndoFundamental B5 PEFT Token-Streaming Server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$ADAPTER_DIR
Environment=B5_API_KEY=$API_KEY
Environment=HF_HOME=/tmp/hf_cache
Environment=PYTHONUNBUFFERED=1
ExecStart=$VENV_PY -u $ADAPTER_DIR/serve_peft.py --adapter-dir $ADAPTER_DIR --host 127.0.0.1 --port $PORT
Restart=always
RestartSec=3
StandardOutput=append:/tmp/serve_peft.log
StandardError=append:/tmp/serve_peft.log

[Install]
WantedBy=multi-user.target
EOF

if command -v cloudflared >/dev/null 2>&1 || [ -x /usr/local/bin/cloudflared ]; then
  CF_BIN="$(command -v cloudflared || echo /usr/local/bin/cloudflared)"
  cat > /etc/systemd/system/idxfundamental-tunnel.service <<EOF
[Unit]
Description=IndoFundamental Cloudflare Quick Tunnel
After=network-online.target idxfundamental-llm.service
Wants=network-online.target

[Service]
Type=simple
ExecStart=$CF_BIN tunnel --no-autoupdate --url http://127.0.0.1:$PORT
Restart=always
RestartSec=3
StandardOutput=append:/tmp/cf.log
StandardError=append:/tmp/cf.log

[Install]
WantedBy=multi-user.target
EOF
fi

cat > /usr/local/bin/b5-url <<'EOF'
#!/usr/bin/env bash
echo "LLM Service : $(systemctl is-active idxfundamental-llm 2>/dev/null || echo manual)"
echo "Tunnel Proc : $(pgrep -fa 'cloudflared tunnel' | head -n1 || echo stopped)"
URL="$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /tmp/cf.log 2>/dev/null | tail -n1 || true)"
echo "OLLAMA_BASE_URL=${URL:-belum_tercatat}"
EOF
chmod +x /usr/local/bin/b5-url

pkill -f "serve_peft\.py" 2>/dev/null || true
sleep 1
systemctl daemon-reload
systemctl enable idxfundamental-llm.service >/dev/null 2>&1 || true
systemctl restart idxfundamental-llm.service

# Jika cloudflared sudah berjalan (mis. URL aktif sekarang), pertahankan agar URL tidak berubah.
if ! pgrep -f "cloudflared tunnel" >/dev/null 2>&1 && [ -f /etc/systemd/system/idxfundamental-tunnel.service ]; then
  : > /tmp/cf.log
  systemctl enable idxfundamental-tunnel.service >/dev/null 2>&1 || true
  systemctl restart idxfundamental-tunnel.service
fi

echo "Menunggu model siap di port $PORT..."
for _ in $(seq 1 45); do
  if curl -fsS -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:$PORT/api/tags" >/dev/null 2>&1; then
    echo "SIAP! Token-per-token streaming aktif."
    b5-url
    exit 0
  fi
  sleep 2
done

echo "Belum merespons dalam 90 detik; cek: tail -n 30 /tmp/serve_peft.log" >&2
b5-url
exit 1
