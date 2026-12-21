"use client";

import React, { useMemo, useState } from "react";
import { PanelLeftClose, Plus, Power, RefreshCw, Search, Trash2, X } from "lucide-react";
import type {
  ConversationThread,
  IssuerItem,
  KaggleSessionSnapshot,
  LlmServerStatus,
} from "../types/chat";
import { EmitenLogo } from "./EmitenLogo";

const SECTOR_ORDER = [
  "Keuangan",
  "Infrastruktur",
  "Properti & Real Estat",
  "Barang Konsumen Primer",
  "Barang Konsumen Non-Primer",
  "Kesehatan",
  "Energi",
  "Barang Baku",
  "Perindustrian",
  "Teknologi",
];

function sectorOrderRank(sector: string): number {
  const idx = SECTOR_ORDER.indexOf(sector);
  return idx === -1 ? SECTOR_ORDER.length : idx;
}

export function Sidebar({
  open,
  onClose,
  threads,
  activeThreadId,
  onNewChat,
  onSelectThread,
  onDeleteThread,
  issuers,
  issuersLoading,
  onFillEmitenPrompt,
  serverStatus,
  kaggleSession,
  kaggleBusy,
  kaggleNote,
  onCheckServer,
  onShutdownKaggle,
  onWakeKaggle,
}: {
  open: boolean;
  onClose: () => void;
  threads: ConversationThread[];
  activeThreadId: string | null;
  onNewChat: () => void;
  onSelectThread: (id: string) => void;
  onDeleteThread: (id: string) => void;
  issuers: IssuerItem[];
  issuersLoading: boolean;
  onFillEmitenPrompt: (ticker: string) => void;
  serverStatus: LlmServerStatus | null;
  kaggleSession: KaggleSessionSnapshot | null;
  kaggleBusy: boolean;
  kaggleNote: string | null;
  onCheckServer: () => void;
  onShutdownKaggle: () => void;
  onWakeKaggle: () => void;
}) {
  const [searchQuery, setSearchQuery] = useState("");

  const groupedIssuers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = !q
      ? issuers
      : issuers.filter(
          (it) =>
            it.ticker.toLowerCase().includes(q) ||
            it.short_name.toLowerCase().includes(q) ||
            it.name.toLowerCase().includes(q) ||
            it.sector.toLowerCase().includes(q)
        );

    const bySector = new Map<string, IssuerItem[]>();
    for (const item of filtered) {
      const sec = item.sector || "Lainnya";
      const bucket = bySector.get(sec);
      if (bucket) {
        bucket.push(item);
      } else {
        bySector.set(sec, [item]);
      }
    }

    return Array.from(bySector.entries())
      .sort(([secA], [secB]) => {
        const ra = sectorOrderRank(secA);
        const rb = sectorOrderRank(secB);
        if (ra !== rb) return ra - rb;
        return secA.localeCompare(secB, "id");
      })
      .map(([sector, items]) => ({
        sector,
        items: [...items].sort((a, b) => a.ticker.localeCompare(b.ticker)),
      }));
  }, [issuers, searchQuery]);

  return (
    <>
      {open && (
        <div
          className="sidebar-mobile-scrim"
          onClick={onClose}
          aria-hidden="true"
        />
      )}
      <aside
        className={open ? "sidebar" : "sidebar sidebar-collapsed"}
        aria-label="Navigasi dan daftar emiten"
      >
        <div className="sidebar-head">
          <button
            type="button"
            className="wordmark-btn"
            onClick={onNewChat}
            aria-label="IdxFundamental Beranda"
          >
            <span className="wordmark-mark" aria-hidden="true">
              <img
                src="/brand-logo.png"
                alt=""
                className="wordmark-logo-img"
              />
            </span>
            <span>IdxFundamental</span>
          </button>

          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Tutup panel samping"
          >
            <PanelLeftClose size={18} strokeWidth={1.75} />
          </button>
        </div>

        <button
          type="button"
          className="btn-new-chat"
          onClick={onNewChat}
        >
          <Plus size={16} strokeWidth={2} />
          <span>Percakapan baru</span>
        </button>

        <div className="sidebar-section sidebar-section-history">
          <div className="sidebar-label">Percakapan terbaru</div>
          {threads.length === 0 ? (
            <p className="sidebar-empty-hint">Belum ada riwayat.</p>
          ) : (
            <div className="conv-list">
              {threads.map((thread) => (
                <div
                  key={thread.id}
                  className={
                    thread.id === activeThreadId
                      ? "conv-row conv-row-active"
                      : "conv-row"
                  }
                >
                  <button
                    type="button"
                    className="conv-item"
                    onClick={() => onSelectThread(thread.id)}
                    title={thread.title}
                  >
                    {thread.title}
                  </button>
                  <button
                    type="button"
                    className="conv-delete-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      onDeleteThread(thread.id);
                    }}
                    aria-label={`Hapus percakapan: ${thread.title}`}
                    title="Hapus percakapan"
                  >
                    <Trash2 size={13} strokeWidth={1.75} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="sidebar-emiten">
          <div className="sidebar-label">Emiten ({issuers.length})</div>

          <div className="emiten-search-box">
            <Search size={14} strokeWidth={1.75} className="emiten-search-icon" aria-hidden="true" />
            <label htmlFor="emiten-search-input" className="visually-hidden">
              Cari ticker atau nama emiten
            </label>
            <input
              id="emiten-search-input"
              type="text"
              className="emiten-search-input"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Cari ticker atau nama..."
            />
            {searchQuery && (
              <button
                type="button"
                className="emiten-search-clear"
                onClick={() => setSearchQuery("")}
                aria-label="Hapus pencarian emiten"
              >
                <X size={13} strokeWidth={1.75} />
              </button>
            )}
          </div>

          <div className="emiten-list">
            {issuersLoading ? (
              <div className="watchlist-skeleton-wrap" aria-hidden="true">
                <div className="watchlist-skeleton-row" />
                <div className="watchlist-skeleton-row" />
                <div className="watchlist-skeleton-row" />
              </div>
            ) : groupedIssuers.length === 0 ? (
              <div className="emiten-empty">
                <p className="sidebar-empty-hint">
                  Tidak ada emiten yang cocok dengan &ldquo;{searchQuery.trim()}&rdquo;.
                </p>
                <button
                  type="button"
                  className="emiten-reset-btn"
                  onClick={() => setSearchQuery("")}
                >
                  Tampilkan semua
                </button>
              </div>
            ) : (
              groupedIssuers.map((group) => (
                <div key={group.sector} className="emiten-sector-group">
                  <div className="sector-heading">{group.sector}</div>
                  {group.items.map((item) => (
                    <button
                      key={item.ticker}
                      type="button"
                      className="emiten-row"
                      onClick={() => onFillEmitenPrompt(item.ticker)}
                      title={`Isi input: Bedah fundamental ${item.ticker}`}
                    >
                      <EmitenLogo
                        ticker={item.ticker}
                        logoPath={item.logo_path}
                        size={26}
                        label={item.short_name}
                      />
                      <div className="emiten-meta">
                        <div className="emiten-ticker">{item.ticker}</div>
                        <div className="emiten-short-name">{item.short_name}</div>
                      </div>
                    </button>
                  ))}
                </div>
              ))
            )}
          </div>
        </div>

        <div className="sidebar-footer">
          {(() => {
            if (!serverStatus) {
              return (
                <div className="server-status-compact">
                  <span className="server-status-row">
                    <span className="status-dot status-dot-checking" aria-hidden="true" />
                    <span className="kaggle-status-text">Memeriksa QWEN…</span>
                  </span>
                </div>
              );
            }

            if (serverStatus.mode === "direct") {
              const ok = serverStatus.connected;
              return (
                <div className="server-status-compact" title={serverStatus.detail}>
                  <span className="server-status-row">
                    <span
                      className={
                        ok
                          ? "status-dot status-dot-online"
                          : "status-dot status-dot-offline"
                      }
                      aria-hidden="true"
                    />
                    <span className={ok ? "server-status-title server-status-ok" : "server-status-title"}>
                      {serverStatus.label}
                    </span>
                  </span>
                  <button
                    type="button"
                    className="server-check-btn"
                    onClick={onCheckServer}
                    disabled={kaggleBusy}
                    title="Periksa ulang koneksi server Qwen"
                    aria-label="Cek koneksi"
                  >
                    <RefreshCw size={11} strokeWidth={2} />
                    <span>{kaggleBusy ? "..." : "Cek"}</span>
                  </button>
                </div>
              );
            }

            const st = kaggleSession?.state ?? "idle";
            const isActiveOrBooting =
              st === "ready" || st === "waking" || st === "checking";
            const isReady = st === "ready" || serverStatus.connected;
            const dotClass = isReady
              ? "status-dot status-dot-online"
              : st === "waking" || st === "checking"
              ? "status-dot status-dot-checking"
              : "status-dot status-dot-offline";
            const label =
              st === "ready"
                ? "QWEN terhubung"
                : st === "waking" || st === "checking"
                ? "Menyalakan Kaggle…"
                : st === "stopping"
                ? "Mematikan Kaggle…"
                : "GPU Kaggle nonaktif";

            return (
              <>
                <div className="server-status-row" title={kaggleSession?.detail || label}>
                  <span className={dotClass} aria-hidden="true" />
                  <span className={isReady ? "server-status-title server-status-ok" : "server-status-title"}>
                    {label}
                  </span>
                </div>
                {isActiveOrBooting ? (
                  <button
                    type="button"
                    className="kaggle-ctrl-btn kaggle-ctrl-stop"
                    onClick={onShutdownKaggle}
                    disabled={kaggleBusy}
                    title="Matikan sesi GPU Kaggle untuk menghemat kuota"
                  >
                    <Power size={14} strokeWidth={1.75} />
                    <span>{kaggleBusy ? "Mematikan..." : "Matikan GPU Kaggle"}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="kaggle-ctrl-btn"
                    onClick={onWakeKaggle}
                    disabled={kaggleBusy || st === "stopping"}
                    title="Nyalakan ulang sesi GPU Kaggle"
                  >
                    <Power size={14} strokeWidth={1.75} />
                    <span>{kaggleBusy ? "Menyalakan..." : "Nyalakan GPU Kaggle"}</span>
                  </button>
                )}
                {kaggleNote && (
                  <div className="kaggle-ctrl-note">{kaggleNote}</div>
                )}
              </>
            );
          })()}
        </div>
      </aside>
    </>
  );
}
