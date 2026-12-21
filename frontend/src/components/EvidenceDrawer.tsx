"use client";

import React, { useEffect, useState } from "react";
import { ExternalLink, FileText, X } from "lucide-react";
import type { EvidenceDetail, SourceRef } from "../types/chat";

function renderHighlightedPageText(
  pageText: string,
  excerpt: string
): React.ReactNode {
  const cleanExcerpt = excerpt.trim();
  if (!cleanExcerpt || cleanExcerpt.length < 18) {
    return pageText;
  }

  const snippet = cleanExcerpt.slice(0, Math.min(80, cleanExcerpt.length));
  const idx = pageText.toLowerCase().indexOf(snippet.toLowerCase());
  if (idx === -1) {
    return pageText;
  }

  const matchLen = Math.min(cleanExcerpt.length, pageText.length - idx);
  return (
    <>
      {pageText.slice(0, idx)}
      <mark className="drawer-highlight">
        {pageText.slice(idx, idx + matchLen)}
      </mark>
      {pageText.slice(idx + matchLen)}
    </>
  );
}

export function EvidenceDrawer({
  source,
  onClose,
}: {
  source: SourceRef | null;
  onClose: () => void;
}) {
  const [detail, setDetail] = useState<EvidenceDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!source) {
      setDetail(null);
      setError(null);
      return;
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [source, onClose]);

  useEffect(() => {
    if (!source || !source.filing_id || !source.page) {
      setDetail(null);
      return;
    }

    let cancelled = false;
    const loadEvidence = async () => {
      setLoading(true);
      setError(null);
      try {
        const qs = source.excerpt
          ? `?excerpt=${encodeURIComponent(source.excerpt)}`
          : "";
        const res = await fetch(
          `/api/evidence/${encodeURIComponent(source.filing_id!)}/${source.page}${qs}`
        );
        if (!res.ok) {
          throw new Error(`Dokumen tidak tersedia (${res.status}).`);
        }
        const json = (await res.json()) as EvidenceDetail;
        if (!cancelled) {
          setDetail(json);
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Gagal memuat halaman laporan keuangan."
          );
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    };

    void loadEvidence();
    return () => {
      cancelled = true;
    };
  }, [source]);

  if (!source) return null;

  return (
    <div
      className="drawer-scrim"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Bukti sumber laporan keuangan"
    >
      <div
        className="drawer-panel"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="drawer-head">
          <div>
            <h2 className="visual-title">{source.doc}</h2>
            <p className="visual-sub">
              Halaman {source.page ?? "-"}{" "}
              {detail?.company_name ? `(${detail.company_name})` : ""}
            </p>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Tutup panel sumber"
          >
            <X size={20} strokeWidth={1.75} />
          </button>
        </div>

        {loading ? (
          <div className="drawer-skeleton" aria-label="Memuat kutipan">
            <div className="drawer-skeleton-line" />
            <div className="drawer-skeleton-line" />
            <div className="drawer-skeleton-line" />
          </div>
        ) : error ? (
          <div className="error-note">{error}</div>
        ) : detail ? (
          <>
            <div className="drawer-meta-grid">
              <div className="drawer-meta-item">
                <span className="drawer-meta-label">Emiten</span>
                <span className="drawer-meta-val">{detail.ticker}</span>
              </div>
              <div className="drawer-meta-item">
                <span className="drawer-meta-label">Periode</span>
                <span className="drawer-meta-val">{detail.period}</span>
              </div>
              <div className="drawer-meta-item">
                <span className="drawer-meta-label">Sektor</span>
                <span className="drawer-meta-val">{detail.sector}</span>
              </div>
              <div className="drawer-meta-item">
                <span className="drawer-meta-label">Akhir periode</span>
                <span className="drawer-meta-val">
                  {detail.period_end || "-"}
                </span>
              </div>
            </div>

            {detail.excerpt && (
              <div className="drawer-block">
                <div className="sidebar-label">Kutipan relevan</div>
                <div className="drawer-excerpt">{detail.excerpt}</div>
              </div>
            )}

            <div className="drawer-block">
              <div className="sidebar-label">
                <span className="drawer-page-label">
                  <FileText size={13} strokeWidth={1.75} />
                  <span>Teks halaman {detail.page}</span>
                </span>
              </div>
              <div className="drawer-page-text">
                {renderHighlightedPageText(
                  detail.page_text,
                  detail.excerpt || source.excerpt || ""
                )}
              </div>
            </div>

            {detail.pdf_url.startsWith("/api/pdf/") && (
              <a
                href={detail.pdf_url}
                target="_blank"
                rel="noopener noreferrer"
                className="pdf-link-btn"
              >
                <span>Buka PDF resmi</span>
                <ExternalLink size={15} strokeWidth={1.75} />
              </a>
            )}
          </>
        ) : null}
      </div>
    </div>
  );
}
