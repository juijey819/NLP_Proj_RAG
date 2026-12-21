"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowUp,
  Check,
  ChevronDown,
  Copy,
  Cpu,
  PanelLeftOpen,
  RotateCcw,
  Square,
} from "lucide-react";
import type {
  ChatMessage,
  ConversationThread,
  IssuerItem,
  KaggleSessionSnapshot,
  KaggleStatusResponse,
  LlmServerStatus,
  ModelOption,
  OverviewResponse,
  SourceRef,
  VisualBlock,
} from "../types/chat";
import { EmitenLogo } from "./EmitenLogo";
import { EvidenceDrawer } from "./EvidenceDrawer";
import { MarkdownProse } from "./MarkdownProse";
import { Sidebar } from "./Sidebar";
import { VisualBlockRenderer } from "./VisualBlocks";

const STORAGE_KEY = "idxfundamental_threads_v1";
const MODEL_STORAGE_KEY = "idxfundamental_model_v1";

const FALLBACK_MODELS: ModelOption[] = [
  {
    id: "qwen3:8b",
    label: "Qwen3 8B",
    badge: "Default · Analis",
    description: "Analisis menyeluruh, tabel sektor, dan narasi natural",
    is_default: true,
  },
  {
    id: "qwen3:8b-b5",
    label: "Qwen3 8B QLoRA",
    badge: "Fine-tuned B5",
    description: "Adapter QLoRA 4-bit terlatih fakta teraudit & respons ringkas",
  },
];

const COMMON_NON_TICKERS = new Set([
  "DI",
  "KE",
  "YG",
  "YA",
  "IN",
  "AS",
  "AT",
  "IS",
  "IT",
  "ON",
  "OR",
  "BY",
  "SO",
  "TO",
  "VS",
]);

const SUGGESTION_CHIPS = [
  "Tren NIM dan NPL BBCA",
  "Pertumbuhan laba TLKM",
  "Utang dan arus kas BSDE",
  "Apa itu CASA ratio?",
];

interface AutocompleteMatch {
  tokenStart: number;
  tokenEnd: number;
  items: IssuerItem[];
}

function detectAutocomplete(
  text: string,
  cursorPos: number,
  issuers: IssuerItem[]
): AutocompleteMatch | null {
  if (issuers.length === 0) return null;
  const before = text.slice(0, cursorPos);

  const dollarMatch = before.match(/(?:^|\s)(\$[a-zA-Z0-9]{0,6})$/);
  if (dollarMatch) {
    const rawToken = dollarMatch[1];
    const query = rawToken.slice(1).toUpperCase();
    const tokenStart = before.length - rawToken.length;
    const filtered = issuers
      .filter(
        (it) =>
          !query ||
          it.ticker.includes(query) ||
          it.name.toUpperCase().includes(query)
      )
      .slice(0, 6);
    if (filtered.length > 0) {
      return { tokenStart, tokenEnd: cursorPos, items: filtered };
    }
    return null;
  }

  const plainMatch = before.match(/(?:^|\s)([a-zA-Z]{2,5})$/);
  if (plainMatch) {
    const rawToken = plainMatch[1];
    const upper = rawToken.toUpperCase();
    if (COMMON_NON_TICKERS.has(upper)) return null;
    const exactOrPrefix = issuers
      .filter((it) => it.ticker.startsWith(upper))
      .slice(0, 6);
    if (exactOrPrefix.length > 0) {
      return {
        tokenStart: before.length - rawToken.length,
        tokenEnd: cursorPos,
        items: exactOrPrefix,
      };
    }
  }
  return null;
}

function makeTitleFromPrompt(prompt: string): string {
  const clean = prompt.trim().replace(/\s+/g, " ");
  if (clean.length <= 44) return clean;
  return `${clean.slice(0, 41)}...`;
}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function ChatWorkspace() {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const [threads, setThreads] = useState<ConversationThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);

  const [draft, setDraft] = useState("");
  const [cursorPos, setCursorPos] = useState(0);
  const [acHighlight, setAcHighlight] = useState(0);
  const [acDismissedFor, setAcDismissedFor] = useState<string | null>(null);

  const [isStreaming, setIsStreaming] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [drawerSource, setDrawerSource] = useState<SourceRef | null>(null);
  const [kaggleWakeNote, setKaggleWakeNote] = useState<string | null>(null);
  const [kaggleSession, setKaggleSession] = useState<KaggleSessionSnapshot | null>(null);
  const [serverStatus, setServerStatus] = useState<LlmServerStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("qwen3:8b");
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const [kaggleBusy, setKaggleBusy] = useState(false);

  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const modelPickerRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const activeStreamRef = useRef<{ threadId: string; assistantId: string; streamId: string } | null>(null);
  const scrollBottomRef = useRef<HTMLDivElement | null>(null);

  const notifyServerCancel = useCallback((streamId?: string | null) => {
    if (!streamId || typeof window === "undefined") return;
    const payload = JSON.stringify({ stream_id: streamId });
    try {
      fetch("/api/chat/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: payload,
        keepalive: true,
      }).catch(() => {});
    } catch {
      // Ignore cancel beacon errors on unload.
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onPageHide = () => {
      notifyServerCancel(activeStreamRef.current?.streamId);
    };
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, [notifyServerCancel]);

  useEffect(() => {
    if (typeof window !== "undefined" && window.innerWidth <= 960) {
      setSidebarOpen(false);
    }
    try {
      const savedModel = localStorage.getItem(MODEL_STORAGE_KEY);
      if (savedModel && savedModel.trim()) {
        setSelectedModel(savedModel.trim());
      }
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved) {
        const parsed = JSON.parse(saved) as ConversationThread[];
        if (Array.isArray(parsed)) {
          const sanitized = parsed.map((t) => ({
            ...t,
            messages: t.messages.map((m) => ({ ...m, isStreaming: false })),
          }));
          setThreads(sanitized);
        }
      }
    } catch {
      // Ignore corrupt local history cleanly
    }
  }, []);

  useEffect(() => {
    try {
      const compact = threads.slice(0, 20).map((t) => ({
        ...t,
        messages: t.messages.map((m) => ({ ...m, isStreaming: false })),
      }));
      localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
    } catch {
      // Ignore quota exceeded on storage
    }
  }, [threads]);

  const fetchOverview = useCallback(async () => {
    setOverviewLoading(true);
    setOverviewError(null);
    try {
      const res = await fetch("/api/overview");
      if (!res.ok) {
        throw new Error(`Server gagal merespons (${res.status}).`);
      }
      const data = (await res.json()) as OverviewResponse;
      setOverview(data);
    } catch (err) {
      setOverviewError(
        err instanceof Error
          ? err.message
          : "Tidak dapat terhubung ke server data fundamental."
      );
    } finally {
      setOverviewLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchOverview();
  }, [fetchOverview]);

  useEffect(() => {
    try {
      localStorage.setItem(MODEL_STORAGE_KEY, selectedModel);
    } catch {
      // Ignore storage error cleanly
    }
  }, [selectedModel]);

  useEffect(() => {
    if (!modelMenuOpen) return;
    const onPointerDown = (ev: MouseEvent) => {
      if (
        modelPickerRef.current &&
        !modelPickerRef.current.contains(ev.target as Node)
      ) {
        setModelMenuOpen(false);
      }
    };
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") setModelMenuOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [modelMenuOpen]);

  const fetchKaggleStatus = useCallback(async (remote = false) => {
    try {
      const url = remote ? "/api/kaggle/status?remote=true" : "/api/kaggle/status";
      const res = await fetch(url);
      if (!res.ok) return;
      const data = (await res.json()) as KaggleStatusResponse;
      if (data.session) {
        setKaggleSession(data.session);
      }
      if (data.server) {
        setServerStatus(data.server);
        const srvModels = data.server.models;
        if (Array.isArray(srvModels) && srvModels.length > 0) {
          setSelectedModel((cur) =>
            srvModels.some((m) => m.id === cur)
              ? cur
              : data.server?.default_model || srvModels[0].id
          );
        }
      }
    } catch {
      // Ignore transient status poll error cleanly
    }
  }, []);

  const handleManualServerCheck = useCallback(async () => {
    if (kaggleBusy) return;
    setKaggleBusy(true);
    try {
      await fetchKaggleStatus(true);
    } finally {
      setKaggleBusy(false);
    }
  }, [kaggleBusy, fetchKaggleStatus]);

  useEffect(() => {
    void fetchKaggleStatus(true);
  }, [fetchKaggleStatus]);

  const kagglePollMs =
    kaggleSession?.state === "waking" ||
    kaggleSession?.state === "checking" ||
    kaggleSession?.state === "stopping"
      ? 4000
      : 20000;

  useEffect(() => {
    const id = window.setInterval(() => {
      void fetchKaggleStatus(false);
    }, kagglePollMs);
    return () => window.clearInterval(id);
  }, [fetchKaggleStatus, kagglePollMs]);

  const logoMap = useMemo(() => {
    const map: Record<string, string | null> = {};
    for (const it of overview?.issuers ?? []) {
      map[it.ticker] = it.logo_path ?? null;
    }
    return map;
  }, [overview?.issuers]);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) ?? null,
    [threads, activeThreadId]
  );

  const messages = activeThread?.messages ?? [];
  const hasMessages = messages.length > 0;
  const activeTicker = activeThread?.activeTicker ?? null;
  const streamingMsgContentLen = useMemo(() => {
    const last = messages[messages.length - 1];
    return last?.role === "assistant" && last.isStreaming ? last.content.length : 0;
  }, [messages]);

  const stickToBottomRef = useRef(true);

  useEffect(() => {
    if (typeof window === "undefined") return;
    const onScroll = () => {
      const dist =
        document.documentElement.scrollHeight - (window.innerHeight + window.scrollY);
      stickToBottomRef.current = dist < 96;
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!hasMessages || typeof window === "undefined") return;
    stickToBottomRef.current = true;
    const raf = window.requestAnimationFrame(() => {
      window.scrollTo({
        top: document.documentElement.scrollHeight,
        behavior: "auto",
      });
    });
    return () => window.cancelAnimationFrame(raf);
  }, [hasMessages, messages.length]);

  useEffect(() => {
    if (
      !isStreaming ||
      streamingMsgContentLen === 0 ||
      !stickToBottomRef.current ||
      typeof window === "undefined"
    ) {
      return;
    }
    const raf = window.requestAnimationFrame(() => {
      if (!stickToBottomRef.current) return;
      window.scrollTo({
        top: document.documentElement.scrollHeight,
        behavior: "auto",
      });
    });
    return () => window.cancelAnimationFrame(raf);
  }, [isStreaming, streamingMsgContentLen]);

  const acMatch = useMemo(() => {
    if (acDismissedFor === draft) return null;
    return detectAutocomplete(draft, cursorPos, overview?.issuers ?? []);
  }, [draft, cursorPos, overview?.issuers, acDismissedFor]);

  useEffect(() => {
    setAcHighlight(0);
  }, [acMatch?.tokenStart, acMatch?.items.length]);

  const adjustTextareaHeight = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, []);

  useEffect(() => {
    adjustTextareaHeight();
  }, [draft, adjustTextareaHeight]);

  const handleSelectAutocomplete = (ticker: string) => {
    if (!acMatch) return;
    const prefix = draft.slice(0, acMatch.tokenStart);
    const suffix = draft.slice(acMatch.tokenEnd);
    const inserted = `${ticker} `;
    const nextDraft = `${prefix}${inserted}${suffix}`;
    const nextCursor = prefix.length + inserted.length;
    setDraft(nextDraft);
    setCursorPos(nextCursor);
    setAcDismissedFor(nextDraft);
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (el) {
        el.focus();
        el.setSelectionRange(nextCursor, nextCursor);
      }
    });
  };

  const handleFillEmitenPrompt = useCallback((ticker: string) => {
    const nextDraft = `Bedah fundamental ${ticker}`;
    setDraft(nextDraft);
    setCursorPos(nextDraft.length);
    setAcDismissedFor(nextDraft);
    if (typeof window !== "undefined" && window.innerWidth <= 960) {
      setSidebarOpen(false);
    }
    requestAnimationFrame(() => {
      const el = textareaRef.current;
      if (el) {
        el.focus();
        el.setSelectionRange(nextDraft.length, nextDraft.length);
      }
    });
  }, []);

  const handleWakeKaggle = useCallback(async () => {
    if (kaggleBusy) return;
    setKaggleBusy(true);
    setKaggleWakeNote(null);
    try {
      const res = await fetch("/api/kaggle/wake", { method: "POST" });
      const data = (await res.json()) as {
        message?: string;
        detail?: string;
        session?: KaggleSessionSnapshot;
      };
      if (data.session) {
        setKaggleSession(data.session);
      } else {
        void fetchKaggleStatus(false);
      }
      setKaggleWakeNote(
        data.message || data.detail || "Menyalakan GPU Kaggle (~2-4 menit)."
      );
    } catch {
      setKaggleWakeNote("Gagal memicu sesi GPU Kaggle.");
    } finally {
      setKaggleBusy(false);
    }
  }, [kaggleBusy, fetchKaggleStatus]);

  const handleShutdownKaggle = useCallback(async () => {
    if (kaggleBusy) return;
    setKaggleBusy(true);
    setKaggleWakeNote(null);
    try {
      const res = await fetch("/api/kaggle/shutdown", { method: "POST" });
      const data = (await res.json()) as {
        remote_acknowledged?: boolean;
        detail?: string;
      };
      setKaggleWakeNote(
        data.detail ||
          (data.remote_acknowledged
            ? "Sesi GPU Kaggle dimatikan secara manual."
            : "Sinkronisasi dihentikan.")
      );
      await fetchKaggleStatus(false);
    } catch {
      setKaggleWakeNote("Gagal mengirim sinyal mati ke Kaggle.");
    } finally {
      setKaggleBusy(false);
    }
  }, [kaggleBusy, fetchKaggleStatus]);

  const patchAssistantMessage = useCallback(
    (
      threadId: string,
      assistantId: string,
      updater: (prev: ChatMessage) => ChatMessage
    ) => {
      setThreads((prevThreads) =>
        prevThreads.map((t) =>
          t.id !== threadId
            ? t
            : {
                ...t,
                updatedAt: Date.now(),
                messages: t.messages.map((m) =>
                  m.id === assistantId ? updater(m) : m
                ),
              }
        )
      );
    },
    []
  );

  const sendQuestion = useCallback(
    async (questionText: string, existingThreadId?: string) => {
      const q = questionText.trim();
      if (!q || isStreaming) return;

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const userMsg: ChatMessage = {
        id: makeId("u"),
        role: "user",
        content: q,
      };
      const assistantId = makeId("a");
      const assistantPlaceholder: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        visuals: [],
        citations: [],
        isStreaming: true,
        expectsVisuals: false,
        stopped: false,
      };

      const targetThreadId = existingThreadId ?? activeThreadId ?? makeId("conv");
      const streamId = makeId("str");
      activeStreamRef.current = { threadId: targetThreadId, assistantId, streamId };
      const priorMessages =
        threads.find((t) => t.id === targetThreadId)?.messages ?? [];
      const historyPayload = priorMessages
        .filter((m) => !m.error && m.content.trim())
        .slice(-6)
        .map((m) => ({ role: m.role, content: m.content }));

      setThreads((prev) => {
        const exists = prev.some((t) => t.id === targetThreadId);
        if (exists) {
          return prev.map((t) =>
            t.id !== targetThreadId
              ? t
              : {
                  ...t,
                  updatedAt: Date.now(),
                  messages: [...t.messages, userMsg, assistantPlaceholder],
                }
          );
        }
        const newThread: ConversationThread = {
          id: targetThreadId,
          title: makeTitleFromPrompt(q),
          activeTicker: null,
          updatedAt: Date.now(),
          messages: [userMsg, assistantPlaceholder],
        };
        return [newThread, ...prev];
      });

      setActiveThreadId(targetThreadId);
      setDraft("");
      setAcDismissedFor(null);
      setIsStreaming(true);

      if (typeof window !== "undefined" && window.innerWidth <= 960) {
        setSidebarOpen(false);
      }

      try {
        const res = await fetch("/api/chat/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: q,
            history: historyPayload,
            model: selectedModel,
            stream_id: streamId,
          }),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          throw new Error(
            `Gagal memproses permintaan (${res.status}). Pastikan backend aktif.`
          );
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";

        const handleSseBlock = (rawBlock: string) => {
          const lines = rawBlock.split(/\r?\n/);
          let eventName = "message";
          const dataLines: string[] = [];

          for (const line of lines) {
            if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataLines.push(line.slice(5).trimStart());
            }
          }
          if (dataLines.length === 0) return;

          const dataStr = dataLines.join("\n");
          let payload: Record<string, unknown>;
          try {
            payload = JSON.parse(dataStr) as Record<string, unknown>;
          } catch {
            return;
          }

          if (eventName === "meta") {
            const ticker =
              typeof payload.active_ticker === "string"
                ? payload.active_ticker
                : null;
            const expectsVisuals = Boolean(payload.has_visuals);
            const wakingHint = Boolean(payload.kaggle_waking);
            const queueBusy = Boolean(payload.queue_busy);
            const queueAhead =
              typeof payload.queue_ahead === "number" ? payload.queue_ahead : 0;
            if (ticker) {
              setThreads((prev) =>
                prev.map((t) =>
                  t.id === targetThreadId ? { ...t, activeTicker: ticker } : t
                )
              );
            }
            patchAssistantMessage(targetThreadId, assistantId, (m) => ({
              ...m,
              activeTicker: ticker,
              expectsVisuals,
              wakingHint,
              queueBusy,
              queueAhead,
            }));
          } else if (eventName === "delta") {
            const chunk =
              typeof payload.text === "string" ? payload.text : "";
            if (chunk) {
              patchAssistantMessage(targetThreadId, assistantId, (m) => ({
                ...m,
                content: m.content + chunk,
              }));
            }
          } else if (eventName === "visuals") {
            const visuals = Array.isArray(payload.visuals)
              ? (payload.visuals as VisualBlock[])
              : [];
            const citations = Array.isArray(payload.citations)
              ? (payload.citations as SourceRef[])
              : [];
            patchAssistantMessage(targetThreadId, assistantId, (m) => ({
              ...m,
              visuals,
              citations,
            }));
          } else if (eventName === "error") {
            const errMsg =
              typeof payload.message === "string"
                ? payload.message
                : "Terjadi kendala saat menghasilkan jawaban.";
            patchAssistantMessage(targetThreadId, assistantId, (m) => ({
              ...m,
              isStreaming: false,
              error: errMsg,
            }));
          } else if (eventName === "done") {
            patchAssistantMessage(targetThreadId, assistantId, (m) => ({
              ...m,
              isStreaming: false,
            }));
          }
        };

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const frames = buffer.split(/\r?\n\r?\n/);
          buffer = frames.pop() ?? "";
          for (const frame of frames) {
            if (frame.trim()) handleSseBlock(frame);
          }
        }
        const tail = decoder.decode();
        if (tail) buffer += tail;
        if (buffer.trim()) handleSseBlock(buffer);

        patchAssistantMessage(targetThreadId, assistantId, (m) => ({
          ...m,
          isStreaming: false,
        }));
      } catch (err) {
        if ((err as Error).name === "AbortError") {
          patchAssistantMessage(targetThreadId, assistantId, (m) => ({
            ...m,
            isStreaming: false,
            expectsVisuals: false,
            wakingHint: false,
            stopped: true,
          }));
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : "Koneksi ke server terputus. Coba ulangi beberapa saat lagi.";
        patchAssistantMessage(targetThreadId, assistantId, (m) => ({
          ...m,
          isStreaming: false,
          expectsVisuals: false,
          wakingHint: false,
          error: message,
        }));
      } finally {
        if (activeStreamRef.current?.assistantId === assistantId) {
          activeStreamRef.current = null;
        }
        setIsStreaming(false);
      }
    },
    [activeThreadId, isStreaming, patchAssistantMessage, selectedModel, threads]
  );

  const handleRegenerate = useCallback(
    (assistantIndex: number) => {
      if (!activeThread || isStreaming) return;
      const priorMessages = activeThread.messages.slice(0, assistantIndex);
      let userPrompt = "";
      let userMsgIndex = -1;
      for (let i = priorMessages.length - 1; i >= 0; i--) {
        if (priorMessages[i].role === "user") {
          userPrompt = priorMessages[i].content;
          userMsgIndex = i;
          break;
        }
      }
      if (!userPrompt || userMsgIndex < 0) return;

      const truncated = activeThread.messages.slice(0, userMsgIndex);
      setThreads((prev) =>
        prev.map((t) =>
          t.id === activeThread.id ? { ...t, messages: truncated } : t
        )
      );

      requestAnimationFrame(() => {
        void sendQuestion(userPrompt, activeThread.id);
      });
    },
    [activeThread, isStreaming, sendQuestion]
  );

  const handleCopyMessage = async (msgId: string, content: string) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(msgId);
      setTimeout(() => {
        setCopiedId((cur) => (cur === msgId ? null : cur));
      }, 1800);
    } catch {
      // Ignore clipboard rejection
    }
  };

  const handleStopGeneration = useCallback(() => {
    const active = activeStreamRef.current;
    notifyServerCancel(active?.streamId);
    abortRef.current?.abort();
    abortRef.current = null;
    activeStreamRef.current = null;
    setIsStreaming(false);
    if (active) {
      patchAssistantMessage(active.threadId, active.assistantId, (m) => ({
        ...m,
        isStreaming: false,
        expectsVisuals: false,
        wakingHint: false,
        stopped: true,
      }));
    }
  }, [notifyServerCancel, patchAssistantMessage]);

  const handleNewChat = () => {
    handleStopGeneration();
    setActiveThreadId(null);
    setDrawerSource(null);
    setDraft("");
    if (typeof window !== "undefined" && window.innerWidth <= 960) {
      setSidebarOpen(false);
    }
  };

  const handleSelectThread = (id: string) => {
    handleStopGeneration();
    setActiveThreadId(id);
    setDrawerSource(null);
    if (typeof window !== "undefined" && window.innerWidth <= 960) {
      setSidebarOpen(false);
    }
  };

  const handleDeleteThread = useCallback(
    (id: string) => {
      if (
        activeStreamRef.current?.threadId === id ||
        (activeThreadId === id && isStreaming)
      ) {
        notifyServerCancel(activeStreamRef.current?.streamId);
        abortRef.current?.abort();
        abortRef.current = null;
        activeStreamRef.current = null;
        setIsStreaming(false);
      }
      setThreads((prev) => prev.filter((t) => t.id !== id));
      if (activeThreadId === id) {
        setActiveThreadId(null);
        setDrawerSource(null);
      }
    },
    [activeThreadId, isStreaming, notifyServerCancel]
  );

  const handleComposerKeyDown = (
    e: React.KeyboardEvent<HTMLTextAreaElement>
  ) => {
    if (e.key === "Escape" && isStreaming && !acMatch) {
      e.preventDefault();
      handleStopGeneration();
      return;
    }
    if (acMatch && acMatch.items.length > 0) {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        setAcHighlight((cur) => (cur + 1) % acMatch.items.length);
        return;
      }
      if (e.key === "ArrowUp") {
        e.preventDefault();
        setAcHighlight(
          (cur) => (cur - 1 + acMatch.items.length) % acMatch.items.length
        );
        return;
      }
      if (e.key === "Enter" || e.key === "Tab") {
        e.preventDefault();
        const chosen = acMatch.items[acHighlight];
        if (chosen) handleSelectAutocomplete(chosen.ticker);
        return;
      }
      if (e.key === "Escape") {
        e.preventDefault();
        setAcDismissedFor(draft);
        return;
      }
    }

    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming) {
        void sendQuestion(draft);
      }
    }
  };

  const modelOptions = useMemo(() => {
    const list = serverStatus?.models;
    return list && list.length > 0 ? list : FALLBACK_MODELS;
  }, [serverStatus?.models]);

  const activeModelOption = useMemo(
    () =>
      modelOptions.find((m) => m.id === selectedModel) ??
      modelOptions[0] ??
      FALLBACK_MODELS[0],
    [modelOptions, selectedModel]
  );

  const renderInputBox = () => (
    <div className="composer-box-wrap">
      {acMatch && acMatch.items.length > 0 && (
        <div
          className="autocomplete-pop"
          role="listbox"
          aria-label="Pilih emiten"
        >
          {acMatch.items.map((item, idx) => (
            <button
              key={item.ticker}
              type="button"
              role="option"
              aria-selected={idx === acHighlight}
              className={
                idx === acHighlight
                  ? "autocomplete-item autocomplete-item-active"
                  : "autocomplete-item"
              }
              onMouseDown={(ev) => {
                ev.preventDefault();
                handleSelectAutocomplete(item.ticker);
              }}
            >
              <EmitenLogo
                ticker={item.ticker}
                logoPath={item.logo_path}
                size={26}
                label={item.short_name}
              />
              <div className="watch-meta">
                <div className="emiten-ticker">{item.ticker}</div>
                <div className="emiten-short-name">{item.short_name}</div>
              </div>
              <span className="ac-sector">{item.sector}</span>
            </button>
          ))}
        </div>
      )}

      <form
        className="composer-box"
        onSubmit={(e) => {
          e.preventDefault();
          void sendQuestion(draft);
        }}
      >
        <textarea
          ref={textareaRef}
          rows={1}
          className="composer-input"
          value={draft}
          placeholder="Tanya tentang emiten, rasio, atau laporan keuangan..."
          onChange={(e) => {
            setDraft(e.target.value);
            setCursorPos(e.target.selectionStart ?? e.target.value.length);
            setAcDismissedFor(null);
          }}
          onClick={(e) => {
            const target = e.currentTarget;
            setCursorPos(target.selectionStart ?? target.value.length);
          }}
          onKeyUp={(e) => {
            const target = e.currentTarget;
            setCursorPos(target.selectionStart ?? target.value.length);
          }}
          onKeyDown={handleComposerKeyDown}
          aria-label="Pertanyaan fundamental emiten"
        />

        <div className="composer-actions">
          <div className="model-picker-wrap" ref={modelPickerRef}>
            {modelMenuOpen && (
              <div
                className="model-menu-pop"
                role="listbox"
                aria-label="Pilih model bahasa"
              >
                {modelOptions.map((opt) => {
                  const active = opt.id === activeModelOption.id;
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      role="option"
                      aria-selected={active}
                      className={
                        active
                          ? "model-menu-item model-menu-item-active"
                          : "model-menu-item"
                      }
                      onClick={() => {
                        setSelectedModel(opt.id);
                        setModelMenuOpen(false);
                      }}
                    >
                      <div className="model-menu-head">
                        <span className="model-menu-label">{opt.label}</span>
                        <span className="model-menu-badge">{opt.badge}</span>
                        {active && (
                          <Check size={14} strokeWidth={2.2} className="model-menu-check" />
                        )}
                      </div>
                      <div className="model-menu-desc">{opt.description}</div>
                    </button>
                  );
                })}
              </div>
            )}

            <button
              type="button"
              className="model-picker-btn"
              onClick={() => setModelMenuOpen((v) => !v)}
              aria-haspopup="listbox"
              aria-expanded={modelMenuOpen}
              title={`Model aktif: ${activeModelOption.id} (${activeModelOption.badge})`}
            >
              <Cpu size={12} strokeWidth={1.85} />
              <span>{activeModelOption.label}</span>
              <ChevronDown size={11} strokeWidth={2} />
            </button>
          </div>

          {isStreaming ? (
            <button
              type="button"
              className="stop-btn"
              onClick={handleStopGeneration}
              aria-label="Hentikan respons"
              title="Hentikan respons"
            >
              <Square size={14} strokeWidth={0} fill="currentColor" />
            </button>
          ) : (
            <button
              type="submit"
              className="send-btn"
              disabled={!draft.trim()}
              aria-label="Kirim pertanyaan"
            >
              <ArrowUp size={18} strokeWidth={2} />
            </button>
          )}
        </div>
      </form>
    </div>
  );

  const cov = overview?.coverage;

  return (
    <div className="app-shell">
      <Sidebar
        open={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
        threads={threads}
        activeThreadId={activeThreadId}
        onNewChat={handleNewChat}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        issuers={overview?.issuers ?? []}
        issuersLoading={overviewLoading}
        onFillEmitenPrompt={handleFillEmitenPrompt}
        serverStatus={serverStatus}
        kaggleSession={kaggleSession}
        kaggleBusy={kaggleBusy}
        kaggleNote={kaggleWakeNote}
        onCheckServer={() => void handleManualServerCheck()}
        onShutdownKaggle={() => void handleShutdownKaggle()}
        onWakeKaggle={() => void handleWakeKaggle()}
      />

      <div className="main-col">
        {(!sidebarOpen || hasMessages) && (
          <header className={hasMessages ? "top-bar top-bar-chat" : "top-bar"}>
            <div className="top-bar-left">
              {!sidebarOpen && (
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setSidebarOpen(true)}
                  aria-label="Buka panel samping"
                >
                  <PanelLeftOpen size={18} strokeWidth={1.75} />
                </button>
              )}
              {hasMessages && activeThread && (
                <span className="top-title" title={activeThread.title}>
                  {activeThread.title}
                </span>
              )}
            </div>

            {hasMessages && activeTicker && (
              <div className="top-bar-right">
                <span className="active-ticker-chip">{activeTicker}</span>
              </div>
            )}
          </header>
        )}

        <main
          className={
            hasMessages ? "main-scroll" : "main-scroll main-scroll-empty"
          }
        >
          <div className="content-measure">
            {!hasMessages ? (
              <div className="empty-wrap">
                <h1 className="hero-headline">
                  Pahami fundamental saham, langsung dari laporan keuangannya.
                </h1>

                {renderInputBox()}

                <div className="suggestions-chips" role="list">
                  {SUGGESTION_CHIPS.map((promptText) => (
                    <button
                      key={promptText}
                      type="button"
                      className="suggestion-chip"
                      onClick={() => void sendQuestion(promptText)}
                    >
                      {promptText}
                    </button>
                  ))}
                </div>

                {overviewError && (
                  <div className="error-note" role="alert">
                    <span>{overviewError}</span>
                    <button
                      type="button"
                      className="retry-link"
                      onClick={() => void fetchOverview()}
                    >
                      Muat ulang
                    </button>
                  </div>
                )}

                <div className="landing-meta-stack">
                  <p className="disclaimer-line">
                    Bukan rekomendasi investasi. Data dari laporan keuangan resmi emiten.
                  </p>
                  {cov ? (
                    <p className="coverage-line">
                      Mencakup {cov.issuer_count} emiten, laporan s.d.{" "}
                      {cov.latest_period}, diperbarui {cov.updated_at}
                    </p>
                  ) : overviewLoading ? (
                    <p className="coverage-line">Memuat ringkasan cakupan data…</p>
                  ) : null}
                </div>
              </div>
            ) : (
              <div className="chat-thread">
                {messages.map((msg, idx) => {
                  if (msg.role === "user") {
                    return (
                      <div key={msg.id} className="msg-user-wrap">
                        <div className="msg-user-bubble">{msg.content}</div>
                      </div>
                    );
                  }

                  const uniqueSources = (msg.citations ?? []).filter(
                    (c, i, arr) =>
                      arr.findIndex(
                        (x) => x.doc === c.doc && x.page === c.page
                      ) === i
                  );

                  return (
                    <article key={msg.id} className="msg-assistant">
                      <div className="msg-prose-card">
                        {msg.error ? (
                          <div className="error-note" role="alert">
                            <div>
                              <p>{msg.error}</p>
                              {kaggleWakeNote && (
                                <p className="wake-status-note">{kaggleWakeNote}</p>
                              )}
                            </div>
                            {msg.error.toLowerCase().includes("model") && (
                              <button
                                type="button"
                                className="retry-link"
                                onClick={() => void handleWakeKaggle()}
                                disabled={kaggleBusy}
                              >
                                {kaggleBusy ? "Memicu..." : "Nyalakan Kaggle"}
                              </button>
                            )}
                          </div>
                        ) : msg.isStreaming && !msg.content ? (
                          <div className="typing-wrap" aria-label="Menulis jawaban">
                            <div className="typing-dots">
                              <span className="typing-dot" />
                              <span className="typing-dot" />
                              <span className="typing-dot" />
                            </div>
                            <p className="wake-status-note">
                              {msg.wakingHint
                                ? "Menyiapkan GPU Kaggle dan model Qwen3:8b (sekitar 2 menit pada start awal)…"
                                : msg.queueBusy
                                  ? `Menunggu giliran GPU (${msg.queueAhead || 1} antrean di depan), mohon tunggu…`
                                  : msg.expectsVisuals
                                    ? "Menyusun analisis dan grafik dari laporan teraudit…"
                                    : "Menyusun jawaban dari data teraudit…"}
                            </p>
                          </div>
                        ) : (
                          <>
                            {msg.content && <MarkdownProse content={msg.content} />}
                            {msg.stopped && (
                              <p className="stopped-note">
                                {msg.content.trim()
                                  ? "Dihentikan."
                                  : "Pembuatan jawaban dihentikan."}
                              </p>
                            )}
                          </>
                        )}
                      </div>

                      {msg.visuals && msg.visuals.length > 0 ? (
                        msg.visuals.map((block, vIdx) => (
                          <VisualBlockRenderer
                            key={`${msg.id}-v-${vIdx}`}
                            block={block}
                            logoMap={logoMap}
                          />
                        ))
                      ) : msg.isStreaming && msg.expectsVisuals ? (
                        <div
                          className="visual-skeleton"
                          aria-label="Menyiapkan grafik"
                        />
                      ) : null}

                      {uniqueSources.length > 0 && (
                        <div className="sources-row">
                          {uniqueSources.map((src, sIdx) => (
                            <button
                              key={`${msg.id}-s-${sIdx}`}
                              type="button"
                              className="source-chip"
                              onClick={() => setDrawerSource(src)}
                            >
                              <span>{src.doc}</span>
                              {typeof src.page === "number" && (
                                <span className="source-page">
                                  hal. {src.page}
                                </span>
                              )}
                            </button>
                          ))}
                        </div>
                      )}

                      {!msg.isStreaming && (
                        <div className="msg-actions">
                          {msg.content && (
                            <button
                              type="button"
                              className="action-chip-btn"
                              onClick={() =>
                                void handleCopyMessage(msg.id, msg.content)
                              }
                            >
                              {copiedId === msg.id ? (
                                <>
                                  <Check size={13} strokeWidth={1.75} />
                                  <span>Tersalin</span>
                                </>
                              ) : (
                                <>
                                  <Copy size={13} strokeWidth={1.75} />
                                  <span>Salin</span>
                                </>
                              )}
                            </button>
                          )}
                          <button
                            type="button"
                            className="action-chip-btn"
                            onClick={() => handleRegenerate(idx)}
                          >
                            <RotateCcw size={13} strokeWidth={1.75} />
                            <span>Ulangi</span>
                          </button>
                        </div>
                      )}
                    </article>
                  );
                })}
                <div ref={scrollBottomRef} />
              </div>
            )}
          </div>
        </main>

        {hasMessages && (
          <div className="composer-sticky">
            {renderInputBox()}
            <p className="disclaimer-line">
              Bukan rekomendasi investasi. Data dari laporan keuangan resmi emiten.
            </p>
          </div>
        )}
      </div>

      <EvidenceDrawer
        source={drawerSource}
        onClose={() => setDrawerSource(null)}
      />
    </div>
  );
}
