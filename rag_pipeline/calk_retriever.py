"""Hybrid Qdrant retriever for the audited 335-filing CALK collection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
from typing import Any

import numpy as np
import openvino as ov
from qdrant_client import QdrantClient, models
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://127.0.0.1:6341")
DEFAULT_GRPC_PORT = int(os.getenv("QDRANT_GRPC_PORT", "6342"))
DEFAULT_COLLECTION = "calk_2023_2025"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "rag" / "models" / "paraphrase-multilingual-minilm-l12-v2-e8f8c21"
DEFAULT_RERANKER_DIR = PROJECT_ROOT / "rag" / "models" / "mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_VOCAB_PATH = PROJECT_ROOT / "rag" / "calk_335" / "lexical_vocab.json"

MODEL_TOKENS = 128
_TERM_RE = re.compile(r"[^\W_]+", re.UNICODE)
# Matches lexical_vocab.json indexing stopwords from pilot_qdrant_calk.py.
_STOP_TERMS = frozenset(
    "yang dan pada dari dengan atau untuk dalam apa bagaimana apakah mana oleh sebagai antara "
    "ini itu tersebut telah adalah can is are was were a an and or in for to of each the what which how "
    "bca bbca kalbe klbf".split()
)


@dataclass(frozen=True)
class CalkHit:
    chunk_id: str
    filing_id: str
    ticker: str
    period: str
    page_pdf: int
    pdf_uri: str
    sha256: str
    score: float
    ranking: str
    text: str
    source_spans: list[dict[str, Any]]


def _sparse_terms(text: str) -> Counter[str]:
    words = _TERM_RE.findall(text.casefold())
    terms = [w for w in words if w not in _STOP_TERMS]
    terms.extend(
        f"{a} {b}"
        for a, b in zip(words, words[1:])
        if a not in _STOP_TERMS and b not in _STOP_TERMS
    )
    return Counter(terms)


class CalkRetriever:
    """Lazy hybrid Qdrant retriever (MiniLM OpenVINO + BM25 RRF + optional cross-encoder reranker)."""

    def __init__(
        self,
        *,
        url: str = DEFAULT_QDRANT_URL,
        grpc_port: int = DEFAULT_GRPC_PORT,
        collection: str = DEFAULT_COLLECTION,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        reranker_dir: Path | str = DEFAULT_RERANKER_DIR,
        vocab_path: Path | str = DEFAULT_VOCAB_PATH,
        device: str = "CPU",
        use_reranker: bool = False,
        sparse_weight: float = 0.80,
        dense_weight: float = 0.20,
    ) -> None:
        self.url = url
        self.grpc_port = grpc_port
        self.collection = collection
        self.model_dir = Path(model_dir)
        self.reranker_dir = Path(reranker_dir)
        self.vocab_path = Path(vocab_path)
        self.device = device
        self.use_reranker = use_reranker
        self.sparse_weight = sparse_weight
        self.dense_weight = dense_weight
        self._client: QdrantClient | None = None
        self._vocab: dict[str, list[Any]] | None = None
        self._tok: Tokenizer | None = None
        self._pad_id: int = 0
        self._graph: Any = None
        self._infer_req: Any = None
        self._rerank_tok: Any = None
        self._rerank_model: Any = None
        self._rerank_failed: bool = False

    def _ensure_loaded(self) -> None:
        if self._client is None:
            self._client = QdrantClient(
                url=self.url,
                grpc_port=self.grpc_port,
                prefer_grpc=True,
                timeout=20,
            )
        if self._vocab is None and self.vocab_path.is_file():
            self._vocab = json.loads(self.vocab_path.read_text(encoding="utf-8"))["vocabulary"]
        if self._infer_req is None and (self.model_dir / "minilm_mean_pool_verified.xml").is_file():
            self._tok = Tokenizer.from_file(str(self.model_dir / "tokenizer.json"))
            self._tok.no_truncation()
            self._tok.no_padding()
            self._pad_id = self._tok.token_to_id("<pad>") or 0
            core = ov.Core()
            xml = self.model_dir / "minilm_mean_pool_verified.xml"
            self._graph = core.compile_model(str(xml), self.device, {"PERFORMANCE_HINT": "LATENCY"})
            self._infer_req = self._graph.create_infer_request()

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def _ensure_reranker(self) -> bool:
        if self._rerank_model is not None and self._rerank_tok is not None:
            return True
        if self._rerank_failed or not (self.reranker_dir / "config.json").is_file():
            return False
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._rerank_tok = AutoTokenizer.from_pretrained(
                str(self.reranker_dir), local_files_only=True, fix_mistral_regex=True
            )
            mdl = AutoModelForSequenceClassification.from_pretrained(str(self.reranker_dir), local_files_only=True)
            mdl.eval()
            self._rerank_model = mdl
            return True
        except Exception:
            self._rerank_failed = True
            return False

    def _rerank_hits(self, query: str, hits: list[CalkHit]) -> list[CalkHit]:
        if len(hits) <= 1 or not self._ensure_reranker():
            return hits
        import torch

        pairs = [(query, h.text[:1200]) for h in hits]
        enc = self._rerank_tok(pairs, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            logits = self._rerank_model(**enc).logits.squeeze(-1).tolist()
        if isinstance(logits, (int, float)):
            logits = [float(logits)]
        max_prior = max((float(h.score) for h in hits), default=1.0) or 1.0
        rescored = []
        for h, lg in zip(hits, logits):
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(lg)))))
            norm_prior = float(h.score) / max_prior
            blended = 0.25 * prob + 0.75 * norm_prior
            rescored.append(replace(h, score=round(blended, 6), ranking=f"{h.ranking}+rerank"))
        rescored.sort(key=lambda item: item.score, reverse=True)
        return rescored

    def _encode_dense(self, query: str) -> list[float]:
        assert self._tok is not None and self._infer_req is not None
        ids_raw = self._tok.encode(query).ids[:MODEL_TOKENS] or [self._pad_id]
        length = min(MODEL_TOKENS, ((len(ids_raw) + 15) // 16) * 16)
        ids = np.full((1, length), self._pad_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        ids[0, : len(ids_raw)] = ids_raw
        mask[0, : len(ids_raw)] = 1
        out = self._infer_req.infer({0: ids, 1: mask})[self._graph.output(0)].astype(np.float32)
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.maximum(norm, 1e-12))[0].tolist()

    def _encode_sparse(self, query: str) -> models.SparseVector | None:
        if not self._vocab:
            return None
        weights = [self._vocab[t] for t in _sparse_terms(query) if t in self._vocab]
        if not weights:
            return None
        return models.SparseVector(
            indices=[int(i) for i, _ in weights],
            values=[float(w) for _, w in weights],
        )

    def search(
        self,
        query: str,
        *,
        ticker: str | None = None,
        period: str | None = None,
        limit: int = 5,
        use_reranker: bool | None = None,
        candidate_limit: int = 24,
    ) -> list[CalkHit]:
        if not query.strip() or limit <= 0:
            return []
        self._ensure_loaded()
        assert self._client is not None

        rerank_active = self.use_reranker if use_reranker is None else use_reranker
        target_pool = max(limit, candidate_limit) if rerank_active else limit

        must = [
            models.FieldCondition(key="section", match=models.MatchValue(value="calk")),
            models.FieldCondition(key="role", match=models.MatchValue(value="calk_text_evidence")),
        ]
        if ticker:
            must.append(models.FieldCondition(key="ticker", match=models.MatchValue(value=ticker.strip().upper())))
        if period:
            must.append(models.FieldCondition(key="period", match=models.MatchValue(value=period.strip().upper())))
        filt = models.Filter(must=must)

        dense = self._encode_dense(query) if self._infer_req is not None else None
        sparse = self._encode_sparse(query)
        prefetch_limit = max(64, target_pool * 4) if rerank_active else max(48, limit * 8)

        if sparse is not None and dense is not None:
            dn_pts = self._client.query_points(
                self.collection, query=dense, using="semantic", query_filter=filt, limit=prefetch_limit, with_payload=True
            ).points
            sp_pts = self._client.query_points(
                self.collection, query=sparse, using="lexical", query_filter=filt, limit=prefetch_limit, with_payload=True
            ).points

            page_meta: dict[tuple[str, int], dict[str, Any]] = {}
            page_texts: dict[tuple[str, int], list[str]] = {}
            dn_rank: dict[tuple[str, int], int] = {}
            sp_rank: dict[tuple[str, int], int] = {}

            for pt in sp_pts:
                p = pt.payload or {}
                pk = (str(p.get("filing_id", "")), int(p.get("page_pdf", 0)))
                txt = str(p.get("text", ""))
                if pk not in page_meta:
                    page_meta[pk] = dict(p) | {"_id": pt.id}
                if txt and txt not in page_texts.setdefault(pk, []) and len(page_texts[pk]) < 2:
                    page_texts[pk].append(txt)
                if pk not in sp_rank:
                    sp_rank[pk] = len(sp_rank) + 1

            for pt in dn_pts:
                p = pt.payload or {}
                pk = (str(p.get("filing_id", "")), int(p.get("page_pdf", 0)))
                txt = str(p.get("text", ""))
                if pk not in page_meta:
                    page_meta[pk] = dict(p) | {"_id": pt.id}
                if txt and txt not in page_texts.setdefault(pk, []) and len(page_texts[pk]) < 2:
                    page_texts[pk].append(txt)
                if pk not in dn_rank:
                    dn_rank[pk] = len(dn_rank) + 1

            scored_pages: list[tuple[tuple[str, int], float]] = []
            for pk in set(sp_rank) | set(dn_rank):
                s_sp = (1.0 / (10 + sp_rank[pk])) if pk in sp_rank else 0.0
                s_dn = (1.0 / (10 + dn_rank[pk])) if pk in dn_rank else 0.0
                scored_pages.append((pk, self.sparse_weight * s_sp + self.dense_weight * s_dn))
            scored_pages.sort(key=lambda kv: kv[1], reverse=True)

            hits = []
            for pk, w_score in scored_pages[:target_pool]:
                p = page_meta[pk]
                combined_txt = "\n".join(page_texts.get(pk, [])) or str(p.get("text", ""))
                hits.append(
                    CalkHit(
                        chunk_id=str(p.get("chunk_id", p.get("_id", ""))),
                        filing_id=str(p.get("filing_id", "")),
                        ticker=str(p.get("ticker", "")),
                        period=str(p.get("period", "")),
                        page_pdf=int(p.get("page_pdf", 0)),
                        pdf_uri=str(p.get("pdf_uri", "")),
                        sha256=str(p.get("sha256", "")),
                        score=round(float(w_score), 6),
                        ranking="weighted_rrf",
                        text=combined_txt,
                        source_spans=list(p.get("source_spans") or []),
                    )
                )
        elif dense is not None or sparse is not None:
            vec_query, vec_using, rank_label = (
                (dense, "semantic", "cosine") if dense is not None else (sparse, "lexical", "bm25")
            )
            points = self._client.query_points(
                self.collection,
                query=vec_query,
                using=vec_using,
                query_filter=filt,
                limit=max(target_pool * 4, limit * 5),
                with_payload=True,
            ).points
            seen_pages: set[tuple[str, int]] = set()
            hits = []
            for pt in points:
                p = pt.payload or {}
                page_key = (str(p.get("filing_id", "")), int(p.get("page_pdf", 0)))
                if page_key in seen_pages:
                    continue
                seen_pages.add(page_key)
                hits.append(
                    CalkHit(
                        chunk_id=str(p.get("chunk_id", pt.id)),
                        filing_id=str(p.get("filing_id", "")),
                        ticker=str(p.get("ticker", "")),
                        period=str(p.get("period", "")),
                        page_pdf=int(p.get("page_pdf", 0)),
                        pdf_uri=str(p.get("pdf_uri", "")),
                        sha256=str(p.get("sha256", "")),
                        score=round(float(pt.score), 6),
                        ranking=rank_label,
                        text=str(p.get("text", "")),
                        source_spans=list(p.get("source_spans") or []),
                    )
                )
                if len(hits) >= target_pool:
                    break
        else:
            hits = []

        if rerank_active and hits:
            hits = self._rerank_hits(query, hits)
        return hits[:limit]
