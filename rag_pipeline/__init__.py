"""Mode-less RAG + deterministic CalcEngine + Chart Gating pipeline."""

from rag_pipeline.adaptive_rag import (
    AdaptiveRetrievalResult,
    QueryPlan,
    VerificationReport,
    adaptive_retrieve_calk,
    plan_query,
    score_evidence_sufficiency,
    trim_evidence_prompt_to_budget,
    verify_and_repair_claims,
)
from rag_pipeline.calk_retriever import CalkHit, CalkRetriever
from rag_pipeline.chat import ANALYST_SYSTEM_PROMPT, AnalystChat, build_evidence_prompt
from rag_pipeline.guardrails import (
    InputScreenResult,
    redact_pii,
    sanitize_calk_excerpt,
    sanitize_user_text,
    screen_user_query,
    scrub_output_leakage,
    validate_tool_call_args,
)
from rag_pipeline.hydrator import (
    HydratedContext,
    build_charts,
    hydrate_context,
    resolve_period,
    resolve_tickers,
)

__all__ = [
    "ANALYST_SYSTEM_PROMPT",
    "AdaptiveRetrievalResult",
    "AnalystChat",
    "CalkHit",
    "CalkRetriever",
    "HydratedContext",
    "InputScreenResult",
    "QueryPlan",
    "VerificationReport",
    "adaptive_retrieve_calk",
    "build_charts",
    "build_evidence_prompt",
    "hydrate_context",
    "plan_query",
    "redact_pii",
    "resolve_period",
    "resolve_tickers",
    "sanitize_calk_excerpt",
    "sanitize_user_text",
    "score_evidence_sufficiency",
    "screen_user_query",
    "scrub_output_leakage",
    "trim_evidence_prompt_to_budget",
    "validate_tool_call_args",
    "verify_and_repair_claims",
]
