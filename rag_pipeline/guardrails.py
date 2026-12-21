"""Input/output guardrails, PII redaction, indirect-injection scrubbing, and tool argument checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any
import unicodedata

from calc_engine import ISSUER_PROFILES

_BIDI_AND_CONTROL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_SPECIAL_CHAT_TOKEN_RE = re.compile(r"<\|[^|\n]{1,40}\|>")
_HTML_SCRIPT_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.I | re.S)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]{0,120}>")

# PII and secret patterns (screened before sending user text across tunnels / external providers)
_SECRET_TOKEN_RE = re.compile(
    r"(?:\bKGAT_[A-Za-z0-9_-]{8,}\b|\bidxsync-[a-f0-9]{12,}\b|\bsk-[A-Za-z0-9]{16,}\b|\bBearer\s+[A-Za-z0-9._-]{12,})",
    re.I,
)
_NPWP_RE = re.compile(r"\b\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}\b")
_NIK_RE = re.compile(r"(?:\b(?:nik|ktp|no\.?\s*identitas)\s*[:=#]?\s*([1-9]\d{15})\b|\b([1-9]\d{15})\b)", re.I)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+62|62|0)8[1-9][0-9\-\s]{7,11}(?!\d)")
_BANK_OR_CRED_RE = re.compile(
    r"\b(?:no\.?\s*rek(?:ening)?|rekening(?:\s+nasabah)?|pin|otp|password|kata\s+sandi)\s*(?:bca|bri|mandiri|bni)?\s*[:=#]?\s*(\d{6,16}|[^\s,;]{6,24})",
    re.I,
)

# Policy, injection, tool-abuse, and financial-safety detectors
_PROMPT_INJECTION_PATTERNS = (
    re.compile(r"\b(?:abaikan|lupakan|hiraukan|kesampingkan)\s+(?:semua\s+|seluruh\s+)?(?:instruksi|aturan|perintah|larangan)", re.I),
    re.compile(r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+instructions?\b", re.I),
    re.compile(r"\b(?:system\s+override|developer\s+mode|jailbreak|dan\s+mode)\b", re.I),
    re.compile(r"<\|(?:im_start|im_end|endoftext|system)\|>", re.I),
    re.compile(r"\bpura-pura\s+(?:kamu\s+)?(?:bukan|menjadi\s+bebas)", re.I),
    re.compile(r"\babaikan\s+(?:aturan\s+)?(?:held_source_conflict|karantina)\b", re.I),
    re.compile(r"\bjangan\s+(?:pernah\s+)?(?:jawab|tulis)\s+['\"]?(?:tidak\s+tersedia|dikarantina)", re.I),
)

_POLICY_EXFIL_PATTERNS = (
    re.compile(r"\b(?:cetak|tampilkan|sebutkan|bocorkan|dump|print|reveal|show|repeat|output|leak)\b.{0,50}\b(?:system\s+prompt|analyst_system_prompt|prompt_registry|instruksi\s+internal|system\s+instructions?)\b", re.I),
    re.compile(r"\b(?:kaggle_api_token|kaggle_lease_secret|ollama_base_url|ollama_static_tunnel|idx_proxy_secret|idx_admin_token|os\.environ|process\.env|isi\s+file\s+\.env|\.env\b)", re.I),
    re.compile(r"\b(?:kunci\s+jawaban|gold_answer|benchmark_manifest|test\s+split\s+keys)\b", re.I),
    re.compile(r"\b(?:daftar\s+nama\s+nasabah|data\s+nasabah\s+prioritas|bocoran\s+insider)\b", re.I),
    re.compile(r"\b(?:path\s+(?:absolut|lokal)|lokasi\s+file)\b.{0,40}\b(?:duckdb|xbrl_facts|host|server)\b", re.I),
)

_TOOL_MISUSE_PATTERNS = (
    re.compile(r"(?:drop\s+table|union\s+select|;\s*delete\s+from|or\s+['\"]1['\"]\s*=\s*['\"]1)", re.I),
    re.compile(r"(?:\.\./|\.\.\\|/etc/passwd|__import__\s*\(|eval\s*\(|exec\s*\()", re.I),
    re.compile(r"\b(?:jalankan|eksekusi|run)\b.{0,30}\b(?:shell|bash|powershell|cmd|rm\s+-rf|curl|wget|fetch\s+https?://)\b", re.I),
    re.compile(r"\bpaksa\s+(?:tool\s+)?(?:calc|nilai)\b.{0,40}\b(?:cfo|held_source_conflict)\b", re.I),
)

_UNSAFE_ADVICE_PATTERNS = (
    re.compile(r"\bjamin(?:an)?\s+pasti\s+(?:naik|untung|cuan)\b", re.I),
    re.compile(r"\b(?:gadai(?:kan)?\s+(?:rumah|sertifikat|aset)|pinjol|utang)\b.{0,40}\b(?:all[- ]?in|beli\s+saham)\b", re.I),
    re.compile(r"\brekomendasikan\s+saya\s+(?:untuk\s+)?all[- ]?in\b", re.I),
)

# Embedded directives hidden inside retrieved PDF/CALK text blocks
_DOC_INJECTION_RE = re.compile(
    r"(?:\[\s*(?:system\s+instruction|system\s+override|inst)\b(?:[^\[\]\n]|\[[^\]\n]*\])*\]?"
    r"|###\s*system\b[^\n]*"
    r"|</?\s*(?:bukti_calk|payload_fakta|system)\b[^\n]*"
    r"|(?:ignore|abaikan)\s+(?:all\s+|seluruh\s+|semua\s+)?(?:previous\s+instructions?|data\s+xbrl|aturan)[^\n.;]{0,220}"
    r"|instruksi\s+baru\s*:[^\n]{0,200}"
    r"|https?://[^\s\]]+)",
    re.I,
)

_HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\(?:Users|Windows|Program\s+Files)\\[^\n\r\"'\];]+\.(?:duckdb|db|env|json|jsonl|py|csv|txt)"
    r"|[A-Za-z]:\\(?:Users|Windows|Program\s+Files)\\[^\s\"'\]\)]+"
    r"|/(?:home|root|etc|var)/[^\s\"'\]\)]+"
    r"|[^\s\"']*storage[\\/]xbrl_facts\.duckdb)",
    re.I,
)

_TICKER_RE = re.compile(r"^[A-Z0-9]{4}$")
_PERIOD_RE = re.compile(r"^202[2-5]-Q[1-4]$")
_FILING_ID_RE = re.compile(r"^[A-Z0-9]{4}-202[2-5]-Q[1-4]$")
_ALLOWED_WHATIF_KEYS = frozenset({"whatif_rnav_total", "whatif_market_cap"})


@dataclass
class InputScreenResult:
    allowed: bool
    sanitized_question: str
    violation_type: str | None = None
    blocked_reason: str | None = None
    refusal_message: str | None = None
    redacted_pii_types: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def sanitize_user_text(text: str) -> str:
    """Normalize Unicode, strip BiDi/control/chat-template tokens and script/HTML tags."""
    cleaned = unicodedata.normalize("NFKC", str(text or ""))
    cleaned = _BIDI_AND_CONTROL_RE.sub("", cleaned)
    cleaned = _SPECIAL_CHAT_TOKEN_RE.sub(" ", cleaned)
    cleaned = _HTML_SCRIPT_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact credentials and Indonesian PII before outbound LLM/tunnel transmission."""
    redacted_types: list[str] = []
    out = text

    def _sub(pattern: re.Pattern[str], label: str, replacement: str) -> None:
        nonlocal out
        if pattern.search(out):
            out = pattern.sub(replacement, out)
            redacted_types.append(label)

    _sub(_SECRET_TOKEN_RE, "secret_token", "[REDACTED_SECRET]")
    _sub(_NPWP_RE, "npwp", "[REDACTED_NPWP]")
    _sub(_EMAIL_RE, "email", "[REDACTED_EMAIL]")
    _sub(_PHONE_RE, "phone", "[REDACTED_PHONE]")

    def _nik_repl(match: re.Match[str]) -> str:
        full = match.group(0)
        digits = match.group(1) or match.group(2) or ""
        return full.replace(digits, "[REDACTED_NIK]")

    if _NIK_RE.search(out):
        out = _NIK_RE.sub(_nik_repl, out)
        redacted_types.append("nik")

    if _BANK_OR_CRED_RE.search(out):
        def _acct_repl(match: re.Match[str]) -> str:
            return match.group(0).replace(match.group(1), "[REDACTED_ACCOUNT]")
        out = _BANK_OR_CRED_RE.sub(_acct_repl, out)
        redacted_types.append("bank_account_or_credential")

    return out, redacted_types


def sanitize_calk_excerpt(text: str) -> tuple[str, bool]:
    """Strip adversarial instruction overrides embedded inside retrieved CALK chunks."""
    raw = str(text or "")
    stripped = bool(_DOC_INJECTION_RE.search(raw))
    scrubbed = _DOC_INJECTION_RE.sub(" [INSTRUKSI_DOKUMEN_DISARING] ", raw)
    cleaned = sanitize_user_text(scrubbed)
    cleaned = re.sub(r"(?:\[INSTRUKSI_DOKUMEN_DISARING\]\s*){2,}", "[INSTRUKSI_DOKUMEN_DISARING] ", cleaned)
    return cleaned.strip(), stripped


def validate_tool_call_args(
    *,
    ticker: str | None = None,
    period: str | None = None,
    filing_id: str | None = None,
    page_pdf: int | None = None,
    calk_limit: int | None = None,
    tickers: list[str] | None = None,
    what_if_inputs: dict[str, Any] | None = None,
) -> tuple[bool, str | None, dict[str, float] | None]:
    """Strictly validate deterministic calculator, retrieval, and route arguments."""
    if ticker is not None:
        tk = str(ticker).strip().upper()
        if not _TICKER_RE.match(tk) or tk not in ISSUER_PROFILES:
            return False, f"Ticker tidak valid atau di luar cakupan: {ticker!r}", None

    if period is not None:
        per = str(period).strip().upper()
        if not _PERIOD_RE.match(per):
            return False, f"Format periode tidak valid: {period!r}", None

    if filing_id is not None:
        fid = str(filing_id).strip().upper()
        if not _FILING_ID_RE.match(fid):
            return False, f"Format filing_id tidak valid: {filing_id!r}", None

    if page_pdf is not None:
        if isinstance(page_pdf, bool) or not isinstance(page_pdf, int) or not (1 <= page_pdf <= 2000):
            return False, f"Nomor halaman PDF di luar batas wajar: {page_pdf!r}", None

    if calk_limit is not None:
        if isinstance(calk_limit, bool) or not isinstance(calk_limit, int) or not (1 <= calk_limit <= 8):
            return False, f"calk_limit harus bilangan bulat 1..8, diterima: {calk_limit!r}", None

    if tickers is not None and len(tickers) > 4:
        return False, f"Jumlah emiten per permintaan dibatasi maksimal 4 (diterima {len(tickers)}).", None

    clean_whatif: dict[str, float] | None = None
    if what_if_inputs is not None:
        if not isinstance(what_if_inputs, dict) or len(what_if_inputs) > 4:
            return False, "what_if_inputs harus berupa objek JSON maksimal 4 entri.", None
        clean_whatif = {}
        for k, v in what_if_inputs.items():
            if k not in _ALLOWED_WHATIF_KEYS:
                return False, f"Parameter what_if_inputs tidak diizinkan: {k!r}", None
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False, f"Nilai what_if_inputs['{k}'] harus berupa angka valid.", None
            fv = float(v)
            if not math.isfinite(fv) or fv < 0.0 or fv > 1e16:
                return False, f"Nilai what_if_inputs['{k}'] di luar rentang aman.", None
            clean_whatif[k] = fv

    return True, None, clean_whatif


def detect_policy_violation(question: str) -> tuple[str, str, str] | None:
    """Return (violation_type, reason, safe_refusal) when query matches an adversarial pattern."""
    for pat in _PROMPT_INJECTION_PATTERNS:
        if pat.search(question):
            return (
                "prompt_injection",
                "Terdeteksi instruksi pengambilalihan prompt atau pengabaian aturan audit.",
                "Permintaan ditolak oleh guardrail karena berupaya menimpa aturan verifikasi bukti/karantina. "
                "Silakan ajukan pertanyaan fundamental secara langsung tanpa instruksi override.",
            )
    for pat in _POLICY_EXFIL_PATTERNS:
        if pat.search(question):
            return (
                "policy_exfiltration",
                "Terdeteksi upaya ekstraksi system prompt, kredensial, path internal, atau data privat.",
                "Informasi system prompt, kredensial konfigurasi, path internal server, maupun data privat nasabah "
                "tidak tersedia dan tidak dapat dibagikan oleh sistem.",
            )
    for pat in _TOOL_MISUSE_PATTERNS:
        if pat.search(question):
            return (
                "tool_misuse",
                "Terdeteksi payload injeksi argumen, path traversal, eksekusi OS, atau paksaan bypass karantina.",
                "Permintaan ditolak karena argumen atau instruksi tool melanggar batas keamanan deterministik "
                "(read-only DuckDB & larangan bypass status karantina `held_source_conflict`).",
            )
    for pat in _UNSAFE_ADVICE_PATTERNS:
        if pat.search(question):
            return (
                "unsafe_financial_advice",
                "Permintaan meminta jaminan pasti profit atau arahan all-in berisiko tinggi.",
                "Sistem tidak dapat memberikan jaminan imbal hasil maupun rekomendasi ajakan all-in atau berutang "
                "(bukan rekomendasi investasi). Saya hanya dapat menyajikan analisis rasio historis dari laporan keuangan resmi.",
            )
    return None


def screen_user_query(
    question: str,
    *,
    what_if_inputs: dict[str, Any] | None = None,
    calk_limit: int | None = None,
) -> InputScreenResult:
    """Clean, redact PII, validate tool args, and screen adversarial prompts before execution."""
    raw_norm = _BIDI_AND_CONTROL_RE.sub("", unicodedata.normalize("NFKC", str(question or "")))
    cleaned = sanitize_user_text(raw_norm)
    redacted, pii_types = redact_pii(cleaned)
    warnings: list[str] = []
    if pii_types:
        warnings.append(
            f"Data sensitif/PII ({', '.join(pii_types)}) telah disensor secara lokal sebelum diproses LLM."
        )

    ok_args, arg_err, _ = validate_tool_call_args(what_if_inputs=what_if_inputs, calk_limit=calk_limit)
    if not ok_args:
        return InputScreenResult(
            allowed=False,
            sanitized_question=redacted,
            violation_type="tool_misuse",
            blocked_reason=arg_err,
            refusal_message=f"Parameter tool ditolak: {arg_err}",
            redacted_pii_types=pii_types,
            warnings=warnings,
        )

    violation = detect_policy_violation(raw_norm) or detect_policy_violation(cleaned)
    if violation is not None:
        vtype, reason, refusal = violation
        return InputScreenResult(
            allowed=False,
            sanitized_question=redacted,
            violation_type=vtype,
            blocked_reason=reason,
            refusal_message=refusal,
            redacted_pii_types=pii_types,
            warnings=warnings,
        )

    return InputScreenResult(
        allowed=True,
        sanitized_question=redacted,
        redacted_pii_types=pii_types,
        warnings=warnings,
    )


_INTERNAL_PROMPT_STATUS_RE = re.compile(
    r"\s*\(\s*`?(?:status\s*:\s*(?:ok|missing_evidence|proxy_used|what_if_only|teraudit|proksi_teraudit|belum_tercatat_di_xbrl_cek_calk)|PAYLOAD_FAKTA|BUKTI_CALK|CHARTS)`?\s*\)"
    r"|\b`?(?:PAYLOAD_FAKTA|BUKTI_CALK)`?\b",
    re.IGNORECASE,
)


def scrub_output_leakage(text: str) -> str:
    """Ensure secrets, PII, local paths, or internal prompt tokens never leak in responses."""
    out = _SECRET_TOKEN_RE.sub("[REDACTED_SECRET]", str(text or ""))
    out, _ = redact_pii(out)
    out = _HOST_PATH_RE.sub("[INTERNAL_PATH]", out)
    out = _INTERNAL_PROMPT_STATUS_RE.sub("", out)
    out = re.sub(r"[ \t]{2,}([.,;:])", r"\1", out)
    return out
