"""IndoFundamental deterministic financial calculation engine."""

from pathlib import Path
from typing import Any

from calc_engine.calculator import (
    DEFAULT_TARGET_DB,
    FinancialCalculator,
    MetricResult,
    STATUS_HELD_SOURCE_CONFLICT,
    STATUS_INCOMPATIBLE_SCOPE,
    STATUS_MISSING_EVIDENCE,
    STATUS_NOT_APPLICABLE,
    STATUS_OK,
    STATUS_PROXY_USED,
    STATUS_UNDEFINED,
    STATUS_WHAT_IF_ONLY,
)
from calc_engine.metric_registry import (
    ALL_BANK_GROUPS,
    ALL_GROUPS,
    ALL_NONFIN_GROUPS,
    METRIC_SPECS,
    MetricSpec,
    get_metrics_for_group,
    get_sector_priority,
)
from calc_engine.sector_profiles import (
    ISSUER_PROFILES,
    IssuerProfile,
    get_issuer_profile,
    get_peer_tickers,
)

DEFAULT_SOURCE_DB = Path(__file__).resolve().parent.parent / "indofundamental.duckdb"


def extract_all(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazy wrapper around ``calc_engine.xbrl_extractor.extract_all``."""
    from calc_engine.xbrl_extractor import extract_all as _impl

    return _impl(*args, **kwargs)


__all__ = [
    "ALL_BANK_GROUPS",
    "ALL_GROUPS",
    "ALL_NONFIN_GROUPS",
    "DEFAULT_SOURCE_DB",
    "DEFAULT_TARGET_DB",
    "FinancialCalculator",
    "ISSUER_PROFILES",
    "IssuerProfile",
    "METRIC_SPECS",
    "MetricResult",
    "MetricSpec",
    "get_sector_priority",
    "STATUS_HELD_SOURCE_CONFLICT",
    "STATUS_INCOMPATIBLE_SCOPE",
    "STATUS_MISSING_EVIDENCE",
    "STATUS_NOT_APPLICABLE",
    "STATUS_OK",
    "STATUS_PROXY_USED",
    "STATUS_UNDEFINED",
    "STATUS_WHAT_IF_ONLY",
    "extract_all",
    "get_issuer_profile",
    "get_metrics_for_group",
    "get_peer_tickers",
]
