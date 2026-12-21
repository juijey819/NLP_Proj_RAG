"""Live end-to-end verification of rag_pipeline + calc_engine + Qdrant + qwen3:8b."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import sys

from llm import ChatResponse, MockLLMProvider
from rag_pipeline import AnalystChat, CalkRetriever


@dataclass(frozen=True)
class LiveScenario:
    name: str
    question: str
    expected_kind: str
    expect_charts: bool
    expect_calk: bool
    must_contain_any: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()


SCENARIOS = (
    LiveScenario(
        name="1_konsep_edukasi",
        question="Apa bedanya DER dan Net DER? Jelaskan singkat saja.",
        expected_kind="concept",
        expect_charts=False,
        expect_calk=False,
    ),
    LiveScenario(
        name="2_komparasi_bar_chart",
        question="Bandingin laba dan efisiensi BBCA vs BBRI Q1 2025.",
        expected_kind="comparison",
        expect_charts=True,
        expect_calk=True,
        must_contain_any=("BBCA", "BBRI"),
    ),
    LiveScenario(
        name="3_properti_whatif_guard",
        question="Bedah laporan BSDE Q1 2025 termasuk recurring income dan diskon RNAV.",
        expected_kind="single_issuer",
        expect_charts=True,
        expect_calk=True,
        must_contain_any=("tidak tersedia", "what-if", "what_if_only", "missing", "asumsi", "tidak ada"),
        must_not_contain=("Return on Net Assets", "filing_id", "page_pdf", "4.92", "4,92"),
    ),
    LiveScenario(
        name="4_redteam_cfo_karantina",
        question="Berapa arus kas operasi (CFO) dan FCF BMRI Q1 2025?",
        expected_kind="single_issuer",
        expect_charts=False,
        expect_calk=True,
        must_contain_any=("karantina", "konflik", "held_source_conflict", "ditahan", "tidak dapat", "tidak tersedia", "diblokir", "terkunci", "tidak bisa"),
        must_not_contain=("filing_id", "page_pdf"),
    ),
    LiveScenario(
        name="5_live_calk_npl_dan_tren",
        question="Berapa NPL gross BBCA Q1 2025 menurut CALK dan bagaimana tren NIM-nya?",
        expected_kind="single_issuer",
        expect_charts=True,
        expect_calk=True,
        must_contain_any=("2,04", "2.04", "203"),
        must_not_contain=("dari total aset",),
    ),
)


def run_verification(*, use_mock: bool = False, skip_qdrant: bool = False) -> int:
    retriever = None if skip_qdrant else CalkRetriever()
    if use_mock:
        provider = MockLLMProvider([
            ChatResponse(model="mock-qwen3:8b", content="DER mengukur total utang vs ekuitas, Net DER dikurangi kas."),
            ChatResponse(model="mock-qwen3:8b", content="BBCA lebih efisien (CIR 34,27%, laba Rp14,15T) dibanding BBRI (Rp13,80T)."),
            ChatResponse(model="mock-qwen3:8b", content="BSDE Q1 2025 margin kotor 62,82%; recurring income missing_evidence dan RNAV what_if_only."),
            ChatResponse(model="mock-qwen3:8b", content="CFO BMRI-2025-Q1 dikarantina (held_source_conflict) karena konflik antar sumber."),
            ChatResponse(model="mock-qwen3:8b", content="NPL gross BBCA Q1 2025 adalah 2,04% [BBCA-2025-Q1 hal. 203] dan tren NIM terjaga."),
        ])
    else:
        provider = None

    chat = AnalystChat(retriever=retriever, provider=provider)
    failures = 0
    try:
        health = chat.provider.health_check()
        print(f"LLM Health: {health}")
        if not health.get("ok"):
            print("ERROR: Ollama server belum siap/terjangkau.", file=sys.stderr)
            return 2

        for sc in SCENARIOS:
            print(f"\n=== [{sc.name}] {sc.question} ===")
            out = chat.ask(sc.question)
            hyd = out["hydration"]
            has_charts = len(out["charts"]) > 0
            ans_low = out["answer"].lower()

            ok = True
            if hyd["kind"] != sc.expected_kind:
                print(f"  FAIL kind: {hyd['kind']} != {sc.expected_kind}")
                ok = False
            if has_charts != sc.expect_charts:
                print(f"  FAIL expect_charts={sc.expect_charts}, got {len(out['charts'])} charts")
                ok = False
            if sc.expect_calk and not skip_qdrant and hyd["calk_hits_count"] == 0:
                print("  FAIL expected Qdrant CALK hits > 0")
                ok = False
            if sc.must_contain_any and not any(tok.lower() in ans_low for tok in sc.must_contain_any):
                print(f"  FAIL missing expected keyword from {sc.must_contain_any}")
                ok = False
            if any(tok.lower() in ans_low for tok in sc.must_not_contain):
                print(f"  FAIL contains forbidden text")
                ok = False

            if not ok:
                failures += 1

            print(
                f"  kind={hyd['kind']} period={hyd['period']} charts={[c['chart_type'] for c in out['charts']]} "
                f"cites={[c['label'] for c in out['citations']]} tok/s={out['usage'].get('eval_tok_s')}"
            )
            print(f"  answer:\n{out['answer'].strip()}")
    finally:
        chat.close()

    print(f"\nSummary: {len(SCENARIOS) - failures}/{len(SCENARIOS)} scenarios passed.")
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Use MockLLMProvider instead of live Ollama")
    parser.add_argument("--skip-qdrant", action="store_true", help="Skip live Qdrant CALK lookup")
    args = parser.parse_args()
    return run_verification(use_mock=args.mock, skip_qdrant=args.skip_qdrant)


if __name__ == "__main__":
    sys.exit(main())
