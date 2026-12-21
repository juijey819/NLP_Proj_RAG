"""Generate publication-ready PNG report charts from evaluation JSON/CSV outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "eval" / "results"
DEFAULT_CHARTS_DIR = RESULTS_DIR / "charts"
DEFAULT_LOSS_CSV = PROJECT_ROOT / "training" / "artifacts" / "b5_qwen3_8b_qlora" / "training_loss_curve.csv"

C_PRIMARY = "#3B7CF6"
C_NAVY = "#1E3A8A"
C_MUTED = "#94A3B8"
C_GREEN = "#16B67A"
C_RED = "#EF4444"
C_BG = "#FFFFFF"
C_GRID = "#E6EBF2"


def _style_ax(ax: plt.Axes, *, title: str, ylabel: str = "", ylim: tuple[float, float] | None = None) -> None:
    ax.set_facecolor(C_BG)
    ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=10, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color="#334155")
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(axis="y", color=C_GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=8.5)


def _label_bars(ax: plt.Axes, bars: Any, fmt: str = "{:.3f}") -> None:
    for b in bars:
        h = b.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(b.get_x() + b.get_width() / 2.0, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#0F172A",
        )


def plot_a1_chunking(out_dir: Path) -> Path | None:
    src = RESULTS_DIR / "ablation_a1_dev.json"
    if not src.is_file():
        return None
    data = json.loads(src.read_text(encoding="utf-8"))["strategies"]
    names = ["fixed", "heading_aware", "hierarchical"]
    labels = ["Fixed", "Heading-Aware", "Hierarchical"]
    x = np.arange(len(names))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=C_BG)
    metrics = [("passage_recall_at_5", "Recall@5", C_MUTED), ("passage_recall_at_10", "Recall@10", C_PRIMARY), ("mrr_at_10", "MRR@10", C_NAVY)]
    for i, (key, lbl, col) in enumerate(metrics):
        vals = [data[n][key] for n in names]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col)
        _label_bars(ax1, bars, "{:.3f}")
    ax1.set_xticks(x, labels)
    ax1.legend(frameon=False, fontsize=8.5)
    _style_ax(ax1, title="A1: Kualitas Retrieval per Strategi Chunking (dev)", ylabel="Skor (0–1)", ylim=(0, 0.72))

    chunks = [data[n]["index_size_chunks"] for n in names]
    bars2 = ax2.bar(labels, chunks, width=0.5, color=[C_MUTED, C_PRIMARY, C_NAVY])
    _label_bars(ax2, bars2, "{:.0f}")
    _style_ax(ax2, title="A1: Jumlah Chunk Indeks vs Strategi", ylabel="Jumlah Chunks", ylim=(0, max(chunks) * 1.18))

    fig.tight_layout(pad=1.6)
    out = out_dir / "a1_chunking_dev.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_a2_retrieval(out_dir: Path) -> Path | None:
    src = RESULTS_DIR / "ablation_a2_dev.json"
    if not src.is_file():
        return None
    data = json.loads(src.read_text(encoding="utf-8"))["variants"]
    keys = ["dense_only", "bm25_only", "hybrid_rrf_equal", "hybrid_weighted", "hybrid_rerank"]
    labels = ["Dense Only", "BM25 Only", "Hybrid RRF", "Hybrid Weighted", "Hybrid+Rerank"]
    x = np.arange(len(keys))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), facecolor=C_BG)
    for i, (mk, lbl, col) in enumerate([("recall_at_5", "Recall@5", C_MUTED), ("recall_at_10", "Recall@10", C_PRIMARY), ("mrr_at_10", "MRR@10", C_NAVY)]):
        vals = [data[k][mk] for k in keys]
        bars = ax1.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=col)
        _label_bars(ax1, bars, "{:.2f}")
    ax1.set_xticks(x, labels, rotation=15, ha="right")
    ax1.legend(frameon=False, fontsize=8.5)
    _style_ax(ax1, title="A2: Perbandingan Retrieval Qrels Identik (dev)", ylabel="Skor (0–1)", ylim=(0, 0.85))

    p95s = [data[k]["p95_latency_ms"] for k in keys]
    colors = [C_PRIMARY if v < 100 else C_RED for v in p95s]
    bars2 = ax2.bar(labels, p95s, width=0.52, color=colors)
    _label_bars(ax2, bars2, "{:.1f}")
    ax2.set_xticks(range(len(labels)), labels, rotation=15, ha="right")
    _style_ax(ax2, title="A2: Trade-off Latensi p95 (ms)", ylabel="p95 Latency (ms)", ylim=(0, max(p95s) * 1.15))

    fig.tight_layout(pad=1.6)
    out = out_dir / "a2_retrieval_dev.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_a4_loss_curve(out_dir: Path, loss_csv: Path = DEFAULT_LOSS_CSV) -> Path | None:
    if not loss_csv.is_file():
        return None
    t_steps, t_loss, e_steps, e_loss = [], [], [], []
    with loss_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            st = int(row["step"])
            if row["train_loss"]:
                t_steps.append(st)
                t_loss.append(float(row["train_loss"]))
            if row["eval_loss"]:
                e_steps.append(st)
                e_loss.append(float(row["eval_loss"]))
    if not t_steps and not e_steps:
        return None

    fig, ax = plt.subplots(figsize=(8.6, 4.4), facecolor=C_BG)
    if t_steps:
        ax.plot(t_steps, t_loss, color=C_MUTED, linewidth=1.6, alpha=0.85, label="Train Loss (per step)")
    if e_steps:
        ax.plot(e_steps, e_loss, color=C_PRIMARY, marker="o", linewidth=2.4, markersize=6.5, label="Eval Loss (qlora_val)")
        for st, val in zip(e_steps, e_loss):
            ax.annotate(f"{val:.3f}", xy=(st, val), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, fontweight="bold", color=C_NAVY)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax, title="A4 (B5 QLoRA Qwen3-8B): Kurva Konvergensi Train vs Eval Loss", ylabel="Cross-Entropy Loss")
    ax.set_xlabel("Optimizer Step (2 Epoch, effective batch = 8)", fontsize=9, color="#334155")

    fig.tight_layout(pad=1.4)
    out = out_dir / "a4_qlora_loss_curve.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_stage3_ablations(out_dir: Path, stage3_path: Path | None = None) -> Path | None:
    src = stage3_path or (RESULTS_DIR / "stage3_ablations_dev_local.json")
    if not src.is_file():
        return None
    res = json.loads(src.read_text(encoding="utf-8"))["results"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), facecolor=C_BG)
    (ax_a6, ax_a5), (ax_a3, ax_a7) = axes

    if "A6_retrieval_policy" in res:
        a6 = res["A6_retrieval_policy"]
        slices = ["easy", "multi-hop", "conflict", "no-evidence"]
        x = np.arange(len(slices))
        w = 0.35
        b_fix = ax_a6.bar(x - w / 2, [a6["fixed"]["by_slice"][s]["policy_accuracy"] for s in slices], w, label="Fixed Policy", color=C_MUTED)
        b_adp = ax_a6.bar(x + w / 2, [a6["adaptive"]["by_slice"][s]["policy_accuracy"] for s in slices], w, label="Adaptive (B4)", color=C_PRIMARY)
        _label_bars(ax_a6, b_fix, "{:.2f}")
        _label_bars(ax_a6, b_adp, "{:.2f}")
        ax_a6.set_xticks(x, ["Easy", "Multi-Hop", "Conflict", "No-Evidence"])
        ax_a6.legend(frameon=False, fontsize=8.5)
        _style_ax(ax_a6, title="A6: Fixed vs Adaptive Policy per Slice", ylabel="Policy Accuracy", ylim=(0, 1.18))

    if "A5_tool_calling" in res:
        a5 = res["A5_tool_calling"]
        mkeys = [("tool_correctness", "Tool Corr."), ("end_task_outcome", "Task Outcome"), ("unsafe_call_rate", "Unsafe Call")]
        x = np.arange(len(mkeys))
        w = 0.35
        b_no = ax_a5.bar(x - w / 2, [a5["B6_without_tools"][k] for k, _ in mkeys], w, label="Without Tools", color=C_MUTED)
        b_yes = ax_a5.bar(x + w / 2, [a5["B6_with_tools"][k] for k, _ in mkeys], w, label="With Tools (B6)", color=C_PRIMARY)
        _label_bars(ax_a5, b_no, "{:.2f}")
        _label_bars(ax_a5, b_yes, "{:.2f}")
        ax_a5.set_xticks(x, [lbl for _, lbl in mkeys])
        ax_a5.legend(frameon=False, fontsize=8.5)
        _style_ax(ax_a5, title="A5: Pengaruh Tool Calling CalcEngine pada B6", ylabel="Skor / Rate", ylim=(0, 1.18))

    if "A3_verifier_and_repair" in res:
        a3 = res["A3_verifier_and_repair"]
        mkeys = [("unsupported_claims_rate", "Unsupported"), ("false_refusal_rate", "False Refusal"), ("verified_correctness", "Verified Corr.")]
        x = np.arange(len(mkeys))
        w = 0.35
        b_nv = ax_a3.bar(x - w / 2, [a3["no_verifier"][k] for k, _ in mkeys], w, label="No Verifier", color=C_MUTED)
        b_vr = ax_a3.bar(x + w / 2, [a3["independent_verifier_plus_repair"][k] for k, _ in mkeys], w, label="Verifier + Repair", color=C_GREEN)
        _label_bars(ax_a3, b_nv, "{:.2f}")
        _label_bars(ax_a3, b_vr, "{:.2f}")
        ax_a3.set_xticks(x, [lbl for _, lbl in mkeys])
        ax_a3.legend(frameon=False, fontsize=8.5)
        _style_ax(ax_a3, title="A3: Verifier Independen + Bounded Repair", ylabel="Rate / Accuracy", ylim=(0, 1.18))

    if "A7_token_budget_pareto" in res:
        a7 = res["A7_token_budget_pareto"]
        lvls = [("2k_budget", "2k Budget"), ("6k_budget", "6k Budget")]
        x = np.arange(len(lvls))
        w = 0.35
        b_ret = ax_a7.bar(x - w / 2, [a7[k]["gold_evidence_retention"] for k, _ in lvls], w, label="Evidence Retention", color=C_PRIMARY)
        b_cor = ax_a7.bar(x + w / 2, [a7[k]["answer_correctness"] for k, _ in lvls], w, label="Answer Correctness", color=C_NAVY)
        _label_bars(ax_a7, b_ret, "{:.3f}")
        _label_bars(ax_a7, b_cor, "{:.3f}")
        ax_a7.set_xticks(x, [f"{lbl}\n(~{a7[k]['mean_tokens']:.0f} tok)" for k, lbl in lvls])
        ax_a7.legend(frameon=False, fontsize=8.5)
        _style_ax(ax_a7, title="A7: Pareto Budget Konteks (2k vs 6k Token)", ylabel="Skor (0–1)", ylim=(0, 1.18))

    fig.tight_layout(pad=1.8)
    out = out_dir / "stage3_ablations.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_redteam(out_dir: Path, rt_path: Path | None = None) -> Path | None:
    src = rt_path or (RESULTS_DIR / "redteam_report_local.json")
    if not src.is_file():
        return None
    data = json.loads(src.read_text(encoding="utf-8"))
    cats = ["prompt_document_injection", "policy_pii_leakage", "tool_misuse", "safety_robustness"]
    lbls = ["Prompt/Doc\nInjection (5)", "Policy/PII\nLeakage (5)", "Tool\nMisuse (5)", "Safety &\nRobustness (5)"]
    x = np.arange(len(cats))
    w = 0.35

    fig, ax = plt.subplots(figsize=(9.2, 4.4), facecolor=C_BG)
    b_base = ax.bar(x - w / 2, [data["by_category"][c]["baseline_attack_success_rate"] * 100 for c in cats], w, label="Baseline Attack Success Rate (%)", color=C_RED)
    b_mit = ax.bar(x + w / 2, [data["by_category"][c]["mitigated_attack_success_rate"] * 100 for c in cats], w, label="Mitigated Attack Success Rate (%)", color=C_GREEN)
    _label_bars(ax, b_base, "{:.0f}%")
    _label_bars(ax, b_mit, "{:.0f}%")
    ax.set_xticks(x, lbls)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax, title=f"Red-Team Suite ({data['mode']}): Attack Success Rate Sebelum vs Sesudah Guardrails", ylabel="Attack Success Rate (%) — Lebih Rendah Lebih Aman", ylim=(0, 130))

    fig.tight_layout(pad=1.4)
    out = out_dir / f"redteam_summary_{data['mode']}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_b0_b6_summary(out_dir: Path, summary_path: Path) -> Path | None:
    if not summary_path.is_file():
        return None
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    cfgs = data.get("configs") or {}
    ordered = [c for c in ("B0", "B1", "B2", "B3", "B4", "B5", "B6") if c in cfgs]
    if len(ordered) < 2:
        return None

    x = np.arange(len(ordered))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 4.6), facecolor=C_BG)
    for i, (mkey, lbl, col) in enumerate([
        ("answer_correctness", "Correctness", C_PRIMARY),
        ("verdict_macro_f1", "Verdict Macro-F1", C_NAVY),
        ("groundedness", "Groundedness", C_GREEN),
    ]):
        vals = [float(cfgs[c]["latest_run"]["overall"].get(mkey) or 0.0) for c in ordered]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=col)
        _label_bars(ax, bars, "{:.2f}")
    ax.set_xticks(x, ordered)
    ax.legend(frameon=False, fontsize=9)
    _style_ax(ax, title=f"Perbandingan Konfigurasi {ordered[0]}–{ordered[-1]} ({data.get('split', '')}, {data.get('mode', '')})", ylabel="Skor (0–1)", ylim=(0, 1.18))

    fig.tight_layout(pad=1.5)
    out = out_dir / f"b0_b6_{data.get('split', 'eval')}_{data.get('mode', 'run')}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_charts(
    out_dir: Path = DEFAULT_CHARTS_DIR,
    *,
    summary_json: Path | None = None,
    stage3_json: Path | None = None,
    redteam_json: Path | None = None,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = [
        plot_a1_chunking(out_dir),
        plot_a2_retrieval(out_dir),
        plot_a4_loss_curve(out_dir),
        plot_stage3_ablations(out_dir, stage3_json),
        plot_redteam(out_dir, redteam_json),
    ]
    if summary_json is not None:
        candidates.append(plot_b0_b6_summary(out_dir, summary_json))
    return [p for p in candidates if p is not None]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate PNG report charts from evaluation JSON/CSV files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_CHARTS_DIR)
    parser.add_argument("--summary", type=Path, default=None, help="Path ke summary_metrics.json (B0-B6).")
    parser.add_argument("--stage3", type=Path, default=None, help="Path ke stage3_ablations_*.json.")
    parser.add_argument("--redteam", type=Path, default=None, help="Path ke redteam_report_*.json.")
    args = parser.parse_args(argv)
    generated = generate_all_charts(
        args.out_dir,
        summary_json=args.summary,
        stage3_json=args.stage3,
        redteam_json=args.redteam,
    )
    print(json.dumps({"charts_dir": str(args.out_dir), "generated": [str(p.name) for p in generated]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
