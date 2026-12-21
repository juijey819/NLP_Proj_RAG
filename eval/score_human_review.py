"""Score blind 2-annotator human review CSV and export inter-annotator agreement + adjudication log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import compute_human_agreement


def main() -> None:
    parser = argparse.ArgumentParser(description="Hitung % agreement, Cohen's kappa, dan log adjudikasi dari CSV anotasi blind.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "human_review_blind.csv",
        help="Path ke file CSV hasil anotasi 2 annotator.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "human_review_report.json",
        help="Path output laporan agreement JSON.",
    )
    args = parser.parse_args()
    report = compute_human_agreement(args.csv)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
