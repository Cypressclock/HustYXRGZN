"""Combine real experiment runs into one comparison table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .constants import LABEL_NAMES


def summarize(runs: list[Path], output_dir: Path) -> pd.DataFrame:
    rows = []
    metric_rows = []
    for run in runs:
        summary_path = run / "run_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing run summary: {summary_path}")
        with summary_path.open("r", encoding="utf-8") as handle:
            summary = json.load(handle)
        if summary.get("smoke_subset") or "SMOKE_ONLY" in summary:
            raise ValueError(
                f"Refusing to combine smoke-only or subset results: {summary_path}"
            )
        metrics = summary["test_metrics"]
        row = {
            "run": run.name,
            "model": summary["model"],
            "class_weighting": summary["class_weighting"],
            "augmentation": summary["augmentation"],
            "best_epoch": summary["best_epoch"],
            "epochs_requested": summary["epochs_requested"],
            "val_macro_auroc": float(
                pd.read_csv(run / "training_history.csv").sort_values(
                    "val_macro_auroc", ascending=False
                ).iloc[0]["val_macro_auroc"]
            ),
            **{
                f"macro_{metric}": metrics["macro"][metric]
                for metric in ("auroc", "auprc", "precision", "recall", "f1")
            },
            **{
                f"micro_{metric}": metrics["micro"][metric]
                for metric in ("auroc", "auprc", "precision", "recall", "f1")
            },
            "subset_accuracy": metrics["overall"]["subset_accuracy"],
            "hamming_loss": metrics["overall"]["hamming_loss"],
        }
        rows.append(row)
        for label in LABEL_NAMES:
            metric_rows.append(
                {
                    "run": run.name,
                    "label": label,
                    **metrics["per_class"][label],
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(
        output_dir / "run_comparison.csv", index=False, encoding="utf-8-sig"
    )
    per_class = pd.DataFrame(metric_rows)
    per_class.to_csv(
        output_dir / "per_class_comparison.csv", index=False, encoding="utf-8-sig"
    )
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        action="append",
        required=True,
        help="Experiment directory containing run_summary.json.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/comparison"))
    args = parser.parse_args()
    comparison = summarize(args.run, args.output_dir)
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()

