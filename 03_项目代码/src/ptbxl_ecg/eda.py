"""Dataset exploration for PTB-XL metadata and the five-label target."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import LABEL_MEANINGS_ZH, LABEL_NAMES, SPLIT_TO_FOLDS
from .data import build_metadata_index, patient_leakage_report
from .utils import write_json


def _plot_label_distribution(summary: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8.2, 4.6))
    colors = ["#2A6F97", "#D95F59", "#E9A23B", "#4C956C", "#7B61A8"]
    bars = axis.bar(
        summary["label"],
        summary["positive_records"],
        color=colors,
        width=0.68,
    )
    axis.set_ylabel("Positive records")
    axis.set_xlabel("Diagnostic superclass")
    axis.set_title("PTB-XL diagnostic-label prevalence", loc="left", weight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    for bar, value, rate in zip(
        bars,
        summary["positive_records"],
        summary["positive_rate"],
        strict=True,
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            f"{int(value):,}\n({rate:.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    axis.set_ylim(0, summary["positive_records"].max() * 1.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_cooccurrence(matrix: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(6.5, 5.3))
    image = axis.imshow(matrix.to_numpy(), cmap="Blues")
    axis.set_xticks(range(len(LABEL_NAMES)), LABEL_NAMES)
    axis.set_yticks(range(len(LABEL_NAMES)), LABEL_NAMES)
    axis.set_xlabel("Co-occurring label")
    axis.set_ylabel("Index label")
    axis.set_title("Label co-occurrence counts", loc="left", weight="bold")
    for row in range(len(LABEL_NAMES)):
        for column in range(len(LABEL_NAMES)):
            value = int(matrix.iat[row, column])
            color = "white" if value > matrix.to_numpy().max() * 0.55 else "#1E2A32"
            axis.text(column, row, f"{value:,}", ha="center", va="center", color=color)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Records")
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_fold_distribution(fold_table: pd.DataFrame, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(9.2, 4.8))
    fold_table.plot(
        kind="bar",
        stacked=True,
        ax=axis,
        color=["#D4E5EF", "#8FB8CF", "#4F8BB0", "#2A6F97", "#164B6B"],
        width=0.76,
    )
    axis.set_xlabel("Official fold")
    axis.set_ylabel("Positive labels")
    axis.set_title("Diagnostic-label counts by fold", loc="left", weight="bold")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)
    axis.legend(title="Label", ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def run_eda(
    dataset_dir: str | Path,
    output_dir: str | Path,
    scp_path: str | Path | None = None,
) -> dict[str, object]:
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    index = build_metadata_index(dataset_dir, scp_path)

    record_count = int(len(index))
    patient_count = int(index["patient_id"].nunique())
    label_rows = []
    for label in LABEL_NAMES:
        positives = int(index[label].sum())
        label_rows.append(
            {
                "label": label,
                "meaning_zh": LABEL_MEANINGS_ZH[label],
                "positive_records": positives,
                "positive_rate": positives / record_count,
                "negative_records": record_count - positives,
            }
        )
    label_summary = pd.DataFrame(label_rows)
    label_summary.to_csv(
        output_dir / "label_distribution.csv", index=False, encoding="utf-8-sig"
    )

    label_matrix = index[list(LABEL_NAMES)].to_numpy(dtype=np.int64)
    cooccurrence = pd.DataFrame(
        label_matrix.T @ label_matrix,
        index=list(LABEL_NAMES),
        columns=list(LABEL_NAMES),
    )
    cooccurrence.to_csv(output_dir / "label_cooccurrence.csv", encoding="utf-8-sig")

    exact_combinations = {}
    for row in label_matrix:
        names = [LABEL_NAMES[i] for i, value in enumerate(row) if value]
        key = "+".join(names) if names else "(none)"
        exact_combinations[key] = exact_combinations.get(key, 0) + 1
    combination_table = pd.DataFrame(
        sorted(exact_combinations.items(), key=lambda item: item[1], reverse=True),
        columns=["label_combination", "records"],
    )
    combination_table.to_csv(
        output_dir / "label_combinations.csv", index=False, encoding="utf-8-sig"
    )

    fold_rows = []
    for fold, group in index.groupby("strat_fold", sort=True):
        row = {
            "fold": int(fold),
            "records": int(len(group)),
            "patients": int(group["patient_id"].nunique()),
        }
        row.update({label: int(group[label].sum()) for label in LABEL_NAMES})
        fold_rows.append(row)
    fold_summary = pd.DataFrame(fold_rows)
    fold_summary.to_csv(output_dir / "fold_summary.csv", index=False, encoding="utf-8-sig")

    split_rows = []
    for split in SPLIT_TO_FOLDS:
        group = index[index["split"] == split]
        row = {
            "split": split,
            "folds": ",".join(map(str, SPLIT_TO_FOLDS[split])),
            "records": int(len(group)),
            "patients": int(group["patient_id"].nunique()),
            "multi_label_records": int((group["n_labels"] > 1).sum()),
        }
        row.update({label: int(group[label].sum()) for label in LABEL_NAMES})
        split_rows.append(row)
    split_summary = pd.DataFrame(split_rows)
    split_summary.to_csv(
        output_dir / "split_summary.csv", index=False, encoding="utf-8-sig"
    )

    _plot_label_distribution(label_summary, output_dir / "label_distribution.png")
    _plot_cooccurrence(cooccurrence, output_dir / "label_cooccurrence.png")
    _plot_fold_distribution(
        fold_summary.set_index("fold")[list(LABEL_NAMES)],
        output_dir / "fold_label_distribution.png",
    )

    summary = {
        "records": record_count,
        "patients": patient_count,
        "label_order": list(LABEL_NAMES),
        "label_counts": dict(
            zip(
                label_summary["label"],
                label_summary["positive_records"],
                strict=True,
            )
        ),
        "label_rates": dict(
            zip(
                label_summary["label"],
                label_summary["positive_rate"],
                strict=True,
            )
        ),
        "no_diagnostic_superclass_records": int((index["n_labels"] == 0).sum()),
        "single_label_records": int((index["n_labels"] == 1).sum()),
        "multi_label_records": int((index["n_labels"] > 1).sum()),
        "multi_label_rate": float((index["n_labels"] > 1).mean()),
        "max_labels_per_record": int(index["n_labels"].max()),
        "top_label_combinations": combination_table.head(10).to_dict("records"),
        "split_summary": split_summary.to_dict("records"),
        "patient_split_check": patient_leakage_report(index),
        "fold_counts": {
            str(int(row.fold)): int(row.records) for row in fold_summary.itertuples()
        },
    }
    write_json(output_dir / "eda_summary.json", summary)

    with (output_dir / "eda_summary.txt").open("w", encoding="utf-8") as handle:
        handle.write(f"Records: {record_count}\n")
        handle.write(f"Patients: {patient_count}\n")
        handle.write(f"Multi-label records: {summary['multi_label_records']}\n")
        handle.write(f"No-target records: {summary['no_diagnostic_superclass_records']}\n")
        for row in label_rows:
            handle.write(
                f"{row['label']}: {row['positive_records']} "
                f"({row['positive_rate']:.2%})\n"
            )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/ptbxl"),
        help="Directory containing ptbxl_database.csv and scp_statements.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/eda"),
        help="Directory for CSV, JSON, and PNG results.",
    )
    parser.add_argument("--scp-statements", type=Path, default=None)
    args = parser.parse_args()
    summary = run_eda(args.data_dir, args.output_dir, args.scp_statements)
    print(
        f"EDA complete: {summary['records']:,} records, "
        f"{summary['patients']:,} patients, "
        f"{summary['multi_label_records']:,} multi-label records."
    )


if __name__ == "__main__":
    main()

