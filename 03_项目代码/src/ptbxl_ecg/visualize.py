"""Create report-ready ECG examples from the official dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import LABEL_NAMES, LEAD_NAMES
from .data import build_metadata_index, read_ecg_record


def plot_multilabel_example(
    dataset_dir: Path,
    output_path: Path,
    scp_path: Path | None = None,
    required_labels: tuple[str, str] = ("MI", "STTC"),
) -> pd.DataFrame:
    index = build_metadata_index(dataset_dir, scp_path)
    first, second = required_labels
    candidates = index[
        (index[first] == 1)
        & (index[second] == 1)
        & (index["n_labels"] == 2)
        & (index["split"] == "test")
    ]
    if candidates.empty:
        candidates = index[
            (index[first] == 1) & (index[second] == 1) & (index["n_labels"] == 2)
        ]
    if candidates.empty:
        raise ValueError(f"No two-label {first}+{second} example is available.")
    row = candidates.sort_values("ecg_id").iloc[[0]].copy()
    signal = read_ecg_record(dataset_dir / row.iloc[0]["record_path"])
    time = np.arange(signal.shape[1]) / 100.0

    figure, axes = plt.subplots(6, 2, figsize=(13.6, 10.5), sharex=True)
    for lead_index, lead_name in enumerate(LEAD_NAMES):
        axis = axes[lead_index % 6, lead_index // 6]
        axis.plot(time, signal[lead_index], color="#173F5F", linewidth=0.9)
        axis.set_ylabel(lead_name, rotation=0, ha="right", va="center", labelpad=10)
        axis.grid(alpha=0.15, linewidth=0.6)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
        if lead_index >= 6:
            axis.set_xlabel("Time (s)", fontsize=9)
    figure.suptitle(
        f"PTB-XL ECG {int(row.iloc[0]['ecg_id'])}: {first} + {second}",
        x=0.07,
        ha="left",
        fontsize=15,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0.02, 0.02, 0.99, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)
    row[["ecg_id", "patient_id", "label_names", *LABEL_NAMES]].to_csv(
        output_path.with_suffix(".csv"), index=False, encoding="utf-8-sig"
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/eda/example_mi_sttc.png"))
    parser.add_argument("--scp-statements", type=Path, default=None)
    args = parser.parse_args()
    row = plot_multilabel_example(args.data_dir, args.output, args.scp_statements)
    print(f"Example ECG: {int(row.iloc[0]['ecg_id'])} -> {args.output.resolve()}")


if __name__ == "__main__":
    main()

