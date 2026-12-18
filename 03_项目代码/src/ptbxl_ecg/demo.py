"""Synthetic end-to-end smoke test; never use its scores as PTB-XL results."""

from __future__ import annotations

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np

from .constants import DEFAULT_SEQUENCE_LENGTH, LABEL_NAMES
from .train import train


def _synthetic_split(
    rows: int,
    seed: int,
    output_dir: Path,
    split: str,
) -> None:
    rng = np.random.default_rng(seed)
    time = np.arange(DEFAULT_SEQUENCE_LENGTH) / 100.0
    signals = rng.normal(0, 0.15, size=(rows, 12, DEFAULT_SEQUENCE_LENGTH)).astype(
        np.float32
    )
    positive_rates = np.asarray([0.44, 0.25, 0.24, 0.22, 0.12])
    labels = (rng.random((rows, len(LABEL_NAMES))) < positive_rates).astype(
        np.float32
    )
    frequencies = (1.3, 2.1, 3.2, 4.4, 5.7)
    for class_index, frequency in enumerate(frequencies):
        class_mask = labels[:, class_index] == 1
        if class_mask.any():
            phase = np.sin(2 * np.pi * frequency * time)
            for lead in (1, 6, 10):
                signals[class_mask, lead, :] += 0.75 * phase
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / f"{split}_signals.npy", signals)
    np.save(output_dir / f"{split}_labels.npy", labels)
    import pandas as pd

    pd.DataFrame(
        {
            "ecg_id": np.arange(rows),
            "patient_id": np.arange(rows) + seed * 1000,
            "label_names": [
                "+".join(LABEL_NAMES[i] for i in range(5) if row[i] == 1)
                for row in labels
            ],
        }
    ).to_csv(output_dir / f"{split}_index.csv", index=False)


def run_demo(output_dir: Path) -> dict[str, object]:
    if output_dir.exists():
        raise FileExistsError(
            f"Demo output already exists: {output_dir}. Choose a new directory."
        )
    cache_dir = output_dir / "cache"
    run_dir = output_dir / "run"
    _synthetic_split(128, 11, cache_dir, "train")
    _synthetic_split(48, 12, cache_dir, "validation")
    _synthetic_split(48, 13, cache_dir, "test")
    normalizer = {
        "lead_names": list(range(12)),
        "mean": [0.0] * 12,
        "std": [1.0] * 12,
        "fit_split": "synthetic_train",
    }
    (cache_dir / "normalizer.json").write_text(
        json.dumps(normalizer), encoding="utf-8"
    )
    (cache_dir / "READY").write_text("synthetic demo\n", encoding="utf-8")
    args = Namespace(
        cache_dir=cache_dir,
        run_dir=run_dir,
        model="resnet1d",
        width=8,
        dropout=0.1,
        epochs=3,
        batch_size=16,
        learning_rate=1e-3,
        weight_decay=1e-4,
        class_weighting="sqrt",
        patience=3,
        noise_std=0.01,
        no_augment=False,
        seed=42,
        num_workers=0,
        device="auto",
        max_train_batches=None,
        max_val_batches=None,
        max_test_batches=None,
    )
    summary = train(args)
    summary["SMOKE_ONLY"] = (
        "Synthetic data. All performance values only verify that the code executes "
        "and must not be reported as PTB-XL evidence."
    )
    (run_dir / "SMOKE_ONLY.txt").write_text(
        summary["SMOKE_ONLY"] + "\n", encoding="utf-8"
    )
    print(summary["SMOKE_ONLY"])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    run_demo(args.output_dir)


if __name__ == "__main__":
    main()

