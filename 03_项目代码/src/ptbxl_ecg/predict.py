"""Run a trained model on an official PTB-XL split and save probabilities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .constants import LABEL_NAMES
from .data import build_metadata_index, normalize_signal, read_ecg_record
from .models import build_model
from .utils import read_json


def run_prediction(
    data_dir: Path,
    split: str,
    checkpoint_path: Path,
    output_path: Path,
    scp_path: Path | None,
    batch_size: int,
    device_name: str,
) -> pd.DataFrame:
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else ("cpu" if device_name == "auto" else device_name)
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    args = checkpoint.get("args", {})
    model = build_model(
        args.get("model", "resnet1d"),
        num_classes=len(LABEL_NAMES),
        width=args.get("width", 32),
        dropout=args.get("dropout", 0.25),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    normalizer = read_json(checkpoint_path.parent / "normalizer.json") if (
        checkpoint_path.parent / "normalizer.json"
    ).exists() else read_json(Path("outputs/cache/normalizer.json"))
    threshold_map = read_json(checkpoint_path.parent / "thresholds.json")
    index = build_metadata_index(data_dir, scp_path)
    index = index[index["split"] == split].reset_index(drop=True)

    rows = []
    with torch.inference_mode():
        for start in range(0, len(index), batch_size):
            batch = index.iloc[start : start + batch_size]
            signals = np.stack(
                [
                    normalize_signal(
                        read_ecg_record(data_dir / record_path),
                        normalizer["mean"],
                        normalizer["std"],
                    )
                    for record_path in batch["record_path"]
                ]
            )
            logits = model(torch.from_numpy(signals).to(device))
            probabilities = torch.sigmoid(logits).cpu().numpy()
            for row_number, (_, row) in enumerate(batch.iterrows()):
                output = {
                    "ecg_id": int(row["ecg_id"]),
                    "patient_id": int(row["patient_id"]),
                    "strat_fold": int(row["strat_fold"]),
                    "true_labels": "+".join(row["label_names"]) or "(none)",
                }
                for class_index, label in enumerate(LABEL_NAMES):
                    probability = float(probabilities[row_number, class_index])
                    output[f"prob_{label}"] = probability
                    output[f"pred_{label}"] = int(
                        probability >= float(threshold_map[label])
                    )
                output["predicted_labels"] = "+".join(
                    label
                    for label in LABEL_NAMES
                    if output[f"pred_{label}"] == 1
                ) or "(none)"
                rows.append(output)
    predictions = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(output_path, index=False, encoding="utf-8-sig")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/ptbxl"))
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions.csv"))
    parser.add_argument("--scp-statements", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    predictions = run_prediction(
        args.data_dir,
        args.split,
        args.checkpoint,
        args.output,
        args.scp_statements,
        args.batch_size,
        args.device,
    )
    print(f"Wrote {len(predictions):,} predictions to {args.output.resolve()}")


if __name__ == "__main__":
    main()

