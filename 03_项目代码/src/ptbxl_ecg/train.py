"""Train, select validation thresholds, and evaluate a PTB-XL model."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve, roc_curve
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .constants import LABEL_NAMES
from .data import CachedECGDataset
from .metrics import compute_metrics, select_thresholds
from .models import build_model
from .utils import runtime_metadata, set_seed, write_json


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _loader(
    dataset: CachedECGDataset,
    batch_size: int,
    shuffle: bool,
    device: torch.device,
    num_workers: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def _positive_weights(train_labels: np.ndarray, strategy: str) -> np.ndarray | None:
    if strategy == "none":
        return None
    positives = train_labels.sum(axis=0)
    negatives = len(train_labels) - positives
    weights = negatives / np.maximum(positives, 1.0)
    if strategy == "sqrt":
        weights = np.sqrt(weights)
    elif strategy != "inverse":
        raise ValueError(f"Unknown class-weighting strategy: {strategy}")
    return weights.astype(np.float32)


def _forward_batches(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    loss_function = nn.BCEWithLogitsLoss()
    probabilities = []
    targets = []
    losses = []
    with torch.inference_mode():
        for batch_index, (signals, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(signals)
            losses.append(float(loss_function(logits, labels).item()))
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
            targets.append(labels.cpu().numpy())
    if not probabilities:
        raise RuntimeError("No batches were evaluated.")
    return (
        np.concatenate(targets, axis=0),
        np.concatenate(probabilities, axis=0),
        float(np.mean(losses)),
    )


def _plot_training_history(history: pd.DataFrame, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train", linewidth=2)
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].set_title("Optimization", loc="left", weight="bold")
    axes[1].plot(
        history["epoch"],
        history["val_macro_auroc"],
        label="Validation macro AUROC",
        linewidth=2,
        color="#2A6F97",
    )
    axes[1].plot(
        history["epoch"],
        history["val_macro_auprc"],
        label="Validation macro AUPRC",
        linewidth=2,
        color="#D95F59",
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Validation ranking performance", loc="left", weight="bold")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _plot_results(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metrics: dict[str, object],
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(2, 5, figsize=(15.5, 6.2))
    colors = ["#2A6F97", "#D95F59", "#E9A23B", "#4C956C", "#7B61A8"]
    for index, label in enumerate(LABEL_NAMES):
        fpr, tpr, _ = roc_curve(y_true[:, index], y_prob[:, index])
        precision, recall, _ = precision_recall_curve(y_true[:, index], y_prob[:, index])
        axes[0, index].plot(fpr, tpr, color=colors[index], linewidth=2)
        axes[0, index].plot([0, 1], [0, 1], "--", color="#98A2A8", linewidth=1)
        axes[0, index].set_title(
            f"{label}  AUROC={metrics['per_class'][label]['auroc']:.3f}",
            fontsize=10,
        )
        axes[1, index].plot(recall, precision, color=colors[index], linewidth=2)
        axes[1, index].set_title(
            f"{label}  AUPRC={metrics['per_class'][label]['auprc']:.3f}",
            fontsize=10,
        )
        axes[0, index].set_xlabel("False positive rate")
        axes[0, index].set_ylabel("True positive rate")
        axes[1, index].set_xlabel("Recall")
        axes[1, index].set_ylabel("Precision")
        axes[0, index].set_xlim(0, 1)
        axes[0, index].set_ylim(0, 1)
        axes[1, index].set_xlim(0, 1)
        axes[1, index].set_ylim(0, 1.02)
        for axis in (axes[0, index], axes[1, index]):
            axis.grid(alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(output_dir / "roc_pr_curves.png", dpi=220, bbox_inches="tight")
    plt.close(figure)

    per_class = pd.DataFrame(metrics["per_class"]).T
    numeric = per_class[["auroc", "auprc", "precision", "recall", "f1"]]
    figure, axis = plt.subplots(figsize=(10.5, 4.5))
    numeric.plot(kind="bar", ax=axis, width=0.78)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Test metrics by diagnostic label", loc="left", weight="bold")
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    figure.tight_layout()
    figure.savefig(output_dir / "test_metric_bars.png", dpi=220, bbox_inches="tight")
    plt.close(figure)


def _save_misclassified_cases(
    index: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_map: dict[str, float],
    output_path: Path,
) -> None:
    threshold_array = np.asarray([threshold_map[label] for label in LABEL_NAMES])
    y_pred = (y_prob >= threshold_array).astype(int)
    records = []
    for row_index, row in index.reset_index(drop=True).iterrows():
        false_positive = [
            LABEL_NAMES[i]
            for i in range(len(LABEL_NAMES))
            if y_pred[row_index, i] == 1 and y_true[row_index, i] == 0
        ]
        false_negative = [
            LABEL_NAMES[i]
            for i in range(len(LABEL_NAMES))
            if y_pred[row_index, i] == 0 and y_true[row_index, i] == 1
        ]
        mismatch = len(false_positive) + len(false_negative)
        if mismatch == 0:
            continue
        confidence_error = float(
            np.abs(y_prob[row_index] - threshold_array).sum()
        )
        record = {
            "ecg_id": int(row["ecg_id"]),
            "patient_id": int(row["patient_id"]),
            "true_labels": "+".join(
                LABEL_NAMES[i] for i in range(5) if y_true[row_index, i] == 1
            )
            or "(none)",
            "predicted_labels": "+".join(
                LABEL_NAMES[i] for i in range(5) if y_pred[row_index, i] == 1
            )
            or "(none)",
            "false_positive": "+".join(false_positive) or "-",
            "false_negative": "+".join(false_negative) or "-",
            "mismatch_count": mismatch,
            "confidence_error": confidence_error,
        }
        for class_index, label in enumerate(LABEL_NAMES):
            record[f"prob_{label}"] = float(y_prob[row_index, class_index])
        records.append(record)
    table = pd.DataFrame(records).sort_values(
        ["mismatch_count", "confidence_error"], ascending=[False, False]
    )
    table.to_csv(output_path, index=False, encoding="utf-8-sig")


def train(args: argparse.Namespace) -> dict[str, object]:
    started = time.time()
    set_seed(args.seed)
    cache_dir = Path(args.cache_dir)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cache_dir / "normalizer.json", run_dir / "normalizer.json")
    device = _device(args.device)

    train_dataset = CachedECGDataset(
        cache_dir,
        "train",
        augment=not args.no_augment,
        noise_std=args.noise_std,
    )
    validation_dataset = CachedECGDataset(cache_dir, "validation")
    test_dataset = CachedECGDataset(cache_dir, "test")
    train_loader = _loader(
        train_dataset,
        args.batch_size,
        True,
        device,
        args.num_workers,
    )
    validation_loader = _loader(
        validation_dataset,
        args.batch_size,
        False,
        device,
        args.num_workers,
    )
    test_loader = _loader(
        test_dataset,
        args.batch_size,
        False,
        device,
        args.num_workers,
    )

    model = build_model(
        args.model,
        num_classes=len(LABEL_NAMES),
        width=args.width,
        dropout=args.dropout,
    ).to(device)
    positive_weights = _positive_weights(train_dataset.labels, args.class_weighting)
    if positive_weights is not None:
        loss_function = nn.BCEWithLogitsLoss(
            pos_weight=torch.from_numpy(positive_weights).to(device)
        )
    else:
        loss_function = nn.BCEWithLogitsLoss()
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history = []
    best_score = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    checkpoint_path = run_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        examples_seen = 0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch:02d}/{args.epochs:02d}",
            leave=False,
        )
        for batch_index, (signals, labels) in enumerate(progress):
            if args.max_train_batches and batch_index >= args.max_train_batches:
                break
            signals = signals.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(signals)
                loss = loss_function(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(labels)
            examples_seen += len(labels)
            progress.set_postfix(loss=f"{loss.item():.4f}")
        scheduler.step()

        train_loss = running_loss / max(examples_seen, 1)
        val_true, val_prob, val_loss = _forward_batches(
            model,
            validation_loader,
            device,
            args.max_val_batches,
        )
        validation_thresholds = select_thresholds(val_true, val_prob)
        validation_metrics = compute_metrics(
            val_true, val_prob, validation_thresholds
        )
        macro_auroc = float(validation_metrics["macro"]["auroc"])
        macro_auprc = float(validation_metrics["macro"]["auprc"])
        score = macro_auroc if np.isfinite(macro_auroc) else -val_loss
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_macro_auroc": macro_auroc,
                "val_macro_auprc": macro_auprc,
                "val_macro_f1": validation_metrics["macro"]["f1"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        print(
            f"epoch={epoch:02d} train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} val_macro_auroc={macro_auroc:.4f} "
            f"val_macro_auprc={macro_auprc:.4f}"
        )
        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_validation_macro_auroc": macro_auroc,
                    "args": vars(args),
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    history_table = pd.DataFrame(history)
    history_table.to_csv(run_dir / "training_history.csv", index=False)
    _plot_training_history(history_table, run_dir / "training_history.png")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_true, val_prob, _ = _forward_batches(
        model,
        validation_loader,
        device,
        args.max_val_batches,
    )
    thresholds = select_thresholds(val_true, val_prob)
    test_true, test_prob, test_loss = _forward_batches(
        model,
        test_loader,
        device,
        args.max_test_batches,
    )
    test_metrics = compute_metrics(test_true, test_prob, thresholds)

    write_json(run_dir / "thresholds.json", thresholds)
    write_json(run_dir / "test_metrics.json", test_metrics)
    np.savez_compressed(
        run_dir / "test_predictions.npz",
        y_true=test_true,
        y_prob=test_prob,
        thresholds=np.asarray([thresholds[label] for label in LABEL_NAMES]),
    )
    per_class = pd.DataFrame(test_metrics["per_class"]).T.reset_index(
        names="label"
    )
    per_class.to_csv(run_dir / "per_class_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            {"average": "macro", **test_metrics["macro"]},
            {"average": "micro", **test_metrics["micro"]},
        ]
    ).to_csv(run_dir / "average_metrics.csv", index=False, encoding="utf-8-sig")

    test_index = pd.read_csv(cache_dir / "test_index.csv")
    if args.max_test_batches:
        test_index = test_index.iloc[: len(test_true)].copy()
    _save_misclassified_cases(
        test_index,
        test_true,
        test_prob,
        thresholds,
        run_dir / "misclassified_cases.csv",
    )
    _plot_results(test_true, test_prob, test_metrics, run_dir)

    summary = {
        "status": "completed",
        "labels": list(LABEL_NAMES),
        "model": args.model,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "class_weighting": args.class_weighting,
        "positive_weights": (
            None if positive_weights is None else positive_weights.tolist()
        ),
        "augmentation": not args.no_augment,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "threshold_selection": "Per-label F1 maximization on validation fold 9",
        "runtime": runtime_metadata(),
        "elapsed_seconds": time.time() - started,
        "smoke_subset": bool(
            args.max_train_batches or args.max_val_batches or args.max_test_batches
        ),
        "arguments": vars(args),
    }
    write_json(run_dir / "run_summary.json", summary)
    print(json.dumps(test_metrics["macro"], indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/cache"))
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("outputs/runs/resnet1d_weighted"),
    )
    parser.add_argument("--model", default="resnet1d")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--class-weighting",
        choices=("none", "sqrt", "inverse"),
        default="sqrt",
    )
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-train-batches", type=int, default=None)
    parser.add_argument("--max-val-batches", type=int, default=None)
    parser.add_argument("--max-test-batches", type=int, default=None)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

