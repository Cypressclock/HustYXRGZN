"""Multi-label metrics and validation-only threshold selection."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .constants import LABEL_NAMES


SAFE_NAN = float("nan")


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return SAFE_NAN
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0:
        return SAFE_NAN
    return float(average_precision_score(y_true, y_score))


def select_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    labels: tuple[str, ...] = LABEL_NAMES,
    grid: Iterable[float] = np.linspace(0.05, 0.95, 91),
) -> dict[str, float]:
    thresholds = {}
    for index, label in enumerate(labels):
        best_threshold = 0.5
        best_f1 = -1.0
        for threshold in grid:
            score = f1_score(
                y_true[:, index],
                (y_prob[:, index] >= threshold).astype(int),
                zero_division=0,
            )
            if score > best_f1:
                best_f1 = float(score)
                best_threshold = float(threshold)
        thresholds[label] = best_threshold
    return thresholds


def thresholds_to_array(
    threshold_map: dict[str, float], labels: tuple[str, ...] = LABEL_NAMES
) -> np.ndarray:
    return np.asarray([threshold_map[label] for label in labels], dtype=np.float32)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold_map: dict[str, float],
    labels: tuple[str, ...] = LABEL_NAMES,
) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    thresholds = thresholds_to_array(threshold_map, labels)
    y_pred = (y_prob >= thresholds[None, :]).astype(int)

    per_class = {}
    for index, label in enumerate(labels):
        matrix = confusion_matrix(y_true[:, index], y_pred[:, index], labels=[0, 1])
        per_class[label] = {
            "threshold": float(thresholds[index]),
            "support": int(y_true[:, index].sum()),
            "auroc": _safe_auc(y_true[:, index], y_prob[:, index]),
            "auprc": _safe_ap(y_true[:, index], y_prob[:, index]),
            "precision": float(
                precision_score(y_true[:, index], y_pred[:, index], zero_division=0)
            ),
            "recall": float(
                recall_score(y_true[:, index], y_pred[:, index], zero_division=0)
            ),
            "f1": float(f1_score(y_true[:, index], y_pred[:, index], zero_division=0)),
            "confusion_matrix": matrix.tolist(),
        }

    def mean_metric(name: str) -> float:
        values = [per_class[label][name] for label in labels]
        return float(np.nanmean(values)) if not all(np.isnan(values)) else SAFE_NAN

    return {
        "labels": list(labels),
        "per_class": per_class,
        "macro": {
            "auroc": mean_metric("auroc"),
            "auprc": mean_metric("auprc"),
            "precision": mean_metric("precision"),
            "recall": mean_metric("recall"),
            "f1": mean_metric("f1"),
        },
        "micro": {
            "auroc": _safe_auc(y_true.ravel(), y_prob.ravel()),
            "auprc": _safe_ap(y_true.ravel(), y_prob.ravel()),
            "precision": float(
                precision_score(y_true, y_pred, average="micro", zero_division=0)
            ),
            "recall": float(
                recall_score(y_true, y_pred, average="micro", zero_division=0)
            ),
            "f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        },
        "overall": {
            "hamming_loss": float(hamming_loss(y_true, y_pred)),
            "subset_accuracy": float(accuracy_score(y_true, y_pred)),
            "mean_labels_true": float(y_true.sum(axis=1).mean()),
            "mean_labels_predicted": float(y_pred.sum(axis=1).mean()),
        },
    }

