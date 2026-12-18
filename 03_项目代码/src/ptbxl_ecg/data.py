"""PTB-XL metadata, label construction, preprocessing, and datasets."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .constants import (
    DEFAULT_SEQUENCE_LENGTH,
    LABEL_NAMES,
    LEAD_NAMES,
    SPLIT_TO_FOLDS,
)
from .utils import write_json


def parse_scp_codes(value: object) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(key): float(score) for key, score in value.items()}
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, str):
        parsed = ast.literal_eval(value)
        if not isinstance(parsed, dict):
            raise ValueError(f"scp_codes is not a dictionary: {value!r}")
        return {str(key): float(score) for key, score in parsed.items()}
    raise TypeError(f"Unsupported scp_codes value: {type(value)!r}")


def load_diagnostic_map(scp_path: str | Path) -> dict[str, str]:
    scp = pd.read_csv(scp_path, index_col=0)
    required = {"diagnostic", "diagnostic_class"}
    missing = required.difference(scp.columns)
    if missing:
        raise ValueError(f"scp_statements.csv is missing columns: {sorted(missing)}")

    diagnostic = scp[
        (pd.to_numeric(scp["diagnostic"], errors="coerce") == 1)
        & scp["diagnostic_class"].notna()
    ]
    mapping = {}
    for code, diagnostic_class in diagnostic["diagnostic_class"].items():
        diagnostic_class = str(diagnostic_class).strip()
        if diagnostic_class in LABEL_NAMES:
            mapping[str(code)] = diagnostic_class
    if not mapping:
        raise ValueError("No diagnostic SCP codes map to the five target labels.")
    return mapping


def scp_codes_to_labels(
    codes: object, diagnostic_map: dict[str, str]
) -> tuple[list[str], list[str]]:
    parsed = parse_scp_codes(codes)
    labels = sorted({diagnostic_map[code] for code in parsed if code in diagnostic_map})
    unmatched = sorted(code for code in parsed if code not in diagnostic_map)
    return labels, unmatched


def build_metadata_index(
    dataset_dir: str | Path, scp_path: str | Path | None = None
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    database_path = dataset_dir / "ptbxl_database.csv"
    scp_path = Path(scp_path) if scp_path else dataset_dir / "scp_statements.csv"
    for required_path in (database_path, scp_path):
        if not required_path.exists():
            raise FileNotFoundError(
                f"Required metadata file not found: {required_path}. "
                "See README.md for the official PTB-XL layout."
            )

    database = pd.read_csv(database_path)
    required = {"ecg_id", "patient_id", "scp_codes", "strat_fold", "filename_lr"}
    missing = required.difference(database.columns)
    if missing:
        raise ValueError(f"ptbxl_database.csv is missing columns: {sorted(missing)}")

    diagnostic_map = load_diagnostic_map(scp_path)
    labels_column: list[list[int]] = []
    names_column: list[list[str]] = []
    unmatched_column: list[list[str]] = []
    for raw_codes in database["scp_codes"]:
        names, unmatched = scp_codes_to_labels(raw_codes, diagnostic_map)
        names_column.append(names)
        labels_column.append([int(name in names) for name in LABEL_NAMES])
        unmatched_column.append(unmatched)

    database = database.copy()
    database["label_names"] = names_column
    for index, label_name in enumerate(LABEL_NAMES):
        database[label_name] = [labels[index] for labels in labels_column]
    database["n_labels"] = np.asarray(labels_column, dtype=np.int8).sum(axis=1)
    database["unmatched_scp_codes"] = unmatched_column
    database["record_path"] = database["filename_lr"].astype(str)
    database["split"] = database["strat_fold"].map(
        {fold: split for split, folds in SPLIT_TO_FOLDS.items() for fold in folds}
    )
    if database["split"].isna().any():
        bad_folds = sorted(database.loc[database["split"].isna(), "strat_fold"].unique())
        raise ValueError(f"Unexpected strat_fold values: {bad_folds}")
    return database


def patient_leakage_report(index: pd.DataFrame) -> dict[str, object]:
    split_patients = {
        split: set(group["patient_id"].astype(int))
        for split, group in index.groupby("split")
    }
    overlaps = {}
    splits = ("train", "validation", "test")
    for first_index, first in enumerate(splits):
        for second in splits[first_index + 1 :]:
            overlaps[f"{first}__{second}"] = len(
                split_patients[first].intersection(split_patients[second])
            )
    return {
        "patient_counts": {
            split: len(patients) for split, patients in split_patients.items()
        },
        "overlaps": overlaps,
        "has_leakage": any(value > 0 for value in overlaps.values()),
    }


def save_metadata_index(
    dataset_dir: str | Path,
    cache_dir: str | Path,
    scp_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    index = build_metadata_index(dataset_dir, scp_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(cache_dir / "metadata_index.csv", index=False, encoding="utf-8-sig")
    leakage = patient_leakage_report(index)
    if leakage["has_leakage"]:
        raise RuntimeError(
            "Patient IDs occur in more than one split. Refusing to create a "
            f"leaky experiment: {leakage['overlaps']}"
        )
    write_json(cache_dir / "patient_split_check.json", leakage)
    return index, leakage


def _fix_length(signal: np.ndarray, length: int = DEFAULT_SEQUENCE_LENGTH) -> np.ndarray:
    if signal.shape[0] != length:
        if signal.shape[0] > length:
            start = max(0, (signal.shape[0] - length) // 2)
            signal = signal[start : start + length]
        else:
            padding = length - signal.shape[0]
            signal = np.pad(signal, ((0, padding), (0, 0)), mode="constant")
    return signal


def read_ecg_record(record_path: str | Path, expected_leads: int = 12) -> np.ndarray:
    import wfdb

    record_path = Path(record_path)
    record = wfdb.rdrecord(str(record_path))
    if record.p_signal is None:
        raise ValueError(f"Record has no physical signal: {record_path}")
    signal = np.asarray(record.p_signal, dtype=np.float32)
    if signal.shape[1] != expected_leads:
        raise ValueError(
            f"Expected {expected_leads} leads, found {signal.shape[1]} in {record_path}"
        )
    signal = _fix_length(np.nan_to_num(signal))
    return signal.T


def fit_lead_normalizer(
    dataset_dir: str | Path,
    index: pd.DataFrame,
    output_path: str | Path,
) -> dict[str, list[float]]:
    dataset_dir = Path(dataset_dir)
    rows = index[index["split"] == "train"]
    if rows.empty:
        raise ValueError("Training split is empty; cannot fit normalization statistics.")

    count = 0
    total = np.zeros(12, dtype=np.float64)
    total_square = np.zeros(12, dtype=np.float64)
    for record_path in rows["record_path"]:
        signal = read_ecg_record(dataset_dir / record_path)
        total += signal.sum(axis=1, dtype=np.float64)
        total_square += np.square(signal, dtype=np.float64).sum(axis=1)
        count += signal.shape[1]

    mean = total / count
    variance = np.maximum(total_square / count - np.square(mean), 1e-8)
    std = np.sqrt(variance)
    payload = {
        "lead_names": list(LEAD_NAMES),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "fit_split": "train",
        "train_records_fitted": int(len(rows)),
        "train_samples_fitted": int(count),
    }
    write_json(output_path, payload)
    return {"mean": payload["mean"], "std": payload["std"]}


def normalize_signal(
    signal: np.ndarray, mean: Sequence[float], std: Sequence[float]
) -> np.ndarray:
    mean_array = np.asarray(mean, dtype=np.float32)[:, None]
    std_array = np.asarray(std, dtype=np.float32)[:, None]
    normalized = (signal - mean_array) / np.maximum(std_array, 1e-8)
    return np.clip(normalized, -10.0, 10.0)


def prepare_cache(
    dataset_dir: str | Path,
    cache_dir: str | Path,
    scp_path: str | Path | None = None,
    overwrite: bool = False,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    cache_dir = Path(cache_dir)
    if (cache_dir / "READY").exists() and not overwrite:
        return pd.read_csv(cache_dir / "metadata_index.csv")

    index, _ = save_metadata_index(dataset_dir, cache_dir, scp_path)
    normalizer_path = cache_dir / "normalizer.json"
    normalizer = fit_lead_normalizer(dataset_dir, index, normalizer_path)

    for split in SPLIT_TO_FOLDS:
        split_rows = index[index["split"] == split].reset_index(drop=True)
        if split_rows.empty:
            raise ValueError(f"Split {split!r} contains no records.")
        signals_path = cache_dir / f"{split}_signals.npy"
        signals = np.lib.format.open_memmap(
            signals_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(split_rows), 12, DEFAULT_SEQUENCE_LENGTH),
        )
        labels = np.zeros((len(split_rows), len(LABEL_NAMES)), dtype=np.float32)
        for row_number, row in split_rows.iterrows():
            raw_signal = read_ecg_record(dataset_dir / row["record_path"])
            signals[row_number] = normalize_signal(
                raw_signal, normalizer["mean"], normalizer["std"]
            )
            labels[row_number] = row[list(LABEL_NAMES)].to_numpy(dtype=np.float32)
        signals.flush()
        del signals
        np.save(cache_dir / f"{split}_labels.npy", labels)
        split_rows.to_csv(
            cache_dir / f"{split}_index.csv", index=False, encoding="utf-8-sig"
        )

    (cache_dir / "READY").write_text("PTB-XL cache complete\n", encoding="utf-8")
    return index


class CachedECGDataset(Dataset):
    """Memory-mapped ECG dataset with training-only augmentations."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        augment: bool = False,
        noise_std: float = 0.01,
    ) -> None:
        cache_dir = Path(cache_dir)
        self.signals = np.load(cache_dir / f"{split}_signals.npy", mmap_mode="r")
        self.labels = np.load(cache_dir / f"{split}_labels.npy")
        self.augment = augment
        self.noise_std = noise_std
        if len(self.signals) != len(self.labels):
            raise ValueError("Signal and label arrays have different lengths.")

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = np.array(self.signals[item], dtype=np.float32, copy=True)
        if self.augment:
            signal = signal + np.random.normal(
                0.0, self.noise_std, size=signal.shape
            ).astype(np.float32)
            signal = signal * np.random.uniform(
                0.95, 1.05, size=(signal.shape[0], 1)
            ).astype(np.float32)
            signal = np.clip(signal, -10.0, 10.0)
        return torch.from_numpy(signal), torch.from_numpy(self.labels[item].copy())


def label_distribution(index: pd.DataFrame) -> dict[str, int]:
    return {
        label: int(pd.to_numeric(index[label], errors="coerce").fillna(0).sum())
        for label in LABEL_NAMES
    }

