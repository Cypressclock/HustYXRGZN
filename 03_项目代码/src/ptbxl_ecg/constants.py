"""Shared constants. Keep this order synchronized across all deliverables."""

from __future__ import annotations

LABEL_NAMES = ("NORM", "MI", "STTC", "CD", "HYP")

LABEL_MEANINGS_ZH = {
    "NORM": "正常心电图",
    "MI": "心肌梗死",
    "STTC": "ST-T 改变",
    "CD": "传导异常",
    "HYP": "肥厚相关异常",
}

LEAD_NAMES = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

SPLIT_TO_FOLDS = {
    "train": tuple(range(1, 9)),
    "validation": (9,),
    "test": (10,),
}

DEFAULT_SAMPLE_RATE = 100
DEFAULT_SEQUENCE_LENGTH = 1000

