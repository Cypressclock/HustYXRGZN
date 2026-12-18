from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ptbxl_ecg.constants import LABEL_NAMES
from ptbxl_ecg.data import build_metadata_index
from ptbxl_ecg.metrics import compute_metrics, select_thresholds
from ptbxl_ecg.models import build_model


class LabelMappingTest(unittest.TestCase):
    def test_fixed_label_order_and_multilabel_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            pd.DataFrame(
                {
                    "ecg_id": [1, 2],
                    "patient_id": [10, 11],
                    "scp_codes": [
                        "{'NORM': 100.0, 'SR': 0.0}",
                        "{'IMI': 80.0, 'STTC': 40.0}",
                    ],
                    "strat_fold": [1, 10],
                    "filename_lr": ["records100/00000/00001_lr", "records100/00000/00002_lr"],
                }
            ).to_csv(root / "ptbxl_database.csv", index=False)
            statements = pd.DataFrame(
                {
                    "diagnostic": [1, 1, 1, 0],
                    "diagnostic_class": ["NORM", "MI", "STTC", ""],
                },
                index=["NORM", "IMI", "STTC", "SR"],
            )
            statements.to_csv(root / "scp_statements.csv")
            index = build_metadata_index(root)
            self.assertEqual(tuple(LABEL_NAMES), ("NORM", "MI", "STTC", "CD", "HYP"))
            self.assertEqual(index.loc[1, "label_names"], ["MI", "STTC"])
            self.assertEqual(index.loc[1, "n_labels"], 2)


class ModelAndMetricTest(unittest.TestCase):
    def test_model_forward_backward(self) -> None:
        model = build_model("resnet1d", width=8, dropout=0.1)
        inputs = torch.randn(2, 12, 1000)
        targets = torch.tensor(
            [[1, 0, 0, 0, 0], [0, 1, 1, 0, 0]], dtype=torch.float32
        )
        logits = model(inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        self.assertEqual(tuple(logits.shape), (2, 5))
        self.assertTrue(torch.isfinite(loss))

    def test_thresholds_and_metrics(self) -> None:
        y_true = np.asarray(
            [[1, 0], [1, 0], [0, 1], [0, 1]], dtype=int
        )
        y_prob = np.asarray(
            [[0.9, 0.2], [0.8, 0.1], [0.2, 0.85], [0.1, 0.7]]
        )
        labels = ("A", "B")
        thresholds = select_thresholds(y_true, y_prob, labels=labels)
        metrics = compute_metrics(y_true, y_prob, thresholds, labels=labels)
        self.assertEqual(metrics["per_class"]["A"]["f1"], 1.0)
        self.assertEqual(metrics["per_class"]["B"]["f1"], 1.0)
        self.assertAlmostEqual(metrics["macro"]["auroc"], 1.0)


if __name__ == "__main__":
    unittest.main()

