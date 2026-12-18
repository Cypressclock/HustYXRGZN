"""Build a self-contained offline HTML showcase from real test-set outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ptbxl_ecg.constants import LABEL_MEANINGS_ZH, LABEL_NAMES
from ptbxl_ecg.data import build_metadata_index, read_ecg_record


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_paths(root: Path) -> dict[str, Path]:
    if (root / "outputs").is_dir():
        return {
            "data": root / "data" / "ptbxl",
            "weighted": root / "outputs" / "runs" / "resnet1d_weighted",
            "baseline": root / "outputs" / "runs" / "resnet1d_unweighted",
            "comparison": root / "outputs" / "comparison",
            "eda": root / "outputs" / "eda",
        }
    artifacts = root / "artifacts"
    return {
        "data": root / "data" / "ptbxl",
        "weighted": artifacts / "resnet1d_weighted",
        "baseline": artifacts / "resnet1d_unweighted",
        "comparison": artifacts / "comparison",
        "eda": artifacts / "eda",
    }


def parse_labels(value: str) -> list[str]:
    if value in {"", "(none)", None} or pd.isna(value):
        return []
    return str(value).split("+")


def exact_combo(value: str, labels: set[str]) -> bool:
    return set(parse_labels(value)) == labels


def pick_cases(predictions: pd.DataFrame, error_cases: pd.DataFrame) -> pd.DataFrame:
    predictions = predictions.copy()
    predictions["confidence_gap"] = 0.0
    selected_ids: list[int] = []
    chosen: list[tuple[int, str, str]] = []

    def add_case(ecg_id: int, title: str, group: str) -> None:
        ecg_id = int(ecg_id)
        if ecg_id not in selected_ids:
            selected_ids.append(ecg_id)
            chosen.append((ecg_id, title, group))

    correct = predictions[
        predictions["true_labels"] == predictions["predicted_labels"]
    ].copy()
    for label in ("NORM", "MI", "STTC", "CD", "HYP"):
        candidates = correct[correct["true_labels"] == label].copy()
        if candidates.empty:
            continue
        others = [name for name in LABEL_NAMES if name != label]
        candidates["confidence_gap"] = candidates[f"prob_{label}"] - candidates[
            [f"prob_{name}" for name in others]
        ].max(axis=1)
        row = candidates.sort_values("confidence_gap", ascending=False).iloc[0]
        add_case(row["ecg_id"], f"单标签示例：{label}", "correct")

    for combo in (("MI", "CD"), ("MI", "STTC"), ("STTC", "HYP")):
        label_set = set(combo)
        candidates = correct[
            correct["true_labels"].map(lambda value: exact_combo(value, label_set))
        ].copy()
        if candidates.empty:
            continue
        candidates["confidence_gap"] = candidates[
            [f"prob_{label}" for label in combo]
        ].min(axis=1)
        row = candidates.sort_values("confidence_gap", ascending=False).iloc[0]
        add_case(row["ecg_id"], f"共现示例：{'+'.join(combo)}", "correct")

    for index, row in error_cases.head(5).iterrows():
        add_case(
            row["ecg_id"],
            f"错误案例 {index + 1}：真实 {row['true_labels']}，预测 {row['predicted_labels']}",
            "error",
        )

    order = {ecg_id: index for index, ecg_id in enumerate(selected_ids)}
    selected = predictions[predictions["ecg_id"].isin(selected_ids)].copy()
    selected["demo_order"] = selected["ecg_id"].map(order)
    selected = selected.sort_values("demo_order")
    title_lookup = {ecg_id: (title, group) for ecg_id, title, group in chosen}
    selected["demo_title"] = selected["ecg_id"].map(
        lambda value: title_lookup[int(value)][0]
    )
    selected["demo_group"] = selected["ecg_id"].map(
        lambda value: title_lookup[int(value)][1]
    )
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    paths = resolve_paths(root)
    output = args.output or (root / "demo_web" / "index.html")
    template_path = root / "demo_web" / "template.html"

    predictions = pd.read_csv(paths["weighted"] / "test_predictions.csv")
    errors = pd.read_csv(paths["weighted"] / "misclassified_cases.csv")
    thresholds = read_json(paths["weighted"] / "thresholds.json")
    weighted = read_json(paths["weighted"] / "run_summary.json")
    baseline = read_json(paths["baseline"] / "run_summary.json")
    eda = read_json(paths["eda"] / "eda_summary.json")
    comparison = pd.read_csv(paths["comparison"] / "run_comparison.csv")

    selected = pick_cases(predictions, errors)
    metadata = build_metadata_index(paths["data"])
    metadata_lookup = metadata.set_index("ecg_id")

    cases = []
    for _, row in selected.iterrows():
        ecg_id = int(row["ecg_id"])
        meta = metadata_lookup.loc[ecg_id]
        signal = read_ecg_record(paths["data"] / meta["record_path"])
        downsampled = signal[:, ::4]  # 250 points, 25 Hz for a compact display
        cases.append(
            {
                "ecg_id": ecg_id,
                "patient_id": int(row["patient_id"]),
                "fold": int(row["strat_fold"]),
                "title": str(row["demo_title"]),
                "group": str(row["demo_group"]),
                "true_labels": parse_labels(row["true_labels"]),
                "predicted_labels": parse_labels(row["predicted_labels"]),
                "probabilities": {
                    label: round(float(row[f"prob_{label}"]), 4)
                    for label in LABEL_NAMES
                },
                "predicted": {
                    label: int(row[f"pred_{label}"]) for label in LABEL_NAMES
                },
                "waveform": np.round(downsampled, 3).tolist(),
            }
        )

    comparison_rows = []
    for _, row in comparison.iterrows():
        comparison_rows.append(
            {
                "name": "加权 + 增强（主方案）" if "weighted" in row["run"] else "不加权、无增强（对照）",
                "macro_auroc": round(float(row["macro_auroc"]), 3),
                "macro_auprc": round(float(row["macro_auprc"]), 3),
                "macro_f1": round(float(row["macro_f1"]), 3),
                "micro_f1": round(float(row["micro_f1"]), 3),
            }
        )

    payload = {
        "labels": list(LABEL_NAMES),
        "labelNamesZh": LABEL_MEANINGS_ZH,
        "dataset": {
            "records": int(eda["records"]),
            "patients": int(eda["patients"]),
            "multiLabelRecords": int(eda["multi_label_records"]),
            "testRecords": int(len(predictions)),
            "testFold": 10,
            "samplingRate": 100,
            "seconds": 10,
            "leads": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
            "source": "PTB-XL v1.0.3",
        },
        "thresholds": {label: round(float(thresholds[label]), 4) for label in LABEL_NAMES},
        "weighted": {
            "macro": {key: round(float(weighted["test_metrics"]["macro"][key]), 3) for key in ("auroc", "auprc", "f1")},
            "micro": {key: round(float(weighted["test_metrics"]["micro"][key]), 3) for key in ("auroc", "auprc", "f1")},
            "bestEpoch": int(weighted["best_epoch"]),
            "device": weighted["runtime"].get("device_name") or "CPU",
            "perClass": {
                label: {
                    key: round(float(weighted["test_metrics"]["per_class"][label][key]), 3)
                    for key in ("auroc", "auprc", "precision", "recall", "f1", "support", "threshold")
                }
                for label in LABEL_NAMES
            },
        },
        "comparison": comparison_rows,
        "prevalence": {
            label: {
                "count": int(eda["label_counts"][label]),
                "rate": round(float(eda["label_rates"][label]), 4),
            }
            for label in LABEL_NAMES
        },
        "cases": cases,
    }

    template = template_path.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("</", "<\\/")
    html = template.replace("/*__DEMO_DATA__*/null", encoded)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(
        f"Web demo written to {output.resolve()} "
        f"({len(cases)} real cases, {output.stat().st_size / 1024:.1f} KiB)"
    )


if __name__ == "__main__":
    main()

