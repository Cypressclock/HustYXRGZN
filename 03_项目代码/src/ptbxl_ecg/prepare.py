"""Build the label index and normalized, memory-mapped PTB-XL cache."""

from __future__ import annotations

import argparse
from pathlib import Path

from .constants import LABEL_NAMES
from .data import prepare_cache
from .utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/ptbxl"),
        help="Official PTB-XL root containing ptbxl_database.csv and records100/.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/cache"),
        help="Destination for arrays, indices, and the training-only normalizer.",
    )
    parser.add_argument("--scp-statements", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    index = prepare_cache(
        args.data_dir,
        args.cache_dir,
        args.scp_statements,
        args.overwrite,
    )
    summary = {
        "records": int(len(index)),
        "patients": int(index["patient_id"].nunique()),
        "splits": {
            split: int((index["split"] == split).sum())
            for split in ("train", "validation", "test")
        },
        "label_order": list(LABEL_NAMES),
        "normalizer": "Fitted from training fold records only",
        "cache_dir": str(args.cache_dir.resolve()),
    }
    write_json(args.cache_dir / "prepare_summary.json", summary)
    print(
        f"Cache ready: {summary['records']:,} records "
        f"({summary['splits']['train']:,}/{summary['splits']['validation']:,}/"
        f"{summary['splits']['test']:,})."
    )


if __name__ == "__main__":
    main()

