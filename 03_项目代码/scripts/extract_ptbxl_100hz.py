"""Extract only records100 from a complete or range-materialized PTB-XL ZIP."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as archive:
        root_name = archive.infolist()[0].filename.split("/", 1)[0] + "/"
        members = [
            member
            for member in archive.infolist()
            if member.filename.startswith(root_name + "records100/")
        ]
        if not members:
            raise RuntimeError("No records100 members were found in the ZIP.")
        for index, member in enumerate(members, start=1):
            relative = member.filename[len(root_name) :]
            destination = output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_file() and destination.stat().st_size == member.file_size:
                continue
            try:
                with archive.open(member, "r") as source, destination.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
            except Exception as error:
                raise RuntimeError(
                    f"Failed to extract {member.filename} at index {index:,}: {error}"
                ) from error
            if index % 5000 == 0:
                print(f"extracted {index:,}/{len(members):,}")
    print(f"Extracted {len(members):,} files to {output_dir}")


if __name__ == "__main__":
    main()

