"""Split all 900 public DIV2K HR originals before generating damage."""

from __future__ import annotations

import argparse
from pathlib import Path
import random

from common import ROOT, config, write_rows


def source_rows(data: Path) -> list[dict[str, str]]:
    rows = []
    for folder, release in (("DIV2K_train_HR", "train"), ("DIV2K_valid_HR", "validation")):
        paths = sorted((data / folder).glob("*.png"))
        expected = 800 if release == "train" else 100
        if len(paths) != expected:
            raise ValueError(f"Expected {expected} {release} HR PNGs in {data / folder}, found {len(paths)}")
        for path in paths:
            rows.append({"original_id": path.stem, "path": path.relative_to(data).as_posix(),
                         "release_partition": release})
    ids = [row["original_id"] for row in rows]
    if set(ids) != {f"{number:04d}" for number in range(1, 901)} or len(ids) != 900:
        raise ValueError("DIV2K public HR originals must contain unique IDs 0001 through 0900")
    return rows


def assign_splits(rows: list[dict[str, str]], seed: int, targets: dict[str, int]) -> list[dict[str, str]]:
    if len(rows) != 900 or sum(targets.values()) != 900:
        raise ValueError("Expected 900 originals and split targets totaling 900")
    ordered = [row.copy() for row in rows]
    random.Random(seed).shuffle(ordered)
    for index, row in enumerate(ordered):
        row["split"] = ("train" if index < targets["train"] else
                        "validation" if index < targets["train"] + targets["validation"] else "test")
    return sorted(ordered, key=lambda row: row["original_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    args = parser.parse_args()
    cfg = config()
    rows = assign_splits(source_rows(args.data), cfg["seed"], cfg["target_split_counts"])
    write_rows(args.output, rows, ["original_id", "path", "release_partition", "split"])
    print({split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test")})


if __name__ == "__main__":
    main()
