"""Audit the three required MVTec AD official test categories only."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

from common import ROOT, write_rows
from evaluate_defect_model import CATEGORIES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/mvtec_ad")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/manifests/defect_audit.csv")
    args = parser.parse_args()
    rows = []
    for category in CATEGORIES:
        for path in sorted((args.data / category / "test").glob("*/*.png")):
            with Image.open(path) as image:
                rows.append({"category": category, "partition": "test",
                             "label": path.parent.name, "path": str(path.relative_to(args.data)).replace("\\", "/"),
                             "width": image.width, "height": image.height})
        if not any(row["category"] == category and row["label"] == "good" for row in rows):
            raise SystemExit(f"Missing good test images for {category}")
        if not any(row["category"] == category and row["partition"] == "test" and row["label"] != "good" for row in rows):
            raise SystemExit(f"Missing defective test images for {category}")
    write_rows(args.output, rows, list(rows[0]))
    for category in CATEGORIES:
        print(category, {label: sum(row["category"] == category and row["label"] == label for row in rows)
                         for label in sorted({row["label"] for row in rows if row["category"] == category})})


if __name__ == "__main__":
    main()
