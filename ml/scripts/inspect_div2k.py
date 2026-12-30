"""Produce an original-image review sheet. Fill decision=keep/exclude by visual review."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image

from common import ROOT, write_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/manifests/quality_audit.csv")
    args = parser.parse_args()
    files = sorted(path for path in args.data.rglob("*.png")
                   if path.stem.isdigit() and 1 <= int(path.stem) <= 900
                   and not any("LR" in part.upper() for part in path.parts))
    if len(files) != 900:
        raise SystemExit(f"Expected 900 public DIV2K train/validation HR originals, found {len(files)}. Check extraction paths.")
    rows = []
    for path in files:
        with Image.open(path) as image:
            image.load()
            small = image.convert("L")
            small.thumbnail((512, 512))
            gray = np.asarray(small, dtype=np.float32) / 255
            lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
            rows.append({
                "original_id": path.stem, "path": str(path.relative_to(args.data)).replace("\\", "/"),
                "release_partition": "validation" if "valid" in str(path).lower() else "train",
                "width": image.width, "height": image.height,
                "luma_mean": round(float(gray.mean()), 5),
                "dark_fraction": round(float(np.mean(gray < 0.03)), 5),
                "bright_fraction": round(float(np.mean(gray > 0.97)), 5),
                "sharpness_proxy": round(float(lap.var()), 6),
                "decision": "", "reason": "", "reviewer": "",
            })
    if len({row["original_id"] for row in rows}) != len(rows):
        raise SystemExit("Duplicate original IDs found; inspect downloaded releases.")
    write_rows(args.output, rows, list(rows[0]))
    print(f"Wrote {len(rows)} originals to {args.output}. Review every row and fill decision=keep or exclude.")


if __name__ == "__main__":
    main()
