"""Create ignored contact sheets for visual selection of mild/severe label cutoffs."""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw

from common import ROOT, read_rows
from generate_quality_versions import make_version


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "ml/data/div2k")
    parser.add_argument("--manifest", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/reports/strength_review")
    args = parser.parse_args()
    rows = [row for row in read_rows(args.manifest) if row["split"] == "validation"][:6]
    if not rows:
        raise SystemExit("Validation originals are required before reviewing strengths.")
    args.output.mkdir(parents=True, exist_ok=True)
    versions = ("blur", "noise", "underexposed", "overexposed")
    strengths = (0.1, 0.25, 0.4, 0.6, 0.8, 1.0)
    for row in rows:
        with Image.open(args.data / row["path"]) as original:
            original.load()
            sheet = Image.new("RGB", (len(strengths) * 256, len(versions) * 284), "white")
            draw = ImageDraw.Draw(sheet)
            for y, version in enumerate(versions):
                for x, strength in enumerate(strengths):
                    changed, _, _ = make_version(original, row["original_id"], version, strength)
                    changed.thumbnail((256, 256))
                    sheet.paste(changed, (x * 256, y * 284 + 28))
                    draw.text((x * 256 + 5, y * 284 + 5), f"{version} {strength:.2f}", fill="black")
            sheet.save(args.output / f"{row['original_id']}.jpg", quality=85)
    print(f"Review sheets in {args.output}; record chosen cutoffs in ml/configs/quality-model.json before training.")


if __name__ == "__main__":
    main()
