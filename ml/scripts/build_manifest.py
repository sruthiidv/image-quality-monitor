"""Split audited DIV2K originals before generating any derived version."""

import argparse
import random
from pathlib import Path

from common import ROOT, config, read_rows, write_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=ROOT / "ml/manifests/quality_audit.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/manifests/quality_originals.csv")
    args = parser.parse_args()
    rows = read_rows(args.audit)
    if not rows:
        raise SystemExit("Audit sheet is empty.")
    undecided = [row["original_id"] for row in rows if row["decision"] not in {"keep", "exclude"}]
    if undecided:
        raise SystemExit(f"Review all originals before splitting. Undecided: {undecided[:10]}")
    kept = [row for row in rows if row["decision"] == "keep"]
    if len(kept) < 30:
        raise SystemExit("Too few screened originals for a meaningful train/validation/test split.")
    cfg = config()
    random.Random(cfg["seed"]).shuffle(kept)
    targets = cfg["target_split_counts"]
    total_target = sum(targets.values())
    n_train = round(len(kept) * targets["train"] / total_target)
    n_val = round(len(kept) * targets["validation"] / total_target)
    for index, row in enumerate(kept):
        row["split"] = "train" if index < n_train else "validation" if index < n_train + n_val else "test"
    for row in rows:
        if row["decision"] == "exclude":
            row["split"] = "excluded"
    rows.sort(key=lambda row: row["original_id"])
    write_rows(args.output, rows, list(rows[0]))
    print({split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test", "excluded")})


if __name__ == "__main__":
    main()
