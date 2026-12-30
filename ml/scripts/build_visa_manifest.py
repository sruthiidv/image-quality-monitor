"""Inventory raw VisA and split grouped normal/anomalous images 60/20/20."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from common import ROOT, read_rows, write_rows

CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1",
              "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum")
SEED = 20261230
FIELDS = ["category", "label", "split", "group_id", "image", "mask"]


def _hash(image: Image.Image) -> int:
    gray = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return sum(int(value) << index for index, value in enumerate((gray[:, 1:] > gray[:, :-1]).flat))


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stem_group(stem: str) -> str:
    return re.sub(r"(?:[_-](?:view|angle|frame)[_-]?\d+)$", "", stem.lower())


def inventory(root: Path) -> list[dict[str, str | int]]:
    rows = []
    for category in CATEGORIES:
        for label, folder in (("good", "Normal"), ("defective", "Anomaly")):
            directory = root / category / "Data" / "Images" / folder
            paths = sorted(path for path in directory.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}) if directory.is_dir() else []
            if not paths:
                raise ValueError(f"Missing VisA {category}/{folder} images under {directory}")
            for path in paths:
                mask_dir = root / category / "Data" / "Masks" / "Anomaly"
                mask = next((candidate for candidate in (mask_dir / f"{path.stem}.png", mask_dir / f"{path.stem}_mask.png")
                             if candidate.is_file()), mask_dir / f"{path.stem}.png")
                if label == "defective" and not mask.is_file():
                    raise ValueError(f"Missing VisA defect mask: {mask}")
                with Image.open(path) as source:
                    size, visual_hash = source.size, _hash(source)
                if label == "defective":
                    with Image.open(mask) as source:
                        if source.size != size or not np.any(np.asarray(source)):
                            raise ValueError(f"Empty or mismatched VisA mask: {mask}")
                rows.append({"category": category, "label": label,
                             "image": path.relative_to(root).as_posix(),
                             "mask": mask.relative_to(root).as_posix() if label == "defective" else "",
                             "hash": visual_hash, "file_hash": _file_hash(path),
                             "stem_group": _stem_group(path.stem)})
    return rows


def group_and_split(rows: list[dict], seed: int = SEED, manual_groups: dict[str, str] | None = None) -> list[dict]:
    """Union explicit item IDs, view-name matches, and near-identical dHashes."""
    manual_groups = manual_groups or {}
    parents = list(range(len(rows)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(a: int, b: int) -> None:
        parents[find(b)] = find(a)

    exact_files: dict[tuple[str, str], int] = {}
    named: dict[tuple[str, str], int] = {}
    for index, row in enumerate(rows):
        category = row["category"]
        exact = str(row.get("file_hash", ""))
        if exact:
            key = (category, exact)
            if key in exact_files:
                union(index, exact_files[key])
            else:
                exact_files[key] = index
        explicit = manual_groups.get(row["image"])
        names = [f"manual:{explicit}"] if explicit else []
        if row.get("stem_group") != Path(row["image"]).stem.lower():
            names.append(f"view:{row['stem_group']}")
        for name in names:
            key = (category, name)
            if key in named:
                union(index, named[key])
            else:
                named[key] = index
        visual_hash = int(row["hash"])
        # Perceptual hashes are retained in memory for inspection but are not
        # sufficient evidence to merge similarly framed objects into one item.

    grouped: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        grouped[(row["category"], find(index))].append(index)
    for category in CATEGORIES:
        groups = [indices for (name, _), indices in grouped.items() if name == category]
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}:{category}".encode()).digest()[:8], "big"))
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        counts = {label: {split: 0 for split in ("train", "validation", "test")} for label in ("good", "defective")}
        totals = {label: sum(row["category"] == category and row["label"] == label for row in rows) for label in counts}
        for indices in groups:
            composition = {label: sum(rows[i]["label"] == label for i in indices) for label in counts}
            ratios = {"train": .6, "validation": .2, "test": .2}
            def cost(split: str) -> tuple[float, int]:
                trial = {label: dict(counts[label]) for label in counts}
                for label in counts:
                    trial[label][split] += composition[label]
                return (sum(((trial[label][part] - totals[label] * ratios[part]) / max(1, totals[label])) ** 2
                            for label in counts for part in ratios), len([i for i in indices if rows[i]["label"] == "defective"]))
            chosen = min(ratios, key=cost)
            group_id = hashlib.sha256((category + ":" + ":".join(sorted(rows[i]["image"] for i in indices))).encode()).hexdigest()[:16]
            for index in indices:
                rows[index]["split"] = chosen
                rows[index]["group_id"] = group_id
                counts[rows[index]["label"]][chosen] += 1
        for label in counts:
            if any(counts[label][split] == 0 for split in counts[label]):
                raise ValueError(f"No {label} examples in every {category} split; inspect duplicate groups")
    return [{field: row[field] for field in FIELDS} for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--visa", type=Path, default=ROOT / "ml/data/visa")
    parser.add_argument("--groups", type=Path, help="Optional CSV with image,item_id for known repeated views")
    parser.add_argument("--output", type=Path, default=ROOT / "ml/manifests/visa_split.csv")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    groups = {row["image"]: row["item_id"] for row in read_rows(args.groups)} if args.groups else {}
    rows = group_and_split(inventory(args.visa), args.seed, groups)
    write_rows(args.output, rows, FIELDS)
    counts = {category: {label: {split: sum(row["category"] == category and row["label"] == label and row["split"] == split for row in rows)
                                  for split in ("train", "validation", "test")} for label in ("good", "defective")}
              for category in CATEGORIES}
    args.output.with_suffix(".summary.json").write_text(json.dumps({"seed": args.seed, "counts": counts}, indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} grouped VisA images to {args.output}")


if __name__ == "__main__":
    main()
