import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/scripts"))
sys.path.insert(0, str(ROOT / "backend"))

from build_visa_manifest import CATEGORIES, group_and_split, inventory
from train_defect_model import mask_counts, positive_patch_indices, sample_boxes
from app.ml.resnet_features import patch_boxes


def test_grouped_split_keeps_views_and_both_labels_in_each_partition():
    rows = []
    for category in CATEGORIES:
        for label in ("good", "defective"):
            for item in range(20):
                for view in (1, 2):
                    rows.append({"category": category, "label": label,
                                 "image": f"{category}/{label}/item{item}_view{view}.jpg",
                                 "mask": "mask.png" if label == "defective" else "",
                                 "hash": int(np.random.default_rng(item + 100 * CATEGORIES.index(category)).integers(0, 2**64, dtype=np.uint64)),
                                 "stem_group": f"item{item}"})
    split = group_and_split(rows, 42)
    for category in CATEGORIES:
        for label in ("good", "defective"):
            subset = [row for row in split if row["category"] == category and row["label"] == label]
            counts = {part: sum(row["split"] == part for row in subset) for part in ("train", "validation", "test")}
            assert all(counts.values())
            for item in range(20):
                views = [row for row in subset if f"item{item}_" in row["image"]]
                assert len({row["split"] for row in views}) == 1


def test_inventory_masks_and_patch_labels(tmp_path):
    for category in CATEGORIES:
        for name in ("Normal", "Anomaly"):
            folder = tmp_path / category / "Data" / "Images" / name
            folder.mkdir(parents=True)
            Image.new("RGB", (448, 224)).save(folder / "sample.JPG")
        folder = tmp_path / category / "Data" / "Masks" / "Anomaly"
        folder.mkdir(parents=True)
        mask = np.zeros((224, 448), dtype=np.uint8)
        mask[40:80, 250:290] = 255
        Image.fromarray(mask).save(folder / "sample.png")
    rows = inventory(tmp_path)
    assert len(rows) == 24
    defective = next(row for row in rows if row["label"] == "defective")
    boxes = patch_boxes(448, 224)
    with Image.open(tmp_path / defective["mask"]) as mask:
        assert mask_counts(mask, boxes).tolist() == [0, 1600]
        assert positive_patch_indices(mask, boxes) == [1]
    assert sample_boxes(defective, tmp_path, np.random.default_rng(1)) == [boxes[1]]
