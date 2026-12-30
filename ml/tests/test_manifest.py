import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/scripts"))

from build_manifest import assign_splits


def test_split_uses_every_original_once_with_fixed_seed():
    rows = [{"original_id": f"{number:04d}", "path": f"{number:04d}.png", "release_partition": "train"}
            for number in range(1, 901)]
    targets = {"train": 700, "validation": 100, "test": 100}
    result = assign_splits(rows, 20261230, targets)
    assert result == assign_splits(rows, 20261230, targets)
    assert Counter(row["split"] for row in result) == targets
    assert len({row["original_id"] for row in result}) == 900
