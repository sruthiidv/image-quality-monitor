import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/scripts"))
sys.path.insert(0, str(ROOT / "backend"))

from generate_defects import FAMILIES, MIN_VISIBLE_PIXELS, draw_defect, mask_pixels
from generate_quality_versions import make_version
from app.ml.resnet_features import patch_boxes


def test_all_synthetic_families_have_visible_masked_patch():
    image = Image.new("RGB", (600, 500), (140, 155, 180))
    for index, family in enumerate(FAMILIES):
        damaged, mask = draw_defect(image, family, 42 + index)
        assert damaged.size == image.size
        assert any(mask_pixels(mask, box) >= MIN_VISIBLE_PIXELS for box in patch_boxes(*image.size))
        assert np.any(np.asarray(damaged) != np.asarray(image))


def test_severe_quality_version_contains_compression_and_blocks():
    image = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (256, 1))[:, :, None].repeat(3, axis=2))
    _, labels, params = make_version(image, "sample", "severe_degradation", 0.9)
    assert labels[4] == 1
    assert params["jpeg_quality"] == 8
    assert params["block_damage"] in {"missing", "scrambled"}
