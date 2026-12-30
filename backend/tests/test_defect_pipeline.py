from io import BytesIO

import numpy as np
from PIL import Image

from app.ml.defect_model import heatmap_data_url
from app.ml.resnet_features import patch_boxes


def test_defect_scan_covers_entire_image_without_patch_cap():
    boxes = patch_boxes(4096, 3072)
    assert len(boxes) > 64
    assert boxes[0] == (0, 0, 224, 224)
    assert any(box[2] == 4096 and box[3] == 3072 for box in boxes)


def test_heatmap_is_valid_image_aligned_png():
    boxes = patch_boxes(480, 300)
    url = heatmap_data_url((480, 300), boxes, np.linspace(0, 1, len(boxes)))
    import base64
    with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as heatmap:
        assert heatmap.size == (480, 300)
        assert heatmap.mode == "RGBA"
