import numpy as np
from PIL import Image

from app.ml.features import FEATURE_NAMES, aggregate_scores, extract_quality_features, patch_boxes


def test_native_patch_coverage_and_finite_flat_image():
    boxes = patch_boxes(1300, 900)
    assert any(box[2] == 1300 for box in boxes)
    assert any(box[3] == 900 for box in boxes)
    assert len(boxes) <= 64
    features, stats = extract_quality_features(Image.new("L", (24, 24), 128))
    assert features.shape == (1, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert stats["patch_count"] == 1


def test_patch_aggregation_uses_top_scores_for_local_issues():
    scores = np.array([[0.1, 0.1, 0.1, 0.1, 0.1]] * 9 + [[0.9, 0.9, 0.9, 0.9, 0.9]])
    result = aggregate_scores(scores)
    assert np.allclose(result[[0, 1, 4]], 0.9)
    assert np.allclose(result[[2, 3]], 0.18)
