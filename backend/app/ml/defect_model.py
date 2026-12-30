"""Whole-image synthetic-defect detector using frozen ResNet-18 patch features."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from app.ml.resnet_features import ResNetPatchEncoder, patch_boxes

DEFECT_FEATURE_VERSION = "resnet18-patches-v1"


def heatmap_data_url(size: tuple[int, int], boxes: list[tuple[int, int, int, int]], scores: np.ndarray) -> str:
    """Encode an image-aligned, overlap-averaged patch score map as a small PNG."""
    width, height = size
    scale = min(1.0, 512 / max(width, height))
    out_width, out_height = max(1, round(width * scale)), max(1, round(height * scale))
    values = np.zeros((out_height, out_width), dtype=np.float32)
    counts = np.zeros_like(values)
    for (left, top, right, bottom), score in zip(boxes, scores):
        x0, y0 = int(left * scale), int(top * scale)
        x1, y1 = min(out_width, max(x0 + 1, int(np.ceil(right * scale)))), min(out_height, max(y0 + 1, int(np.ceil(bottom * scale))))
        values[y0:y1, x0:x1] += float(score)
        counts[y0:y1, x0:x1] += 1
    values /= np.maximum(counts, 1)
    rgba = np.zeros((out_height, out_width, 4), dtype=np.uint8)
    rgba[:, :, 0] = 255
    rgba[:, :, 1] = (70 * (1 - values)).astype(np.uint8)
    rgba[:, :, 3] = (190 * values).astype(np.uint8)
    stream = BytesIO()
    Image.fromarray(rgba, "RGBA").save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


class DefectModel:
    def __init__(self, artifact_path: Path):
        artifact = joblib.load(artifact_path)
        metadata = artifact["metadata"]
        if metadata["feature_version"] != DEFECT_FEATURE_VERSION:
            raise ValueError("Defect artifact feature schema does not match runtime")
        self.classifier = artifact["classifier"]
        self.threshold = float(metadata["image_threshold"])
        self.version = metadata["model_version"]
        weights_path = artifact_path.parent / metadata["weights_file"]
        self.encoder = ResNetPatchEncoder(weights_path, metadata["weights_sha256"])

    def score_image(self, image: Image.Image) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
        boxes = patch_boxes(*image.size)
        features = self.encoder.encode(image, boxes)
        scores = self.classifier.predict_proba(features)[:, 1].astype(np.float32)
        return boxes, scores

    def predict(self, image: Image.Image) -> dict:
        boxes, scores = self.score_image(image)
        confidence = float(np.max(scores))
        detected = confidence >= self.threshold
        return {
            "status": "detected" if detected else "not_detected",
            "type": "visual_defect" if detected else None,
            "confidence": round(confidence, 4),
            "heatmap": heatmap_data_url(image.size, boxes, scores),
        }
