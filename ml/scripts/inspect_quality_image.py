"""Inspect quality-model scores for one image without saving an analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from common import ROOT
from app.ml.quality_model import QualityModel
from app.ml.features import extract_quality_features, patch_boxes, aggregate_scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Print quality scores and top patch locations for one image")
    parser.add_argument("image", type=Path)
    parser.add_argument("--artifact", type=Path, default=ROOT / "ml/artifacts/quality_blur_pilot.joblib")
    args = parser.parse_args()
    model = QualityModel(args.artifact)
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    features, stats = extract_quality_features(image)
    patch_scores = np.column_stack([
        estimator.predict_proba(features)[:, list(estimator.classes_).index(1)]
        if 1 in estimator.classes_ else np.zeros(len(features), dtype=float)
        for estimator in model.estimators
    ])
    scores = aggregate_scores(patch_scores) if len(model.outputs) == patch_scores.shape[1] and patch_scores.shape[1] == 5 \
        else np.sort(patch_scores, axis=0)[-max(1, int(np.ceil(len(patch_scores) * .1))):].mean(axis=0)
    boxes = patch_boxes(*image.size)
    print(f"artifact: {args.artifact}")
    print(f"model: {model.version}")
    print(f"image: {args.image} ({image.width}x{image.height})")
    print(f"patch_count: {len(boxes)}")
    print(f"image_stats: {stats}")
    print("outputs:")
    for index, name in enumerate(model.outputs):
        score = float(scores[index])
        threshold = float(model.thresholds[index])
        detected = score >= threshold
        low, high = model.severity_cutoffs[index]
        severity = "not_detected" if not detected else ("low" if score < low else "medium" if score < high else "high")
        print(f"  {name}: score={score:.6f} threshold={threshold:.6f} status={'detected' if detected else 'not_detected'} severity={severity}")
        ranked = np.argsort(patch_scores[:, index])[::-1][:5]
        print("    top_patches:")
        for rank, patch_index in enumerate(ranked, 1):
            print(f"      {rank}: score={patch_scores[patch_index, index]:.6f} box={boxes[int(patch_index)]}")


if __name__ == "__main__":
    main()
